# ============================
# FILE: app/nmf_utils.py
# ============================
from __future__ import annotations
from typing import Optional, Tuple, List, Callable, Literal

import io
import numpy as np
import pandas as pd
import panel as pn
import bokeh.plotting
import bokeh.models

OK = "OK:"; WARN = "Warning:"
def ok(m): return f"{OK} {m}"
def warn(m): return f"{WARN} {m}"

from common_plot import TitledPlotPane

pn.extension('tabulator')


def _parse_wide_aligned_csv(name: str, data: bytes) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Optional[np.ndarray]]:
    """
    Parse 'pseudotimes_wide.csv' exported by Alignment.

    Columns expected:
      - optional 'time'
      - for each sample S: '{S}_pt' (pseudotime) and '{S}' (intensity)
    """
    df = pd.read_csv(io.BytesIO(data or b""))
    cols = list(df.columns)
    samples = []
    for c in cols:
        if c == "time" or c.endswith("_pt"):
            continue
        if f"{c}_pt" in cols:
            samples.append(c)
    if not samples:
        raise ValueError("No valid sample columns found (need '{sample}_pt' + '{sample}')")
    P = pd.DataFrame({s: df[f"{s}_pt"].to_numpy() for s in samples}, index=df.index)
    Y = pd.DataFrame({s: df[s].to_numpy() for s in samples}, index=df.index)
    t = df["time"].to_numpy() if "time" in df.columns else None
    return P, Y, samples, t


class NMFController:
    """
    NMF controller using CEtools continuous-basis NNLS.

    Modes:
      - mode="current": uses only Alignment-provided data (no CSV UI)
      - mode="preload": CSV-only workflow (no Alignment API needed)

    Public hooks:
    Public hooks:
      - set_alignment_input(P, Y, rows_are_traces=False)  # For live data from Alignment
      - on_aligned_imported(P, Y, rows_are_traces)        # Fired when CSV is uploaded
      - on_done(H_df)                                     # after Calculate
    """
    def __init__(self):

        # Active working data
        self.pseudotimes_df: Optional[pd.DataFrame] = None
        self.norm_df: Optional[pd.DataFrame] = None
        self.rows_are_traces: bool = False
        self.samples: List[str] = []

        # Results
        self.H_df: Optional[pd.DataFrame] = None
        self.Phi = None
        self.centers = None
        self.pseudo_used_df: Optional[pd.DataFrame] = None

        # Callbacks
        self.on_done: Optional[Callable[[pd.DataFrame, Optional[np.ndarray]], None]] = None
        self.on_aligned_imported: Optional[Callable[[pd.DataFrame, pd.DataFrame, bool], None]] = None

        # ---------- Controls ----------
        self.decomp_mode = pn.widgets.Select(
            name="Decomposition Method",
            options=[
                "True Low-Rank NMF / MCR-ALS (Learned Motifs)",
                "Adaptive Consensus Peak Dictionary (Heteroscedastic)",
                "Fixed Gaussian NNLS (Legacy, L2 Fixed)",
            ],
            value="True Low-Rank NMF / MCR-ALS (Learned Motifs)",
            width=330,
        )
        self.r_slider = pn.widgets.IntSlider(name="R (number of latent motifs)", start=2, end=50, value=8, step=1, width=220)
        self.k_slider = pn.widgets.IntSlider(name="K (number of basis)", start=20, end=500, value=250, step=5, width=220, visible=False)
        self.max_peaks_input = pn.widgets.IntInput(name="Max Consensus Peaks", value=80, start=5, end=250, width=150, visible=False)
        self.prom_snr_input = pn.widgets.FloatInput(name="Peak Prominence (SNR x sigma)", value=3.0, step=0.1, start=0.05, end=50.0, width=180, visible=False)
        self.peak_detect_mode = pn.widgets.Select(
            name="Peak Detection Mode",
            options={
                "Linear Envelope SNR (Recommended for glycogen-enriched)": "linear_snr",
                "asinh + Local SNR (High sensitivity for minor peaks)": "asinh_snr",
                "2nd-Derivative (Peaks + Shoulders)": "second_deriv",
            },
            value="linear_snr",
            width=290,
            visible=False,
        )
        self.l2_input = pn.widgets.FloatInput(name="L2 / Sparsity Penalty", value=1e-4, step=1e-4, start=0.0, width=160)
        self.roi_lo = pn.widgets.FloatInput(name="ROI start (t)", value=0.0, step=0.01, width=110)
        self.roi_hi = pn.widgets.FloatInput(name="ROI end (t)", value=1.0, step=0.01, width=110)
        self.sample_select = pn.widgets.Select(name="Sample for preview", options=[], value=None, width=220)
        self.asinh_toggle = pn.widgets.Toggle(name="Plot asinh", value=False, button_type="primary", width=110)
        self.exclude_group = pn.widgets.CheckBoxGroup(name="Samples to Exclude", options=[], value=[], inline=True)
        self.preview_btn = pn.widgets.Button(name="Preview reconstruction", button_type="success", disabled=True)
        self.calc_btn = pn.widgets.Button(name="Calculate Decomposition", button_type="success", disabled=True)
        self.status = pn.pane.Markdown("", sizing_mode="stretch_width")

        # ---------- Plots ----------
        self.recon_pane = TitledPlotPane(sizing_mode="stretch_width")
        self.motif_stagger = pn.widgets.FloatSlider(
            name="Stagger motifs vertically (offset)", start=0.0, end=0.8, step=0.05, value=0.15, width=260, visible=False
        )
        self.motifs_pane = TitledPlotPane(sizing_mode="stretch_width", visible=False)
        self.heatmap_pane = TitledPlotPane(sizing_mode="stretch_width")
        self.H_motifs = None
        self.motif_grid = None
        self.last_recon_fig = None
        self.last_motifs_fig = None
        self.last_heatmap_fig = None
        self.results_by_mode: Dict[str, Dict[str, Any]] = {}
        self.html_plots: list = []
        self.on_send_to_html = None

        self.recon_send_btn = pn.widgets.Button(name="Send Reconstruction to HTML", button_type="primary", disabled=True, width=210)
        self.recon_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 8))
        self.recon_send_btn.on_click(self._on_send_recon_to_html)

        self.motifs_send_btn = pn.widgets.Button(name="Send Motifs to HTML", button_type="primary", disabled=True, width=180, visible=False)
        self.motifs_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 8))
        self.motifs_send_btn.on_click(self._on_send_motifs_to_html)

        self.heatmap_send_btn = pn.widgets.Button(name="Send Heatmap to HTML", button_type="primary", disabled=True, width=180)
        self.heatmap_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 8))
        self.heatmap_send_btn.on_click(self._on_send_heatmap_to_html)

        # ---------- Export ----------
        self.csv_name = pn.widgets.TextInput(name="Loadings CSV filename", value="nmf_loadings.csv", width=240)
        self.csv_download = pn.widgets.FileDownload(
            label="Download loadings CSV", filename=self.csv_name.value,
            button_type="primary", embed=False, auto=False,
            callback=lambda: io.BytesIO(b""),
            disabled=True
        )
        self.csv_name.param.watch(lambda e: setattr(self.csv_download, "filename", e.new or "nmf_loadings.csv"), "value")
        self.basis_info = None
        self.basis_json_download = pn.widgets.FileDownload(
            label="Download Basis/Motifs JSON (for reconstruction)",
            filename="nmf_basis_info.json",
            button_type="default", embed=False, auto=False,
            callback=self._basis_json_bytes,
            disabled=True,
        )

        # ---------- Optional CSV UI ----------
        self.aligned_file = pn.widgets.FileInput(accept=".csv", multiple=False)
        self.aligned_load_btn = pn.widgets.Button(name="Load aligned pseudotimes_wide.csv", button_type="primary")
        self.aligned_status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.aligned_preview = pn.widgets.Tabulator(pd.DataFrame(), height=180, show_index=False)

        # ---------- Layout ----------
        header = pn.pane.Markdown("## 4) NMF")
        desc = "_Operates on live aligned data, or upload a previously aligned CSV._"

        csv_block = [
            pn.pane.Markdown(desc, styles={"color":"#555"}),
            pn.pane.Markdown("**Upload Pre-Aligned Data (Optional):**", styles={"color":"#555"}),
            pn.Row(self.aligned_file, pn.Spacer(width=8), self.aligned_load_btn),
            self.aligned_preview,
            self.aligned_status,
            pn.layout.Divider(),
        ]

        self.section = pn.Column(
            header,
            *csv_block,
            pn.pane.Markdown("### Sample Management"),
            pn.Column(pn.pane.Markdown("Check samples to **exclude** from NMF:"), self.exclude_group, sizing_mode="stretch_width", styles={'background': '#f9f9f9', 'padding': '10px', 'border-radius': '5px'}),
            pn.Row(self.decomp_mode, pn.Spacer(width=10), self.r_slider, self.k_slider, self.peak_detect_mode, self.max_peaks_input, self.prom_snr_input),
            pn.Row(self.l2_input, pn.Spacer(width=10), self.roi_lo, pn.Spacer(width=10), self.roi_hi, pn.Spacer(width=10), self.sample_select, pn.Spacer(width=10), self.asinh_toggle),
            pn.pane.Markdown(
                "_**Tip for amyloglucosidase-treated samples:** Set **L2 / Sparsity Penalty = `0`**. For peak-based decomposition, use **2nd-Derivative (Peaks + Shoulders)** with a **very low SNR threshold** (e.g., `0.1–0.5`) to capture small mucin peaks._",
                styles={"color": "#475569", "font-size": "0.9em"},
                sizing_mode="stretch_width",
            ),
            pn.Row(self.preview_btn, pn.Spacer(width=12), self.calc_btn),
            self.recon_pane,
            pn.Row(self.recon_send_btn, self.recon_send_status),
            pn.Row(self.motif_stagger, pn.Spacer(width=12), self.motifs_send_btn, self.motifs_send_status),
            self.motifs_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### Decomposition loadings heatmap"),
            self.heatmap_pane,
            pn.Row(self.heatmap_send_btn, self.heatmap_send_status),
            pn.Row(self.csv_name, pn.Spacer(width=10), self.csv_download, pn.Spacer(width=10), self.basis_json_download),
            self.status,
            sizing_mode="stretch_width",
            visible=True,
        )

        # ---------- Wire ----------
        self.decomp_mode.param.watch(self._on_mode_change, "value")
        self.motif_stagger.param.watch(lambda *_: self._build_motifs_plot(), "value")
        self.preview_btn.on_click(self._on_preview)
        self.calc_btn.on_click(self._on_calculate)
        self.r_slider.param.watch(lambda *_: self._maybe_enable_preview(), "value")
        self.k_slider.param.watch(lambda *_: self._maybe_enable_preview(), "value")
        self.l2_input.param.watch(lambda *_: self._maybe_enable_preview(), "value")
        self.sample_select.param.watch(lambda *_: self._maybe_enable_preview(), "value")
        self.csv_download.callback = self._csv_bytes

        self.aligned_load_btn.on_click(self._on_load_aligned_csv)

    def _on_mode_change(self, event):
        m = event.new
        self.r_slider.visible = m.startswith("True Low-Rank")
        self.k_slider.visible = m.startswith("Fixed Gaussian")
        self.max_peaks_input.visible = m.startswith("Adaptive Consensus")
        self.prom_snr_input.visible = m.startswith("Adaptive Consensus")
        self.peak_detect_mode.visible = m.startswith("Adaptive Consensus")
        self.motifs_pane.visible = m.startswith("True Low-Rank") and (self.H_motifs is not None)

    # ---------- External API ----------
    def set_alignment_input(self, pseudotimes_df: pd.DataFrame, norm_df: pd.DataFrame, *, rows_are_traces: bool) -> None:
        self.aligned_status.object = ok("Live data received from Alignment.")
        self.aligned_preview.value = pd.DataFrame()
        self._hydrate(pseudotimes_df, norm_df, rows_are_traces, source="Alignment")

    def preview_now(self) -> None:
        if (self.sample_select.value is None) and self.samples:
            self.sample_select.value = self.samples[0]
        self._on_preview(None)

    # ---------- CSV import (preload mode) ----------
    def _on_load_aligned_csv(self, _=None):
        if not self.aligned_file or not self.aligned_file.value:
            if self.aligned_status:
                self.aligned_status.object = warn("Pick a CSV file exported by Alignment.")
            return
        try:
            P, Y, samples, t = _parse_wide_aligned_csv(self.aligned_file.filename or "aligned.csv",
                                                       bytes(self.aligned_file.value))
        except Exception as e:
            if self.aligned_status:
                self.aligned_status.object = warn(f"Failed to parse: {e}")
            return

        # Short preview
        try:
            show = samples[:1]
            d = {}
            if t is not None:
                d["time"] = t
            for s in show:
                d[f"{s}_pt"] = P[s].to_numpy()
                d[s] = Y[s].to_numpy()
            if self.aligned_preview:
                self.aligned_preview.value = pd.DataFrame(d).head(8)
        except Exception:
            if self.aligned_preview:
                self.aligned_preview.value = pd.DataFrame({"samples": samples})

        if self.aligned_status:
            self.aligned_status.object = ok(f"Loaded aligned CSV for {len(samples)} samples; priming NMF...")

        # Hydrate controller (columns-as-samples)
        self._hydrate(P, Y, rows_are_traces=False, source="CSV")

        # Tell app we now have aligned data (so Diversity can reuse it)
        if callable(self.on_aligned_imported):
            try:
                self.on_aligned_imported(P, Y, False)
            except Exception:
                pass

    # ---------- Internals ----------
    def _hydrate(self, P: pd.DataFrame, Y: pd.DataFrame, rows_are_traces: bool, *, source: str):
        self.pseudotimes_df = P.copy()
        self.norm_df = Y.copy()
        self.rows_are_traces = bool(rows_are_traces)
        self.samples = list(map(str, (P.index if rows_are_traces else P.columns).astype(str)))

        self.exclude_group.options = self.samples
        self.exclude_group.value = []
        self.sample_select.options = self.samples
        self.sample_select.value = self.samples[0] if self.samples else None
        self.preview_btn.disabled = not bool(self.samples)
        self.calc_btn.disabled = not bool(self.samples)
        self.recon_pane.object = None
        self.heatmap_pane.object = None
        self.csv_download.disabled = True
        self.status.object = ok(f"NMF input set from **{source}**: {len(self.samples)} samples.")

    def _maybe_enable_preview(self):
        ok_ready = (self.pseudotimes_df is not None) and (self.norm_df is not None) and (self.sample_select.value is not None)
        self.preview_btn.disabled = not ok_ready

    def _run_decomposition(self, P_sub: pd.DataFrame, Y_sub: pd.DataFrame):
        import CEtools as cet
        mode = self.decomp_mode.value
        roi = (float(self.roi_lo.value), float(self.roi_hi.value))
        l2 = float(self.l2_input.value)
        if mode.startswith("True Low-Rank"):
            R = int(self.r_slider.value)
            W_df, H_motifs, grid, r2 = cet.fit_true_nmf_mcr_als(
                P_sub, Y_sub, n_components=R, mask_range=roi,
                alpha_W=l2, rows_are_traces=self.rows_are_traces
            )
            centers = grid[np.argmax(H_motifs, axis=1)]
            def _motif_phi(t_eval: np.ndarray) -> np.ndarray:
                t_eval = np.asarray(t_eval, dtype=float).ravel()
                return np.column_stack([np.interp(t_eval, grid, H_motifs[k], left=0.0, right=0.0) for k in range(H_motifs.shape[0])])
            self.H_motifs = H_motifs
            self.motif_grid = grid
            self.basis_info = {
                "mode": "true_nmf",
                "roi": [float(roi[0]), float(roi[1])],
                "grid": grid.tolist(),
                "H_motifs": H_motifs.tolist(),
                "centers": centers.tolist(),
                "columns": list(W_df.columns.astype(str)),
            }
            return W_df, _motif_phi, centers, f"True NMF / MCR-ALS (R={W_df.shape[1]}, R^2={r2:.3f})"
        elif mode.startswith("Adaptive Consensus"):
            H_df, Phi, centers, sigmas = cet.fit_consensus_emg_dictionary(
                P_sub, Y_sub,
                max_peaks=int(self.max_peaks_input.value),
                prominence_snr=float(self.prom_snr_input.value),
                detection_mode=str(self.peak_detect_mode.value),
                mask_range=roi, l2=l2, rows_are_traces=self.rows_are_traces
            )
            self.H_motifs = None
            self.motif_grid = None
            self.basis_info = {
                "mode": "consensus_peaks",
                "roi": [float(roi[0]), float(roi[1])],
                "centers": centers.tolist(),
                "sigmas": sigmas.tolist(),
                "columns": list(H_df.columns.astype(str)),
            }
            return H_df, Phi, centers, f"Adaptive Consensus Peak Dictionary ({H_df.shape[1]} peaks)"
        else:
            K = int(self.k_slider.value)
            H_df, Phi, centers, pseudo_used_df = cet.fit_continuous_basis_loadings_from_dataframes(
                P_sub, Y_sub, K=K, l2=l2, rows_are_traces=self.rows_are_traces, mask_range=roi
            )
            self.pseudo_used_df = pseudo_used_df
            self.H_motifs = None
            self.motif_grid = None
            self.basis_info = {
                "mode": "fixed_nnls",
                "roi": [float(roi[0]), float(roi[1])],
                "centers": centers.tolist(),
                "columns": list(H_df.columns.astype(str)),
            }
            return H_df, Phi, centers, f"Fixed Gaussian NNLS (K={K}, L2={l2})"

    def _build_motifs_plot(self):
        if self.H_motifs is None or self.motif_grid is None or self.H_df is None:
            self.motifs_pane.visible = False
            self.motif_stagger.visible = False
            return
        import common_plot
        R = self.H_motifs.shape[0]
        pal = common_plot._palette(R)
        stagger = float(self.motif_stagger.value or 0.0)
        p = bokeh.plotting.figure(
            height=max(340, min(650, 260 + R * 22)) if stagger > 0 else 340,
            sizing_mode="stretch_width",
            title="Learned NMF / MCR-ALS Spectral Motifs (H)",
            x_axis_label="Pseudotime",
            y_axis_label="Motif Intensity (staggered)" if stagger > 0 else "Motif Intensity (L2-normalized)",
            tools="pan,wheel_zoom,box_zoom,reset,save,hover",
        )
        for k in range(R):
            lbl = str(self.H_df.columns[k])
            y_vals = self.H_motifs[k] + k * stagger
            src = bokeh.models.ColumnDataSource(dict(x=self.motif_grid, y=y_vals, motif=[lbl] * len(self.motif_grid)))
            p.line("x", "y", source=src, line_width=2, color=pal[k % len(pal)], alpha=0.9, legend_label=lbl)
        p.hover.tooltips = [("Motif", "@motif"), ("Pseudotime", "@x{0.000}"), ("Intensity", "@y{0.000}")]
        if p.legend:
            p.legend.click_policy = "hide"
            p.add_layout(p.legend[0], "right")
        self.motif_stagger.visible = True
        self.motifs_send_btn.visible = True
        self.motifs_send_btn.disabled = False
        self.motifs_pane.object = p
        self.motifs_pane.visible = True
        self.last_motifs_fig = p
        if "true_nmf" in self.results_by_mode:
            self.results_by_mode["true_nmf"]["motifs_fig"] = p

    def _on_preview(self, _=None):
        if self.pseudotimes_df is None or self.norm_df is None or self.sample_select.value is None:
            self.status.object = warn("Provide NMF input first.")
            return
        try:
            import CEtools as cet

            exclude = self.exclude_group.value
            keep = [s for s in self.samples if s not in exclude]
            if not keep:
                self.status.object = warn("No samples selected!")
                return

            if self.rows_are_traces:
                P_sub = self.pseudotimes_df.loc[keep]
                Y_sub = self.norm_df.loc[keep]
            else:
                P_sub = self.pseudotimes_df[keep]
                Y_sub = self.norm_df[keep]

            H_df, Phi, centers, desc_str = self._run_decomposition(P_sub, Y_sub)
            fig = cet.plot_reconstruction_overlays_bokeh(
                str(self.sample_select.value), H_df, Phi,
                pseudotimes_df=P_sub, norm_df=Y_sub,
                rows_are_traces=self.rows_are_traces, title_prefix="Sample",
                mask_range=(self.roi_lo.value, self.roi_hi.value),
                use_asinh=self.asinh_toggle.value
            )
            try: fig.toolbar.active_scroll = None
            except Exception: pass
            self.recon_pane.object = fig
            self.last_recon_fig = fig
            self.recon_send_btn.disabled = False
            mode_key = (self.basis_info or {}).get("mode", "fixed_nnls")
            if mode_key in self.results_by_mode:
                self.results_by_mode[mode_key]["recon_fig"] = fig
            from common_plot import apply_export_prefix_to_pane
            prefix = getattr(self, "export_prefix", "CE_analysis")
            apply_export_prefix_to_pane(self.recon_pane, prefix)
            self.status.object = ok(f"Preview updated ({desc_str}).")
        except Exception as e:
            self.recon_pane.object = None
            self.last_recon_fig = None
            self.status.object = warn(f"Preview failed: {e}")

    def _on_calculate(self, _=None):
        if self.pseudotimes_df is None or self.norm_df is None:
            self.status.object = warn("Provide NMF input first.")
            return
        try:
            import CEtools as cet

            exclude = self.exclude_group.value
            keep = [s for s in self.samples if s not in exclude]
            if not keep:
                self.status.object = warn("No samples selected!")
                return

            if self.rows_are_traces:
                P_sub = self.pseudotimes_df.loc[keep]
                Y_sub = self.norm_df.loc[keep]
            else:
                P_sub = self.pseudotimes_df[keep]
                Y_sub = self.norm_df[keep]

            H_df, Phi, centers, desc_str = self._run_decomposition(P_sub, Y_sub)
            self.H_df, self.Phi, self.centers = H_df, Phi, centers

            if self.H_motifs is not None:
                self._build_motifs_plot()
            else:
                self.motifs_pane.visible = False
                self.motif_stagger.visible = False
                self.motifs_send_btn.visible = False
                self.motifs_send_btn.disabled = True
                self.last_motifs_fig = None

            from common_plot import get_continuous_palette
            cmap = get_continuous_palette(256)
            try:
                _, _, _, fig = cet.plot_loadings_heatmap_clustered_bokeh(H_df, centers=centers, title=f"Loadings heatmap — {desc_str}", cmap=cmap)
            except Exception:
                fig, _ = cet.plot_loadings_heatmap_bokeh(H_df, cmap=cmap)
            try: fig.toolbar.active_scroll = None
            except Exception: pass
            self.heatmap_pane.object = fig
            self.last_heatmap_fig = fig
            self.heatmap_send_btn.disabled = False

            mode_key = (self.basis_info or {}).get("mode", "fixed_nnls")
            self.results_by_mode[mode_key] = {
                "mode": mode_key,
                "H_df": H_df.copy(),
                "centers": centers.copy() if centers is not None else None,
                "roi": (float(self.roi_lo.value), float(self.roi_hi.value)),
                "basis_info": dict(self.basis_info) if isinstance(self.basis_info, dict) else None,
                "heatmap_fig": fig,
                "motifs_fig": self.last_motifs_fig if mode_key == "true_nmf" else None,
                "recon_fig": self.last_recon_fig,
                "desc": desc_str,
            }
            from common_plot import apply_export_prefix_to_pane
            prefix = getattr(self, "export_prefix", "CE_analysis")
            apply_export_prefix_to_pane(self.heatmap_pane, prefix)

            self.csv_download.disabled = False
            self.basis_json_download.disabled = (self.basis_info is None)
            self.status.object = ok(f"Decomposition calculated: {desc_str}.")
            if self.recon_pane.object is None and self.sample_select.value in H_df.index:
                try:
                    self._on_preview()
                except Exception:
                    pass
            if callable(self.on_done):
                try: self.on_done(self.H_df, self.centers)
                except Exception: pass
        except Exception as e:
            self.heatmap_pane.object = None
            self.last_heatmap_fig = None
            self.csv_download.disabled = True
            self.status.object = warn(f"NMF failed: {e}")

    def _csv_bytes(self):
        if self.H_df is None or self.H_df.empty:
            return io.BytesIO(b"")
        bio = io.BytesIO(); self.H_df.to_csv(bio); bio.seek(0); return bio

    def _mode_to_section(self, mode_key: str) -> str:
        if mode_key == "true_nmf":
            return "True NMF Decomposition"
        if mode_key == "consensus_peaks":
            return "Adaptive Peak Selection"
        return "Fixed Gaussian NNLS"

    def _send_plot_to_html(self, entry: dict, status_pane: pn.pane.Markdown):
        existing_idx = next((i for i, p in enumerate(self.html_plots) if p.get("id") == entry.get("id")), None)
        if existing_idx is not None:
            self.html_plots[existing_idx] = entry
        else:
            self.html_plots.append(entry)
        status_pane.object = f"**Sent '{entry.get('title', 'plot')}' to HTML Report ({entry.get('category', '')}).**"
        if callable(self.on_send_to_html):
            try:
                self.on_send_to_html(entry)
            except Exception as e:
                print(f"[NMFController] Failed to send plot to HTML: {e}")

    def _on_send_recon_to_html(self, _=None):
        if self.last_recon_fig is None:
            return
        mode_key = (self.basis_info or {}).get("mode", "fixed_nnls")
        sname = str(self.sample_select.value or "sample")
        safe_s = re.sub(r"[^a-zA-Z0-9_]", "_", sname)
        entry = {
            "id": f"nmf_{mode_key}_recon_{safe_s}",
            "type": "sample_reconstruction",
            "decomp_mode": mode_key,
            "category": self._mode_to_section(mode_key),
            "title": f"Sample Reconstruction: {sname} ({mode_key})",
            "figure": self.last_recon_fig,
            "caption": "",
        }
        self._send_plot_to_html(entry, self.recon_send_status)

    def _on_send_motifs_to_html(self, _=None):
        if self.last_motifs_fig is None:
            return
        entry = {
            "id": "nmf_true_nmf_motifs_waveforms",
            "type": "nmf_motifs",
            "decomp_mode": "true_nmf",
            "category": "True NMF Decomposition",
            "title": "Learned NMF / MCR-ALS Spectral Motifs (H)",
            "figure": self.last_motifs_fig,
            "caption": "",
        }
        self._send_plot_to_html(entry, self.motifs_send_status)

    def _on_send_heatmap_to_html(self, _=None):
        if self.last_heatmap_fig is None:
            return
        mode_key = (self.basis_info or {}).get("mode", "fixed_nnls")
        sec = self._mode_to_section(mode_key)
        entry = {
            "id": f"nmf_{mode_key}_loadings_heatmap",
            "type": "nmf_heatmap",
            "decomp_mode": mode_key,
            "category": sec,
            "title": f"{sec} — Loadings Heatmap",
            "figure": self.last_heatmap_fig,
            "caption": "",
        }
        self._send_plot_to_html(entry, self.heatmap_send_status)

    def _basis_json_bytes(self):
        if not self.basis_info:
            return io.BytesIO(b"")
        import json
        return io.BytesIO(json.dumps(self.basis_info).encode("utf-8"))

# ---------- Public builder ----------
def build_nmf_section() -> Tuple[pn.Column, NMFController]:
    ctrl = NMFController()
    return ctrl.section, ctrl
