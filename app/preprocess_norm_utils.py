# app/preprocess_norm_utils.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import panel as pn
import bokeh.plotting
from bokeh.models import ColumnDataSource, BoxAnnotation, CustomJS
from bokeh.events import SelectionGeometry
from bokeh.palettes import Category10, Turbo256

from common_plot import plot_multi, apply_export_prefix_to_pane, TitledPlotPane

pn.extension("bokeh")  # safe if already called; Panel guards it

OK = "OK:"
WARN = "Warning:"

def ok(msg: str) -> str:
    return f"{OK} {msg}"

def warn(msg: str) -> str:
    return f"{WARN} {msg}"

def _palette(n: int):
    import common_plot
    return common_plot._palette(n)

@dataclass
class NormalizationController:
    """
    Normalization preview via Box Select:
      - For each sample, user drags a box; we find the tallest peak inside [xmin,xmax],
        grow left/right while non-increasing, clamp to selection, and FILL the AUC in red.
      - Visualization is pure JS for responsiveness.
      - On 'Apply normalization', we recompute AUC in Python with the same rule and divide trace.
    """
    # Inputs come from previous stage (e.g., smoothed or raw depending on user path)
    current_by_sample: Dict[str, pd.DataFrame] = field(default_factory=dict)

    # Outputs
    normalized_by_sample: Dict[str, pd.DataFrame] = field(default_factory=dict)

    # UI elements
    before_pane: TitledPlotPane = field(default_factory=lambda: TitledPlotPane(sizing_mode="stretch_width"))
    after_pane: TitledPlotPane = field(default_factory=lambda: TitledPlotPane(sizing_mode="stretch_width"))
    status: pn.pane.Markdown = field(default_factory=lambda: pn.pane.Markdown("", sizing_mode="stretch_width"))

    apply_btn: pn.widgets.Button = field(default_factory=lambda: pn.widgets.Button(name="Normalize by Area", button_type="success", disabled=True))
    apply_height_btn: pn.widgets.Button = field(default_factory=lambda: pn.widgets.Button(name="Normalize by Height", button_type="warning", disabled=True))
    apply_pqn_btn: pn.widgets.Button = field(default_factory=lambda: pn.widgets.Button(name="Normalize by PQN", button_type="primary", disabled=True))
    apply_total_area_btn: pn.widgets.Button = field(default_factory=lambda: pn.widgets.Button(name="Normalize by Total Area (L1)", button_type="primary", disabled=True))
    apply_all_btn: pn.widgets.Button = field(default_factory=lambda: pn.widgets.Button(name="Apply Chosen Parameters to ALL Samples", button_type="success", disabled=True))
    skip_btn: pn.widgets.Button = field(default_factory=lambda: pn.widgets.Button(name="Skip normalization (use input data)", button_type="danger", disabled=True))
    ce_velocity_chk: pn.widgets.Checkbox = field(default_factory=lambda: pn.widgets.Checkbox(name="Apply CE velocity area correction (I / t_m)", value=True))
    exploratory_chk: pn.widgets.Checkbox = field(default_factory=lambda: pn.widgets.Checkbox(name="Exploratory mode (10 random samples for fast tuning)", value=True))
    resample_btn: pn.widgets.Button = field(default_factory=lambda: pn.widgets.Button(name="Resample 10", button_type="default", width=110))

    export_name: pn.widgets.TextInput = field(default_factory=lambda: pn.widgets.TextInput(name="Normalized CSV filename", value="normalized.csv"))
    export_btn: pn.widgets.FileDownload = field(default_factory=lambda: pn.widgets.FileDownload(label="Export normalized CSV", filename="normalized.csv", button_type="primary", embed=False, auto=False, callback=lambda: None, disabled=True))
    export_status: pn.pane.Markdown = field(default_factory=lambda: pn.pane.Markdown("", sizing_mode="stretch_width"))

    preproc_offset: pn.widgets.FloatSlider = field(default_factory=lambda: pn.widgets.FloatSlider(name="Vertical offset (preview)", start=0.0, end=10.0, step=0.5, value=0.0, sizing_mode="stretch_width"))
    asinh_toggle: pn.widgets.Checkbox = field(default_factory=lambda: pn.widgets.Checkbox(name="Use asinh transform (preview)", value=True))

    post_offset: pn.widgets.FloatSlider = field(default_factory=lambda: pn.widgets.FloatSlider(name="Vertical offset (normalized)", start=0.0, end=1.0, step=0.05, value=0.0, sizing_mode="stretch_width"))
    post_asinh: pn.widgets.Checkbox = field(default_factory=lambda: pn.widgets.Checkbox(name="Use asinh transform (normalized)", value=True))

    # Internal
    _sel_box: Optional[BoxAnnotation] = None
    _sel_state: ColumnDataSource = field(default_factory=lambda: ColumnDataSource(dict(xmin=[np.nan], xmax=[np.nan])))
    _auc_patch_by_sample: Dict[str, ColumnDataSource] = field(default_factory=dict)
    _exploratory_keys: list = field(default_factory=list)
    _last_chosen_method: Optional[str] = None
    _preview_normalized: Dict[str, pd.DataFrame] = field(default_factory=dict)

    # Section container for app layout
    section: pn.Column = field(init=False)

    def __post_init__(self):
        self.export_name.param.watch(lambda e: setattr(self.export_btn, "filename", e.new or "normalized.csv"), "value")

        # Build initial figure
        self._render_before_fig()

        # Wire actions
        self.apply_btn.on_click(lambda _: self._run_norm_action(method="area"))
        self.apply_height_btn.on_click(lambda _: self._run_norm_action(method="height"))
        self.apply_pqn_btn.on_click(lambda _: self._run_norm_action(method="pqn"))
        self.apply_total_area_btn.on_click(lambda _: self._run_norm_action(method="total_area"))
        self.apply_all_btn.on_click(lambda _: self._apply_to_all_samples())
        self.resample_btn.on_click(self._on_resample_exploratory)
        self.exploratory_chk.param.watch(self._on_exploratory_toggle, "value")
        self.skip_btn.on_click(self._on_skip)
        self.export_btn.callback = self._export_bytes
        self.preproc_offset.param.watch(self._on_params_changed, "value")
        self.asinh_toggle.param.watch(self._on_params_changed, "value")
        self.post_offset.param.watch(lambda _: self._update_after_plot(), "value")
        self.post_asinh.param.watch(lambda _: self._update_after_plot(), "value")

        # Top-level section
        self.section = pn.Column(
            pn.pane.Markdown("### Normalization (Internal Standard Peak, PQN, or Total Area)"),
            pn.pane.Markdown(
                "_**Performance note:** Applying normalization (especially PQN or peak AUC integration) to ALL samples on large cohorts may take several seconds. Tune parameters on the 10-sample exploratory preview first._",
                styles={"color": "#555"},
                sizing_mode="stretch_width",
            ),
            pn.Row(self.exploratory_chk, self.resample_btn, pn.Spacer(width=12), self.ce_velocity_chk),
            pn.Row(self.preproc_offset, self.asinh_toggle),
            self.before_pane,
            pn.Row(
                self.apply_btn, pn.Spacer(width=6),
                self.apply_height_btn, pn.Spacer(width=6),
                self.apply_pqn_btn, pn.Spacer(width=6),
                self.apply_total_area_btn, pn.Spacer(width=6),
                self.skip_btn,
            ),
            pn.Row(self.apply_all_btn),
            self.status,
            pn.layout.Divider(),
            pn.pane.Markdown("**Preview of normalized curves:**"),
            pn.Row(self.post_offset, self.post_asinh),
            self.after_pane,
            pn.Row(self.export_name, self.export_btn),
            self.export_status,
            sizing_mode="stretch_width",
            visible=False,  # unlocked by app once input is available
        )

    def _get_active_preview_dict(self) -> Dict[str, pd.DataFrame]:
        if not self.current_by_sample:
            return {}
        all_keys = list(self.current_by_sample.keys())
        if not self.exploratory_chk.value or len(all_keys) <= 10:
            return self.current_by_sample
        valid = [k for k in self._exploratory_keys if k in self.current_by_sample]
        if len(valid) != 10:
            rng = np.random.default_rng()
            valid = list(rng.choice(all_keys, size=10, replace=False))
            self._exploratory_keys = valid
        return {k: self.current_by_sample[k] for k in valid}

    def _on_resample_exploratory(self, _=None):
        if not self.current_by_sample:
            return
        all_keys = list(self.current_by_sample.keys())
        if len(all_keys) > 10:
            rng = np.random.default_rng()
            self._exploratory_keys = list(rng.choice(all_keys, size=10, replace=False))
        self._render_before_fig()
        if self._last_chosen_method:
            self._run_norm_action(self._last_chosen_method)

    def _on_exploratory_toggle(self, event):
        self._render_before_fig()
        if self._preview_normalized or self.normalized_by_sample:
            self._update_after_plot()

    def _on_params_changed(self, event):
        self._render_before_fig()
        if self.normalized_by_sample:
            self._update_after_plot()

    def _update_after_plot(self):
        target = self._preview_normalized if (self.exploratory_chk.value and self._preview_normalized) else self.normalized_by_sample
        if not target:
            return
        t = "Normalized curves (10-sample exploratory preview)" if (self.exploratory_chk.value and len(self.current_by_sample) > 10 and target is self._preview_normalized) else "Normalized curves"
        try:
            fig_after = plot_multi(target, title=t, xlab="time", ylab="intensity (normalized)", offset=self.post_offset.value, asinh=self.post_asinh.value, line_width=2)
            self.after_pane.object = fig_after
            from common_plot import apply_export_prefix_to_pane
            prefix = getattr(self, "export_prefix", "CE_analysis")
            apply_export_prefix_to_pane(self.after_pane, prefix)
        except Exception:
            pass

    # ------------------------ FIGURE + JS wiring ------------------------

    def _render_before_fig(self):
        if not self.current_by_sample:
            self.before_pane.object = None
            self.apply_btn.disabled = True
            self.skip_btn.disabled = True
            return

        active_dict = self._get_active_preview_dict()
        n = len(active_dict)
        colors = _palette(n)

        off = self.preproc_offset.value
        ash = self.asinh_toggle.value

        sub_note = f" (Exploratory: {n}/{len(self.current_by_sample)} random samples)" if n < len(self.current_by_sample) else ""
        fig = bokeh.plotting.figure(
            title=f"Normalization preview{sub_note} — Box select a region; AUC of tallest peak is filled (red)",
            height=400, sizing_mode="stretch_width",
            x_axis_label="time", 
            y_axis_label="fluorescence (asinh)" if ash else "fluorescence (raw)",
            tools="pan,wheel_zoom,box_zoom,box_select,reset,save,hover",
            active_drag="box_select",
        )
        fig.xgrid.grid_line_color = None
        fig.ygrid.grid_line_color = None

        # Grey selection indicator band
        xmin_prev = float(self._sel_state.data.get("xmin", [np.nan])[0])
        xmax_prev = float(self._sel_state.data.get("xmax", [np.nan])[0])
        has_sel = np.isfinite(xmin_prev) and np.isfinite(xmax_prev)
        if has_sel and xmax_prev < xmin_prev:
            xmin_prev, xmax_prev = xmax_prev, xmin_prev

        sel_box = BoxAnnotation(
            left=xmin_prev if has_sel else None,
            right=xmax_prev if has_sel else None,
            fill_alpha=0.15, fill_color="gray", line_color=None, level="underlay"
        )
        fig.add_layout(sel_box)
        self._sel_box = sel_box

        # One source + one AUC patch per sample; invisible points for geometry
        self._auc_patch_by_sample.clear()
        off = self.preproc_offset.value
        ash = self.asinh_toggle.value

        for i, (name, df) in enumerate(active_dict.items()):
            x = df["time"].to_numpy()
            y = df["intensity"].to_numpy()
            
            # Apply transforms for DISPLAY Source
            y_disp = y.copy()
            if ash:
                y_disp = np.arcsinh(y_disp)
            y_disp = y_disp - i * off

            src = ColumnDataSource(dict(x=x, y=y_disp))
            fig.line("x","y", source=src, color=colors[i % len(colors)], legend_label=str(name)[:12], line_width=2)

            # Invisible scatter to capture selection; suppress selection visuals
            fig.scatter(
                "x","y", source=src, size=3,
                alpha=0.001, line_alpha=0.001,
                nonselection_fill_alpha=0.0, nonselection_line_alpha=0.0,
                selection_fill_alpha=0.0, selection_line_alpha=0.0,
                hover_fill_alpha=0.0, hover_line_alpha=0.0,
            )
            
            px_init, py_init = [], []
            if has_sel:
                points_idx = np.where((x >= xmin_prev) & (x <= xmax_prev))[0]
                if len(points_idx) > 0:
                    best = int(points_idx[np.argmax(y_disp[points_idx])])
                    L, R = best, best
                    eps = 1e-9
                    while L > 0 and y_disp[L-1] <= y_disp[L] + eps:
                        L -= 1
                    while R < len(y_disp) - 1 and y_disp[R+1] <= y_disp[R] + eps:
                        R += 1
                    while L < best and x[L] < xmin_prev:
                        L += 1
                    while R > best and x[R] > xmax_prev:
                        R -= 1
                    if L < R:
                        base_y = - (i * off)
                        px_init = list(x[L:R+1]) + list(x[L:R+1][::-1])
                        py_init = list(y_disp[L:R+1]) + [base_y] * len(x[L:R+1])

            auc_src = ColumnDataSource(dict(px=px_init, py=py_init))
            fig.patch("px","py", source=auc_src, fill_color="red", fill_alpha=0.35, line_color=None)
            self._auc_patch_by_sample[name] = auc_src

            # Per-sample JS callback (robust; no list args)
            cb = CustomJS(args=dict(
                src=src, auc_src=auc_src, selbox=sel_box, sel_state=self._sel_state,
                sample_idx=i, offset_val=off
            ), code="""
                const g = cb_obj.geometry || {};
                const x0 = g.x0, x1 = g.x1;

                // Update grey band
                if (x0 == null || x1 == null) {
                    selbox.left = null; selbox.right = null;
                } else {
                    selbox.left = Math.min(x0, x1);
                    selbox.right = Math.max(x0, x1);
                }

                // Clear AUC
                auc_src.data = {px:[], py:[]};

                if (x0 == null || x1 == null) {
                    sel_state.data = {xmin:[NaN], xmax:[NaN]}; sel_state.change.emit();
                    auc_src.change.emit();
                    return;
                }

                const xmin = Math.min(x0, x1), xmax = Math.max(x0, x1);
                sel_state.data = {xmin:[xmin], xmax:[xmax]};
                sel_state.change.emit();

                const x = src.data.x, y = src.data.y;
                const points_idx = [];
                for (let i=0;i<x.length;i++) if (x[i]>=xmin && x[i]<=xmax) points_idx.push(i);
                if (points_idx.length === 0) { auc_src.change.emit(); return; }

                // Apex
                let best = -1, besty = -Infinity;
                for (const i of points_idx) { if (y[i] > besty) { besty = y[i]; best = i; } }
                if (best < 0) { auc_src.change.emit(); return; }

                // Grow left/right while non-increasing; clamp to selection window
                const eps = 1e-9;
                let L = best, R = best;
                while (L > 0 && y[L-1] <= y[L] + eps) L--;
                while (R < y.length-1 && y[R+1] <= y[R] + eps) R++;

                while (L < best && x[L] < xmin) L++;
                while (R > best && x[R] > xmax) R--;

                if (L >= R) { auc_src.change.emit(); return; }

                // Build polygon to baseline (which is now - (sample_idx * offset_val))
                const px = [], py = [];
                const base_y = - (sample_idx * offset_val);
                for (let i=L;i<=R;i++) { px.push(x[i]); py.push(y[i]); }
                for (let i=R;i>=L;i--) { px.push(x[i]); py.push(base_y); }

                auc_src.data = {px, py};
                auc_src.change.emit();

                // Clear selection highlight
                try { src.selected.indices = []; } catch(_) {}
            """)
            fig.js_on_event(SelectionGeometry, cb)

        if fig.legend:
            fig.legend.click_policy = "hide"
            
        self.before_pane.object = fig
        from common_plot import plot_multi, apply_export_prefix_to_pane, TitledPlotPane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.before_pane, prefix)
        # Enable buttons with data present
        self.apply_btn.disabled = False
        self.apply_height_btn.disabled = False
        self.apply_pqn_btn.disabled = False
        self.apply_total_area_btn.disabled = False
        self.skip_btn.disabled = False
        self.status.object = ok("Drag a box on the left figure for internal-standard normalization, or use PQN / Total Area directly.")

    # ------------------------ APPLY / SKIP ------------------------

    def _maybe_velocity_correct(self, by_sample: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        if not self.ce_velocity_chk.value:
            return by_sample
        import CEtools as cet
        out = {}
        for nm, df in by_sample.items():
            t = df["time"].to_numpy(dtype=float)
            y = df["intensity"].to_numpy(dtype=float)
            out[nm] = pd.DataFrame({"time": t, "intensity": cet.ce_velocity_correction(t, y)})
        return out

    def _compute_normalized_dict(self, src_dict: Dict[str, pd.DataFrame], method: str) -> Optional[Dict[str, pd.DataFrame]]:
        import CEtools as cet
        src = self._maybe_velocity_correct(src_dict)
        if method == "pqn":
            out, _ = cet.normalize_pqn(src)
            return out
        if method == "total_area":
            out, _ = cet.normalize_total_area(src)
            return out

        xmin = float(self._sel_state.data.get("xmin", [np.nan])[0])
        xmax = float(self._sel_state.data.get("xmax", [np.nan])[0])
        if not np.isfinite(xmin) or not np.isfinite(xmax):
            self.status.object = warn("Select a region with Box Select before applying peak normalization (or use PQN / Total Area).")
            return None
        if xmax < xmin:
            xmin, xmax = xmax, xmin

        out: Dict[str, pd.DataFrame] = {}
        for name, df in src.items():
            x = df["time"].to_numpy(dtype=float)
            y = df["intensity"].to_numpy(dtype=float)
            sel = (x >= xmin) & (x <= xmax)
            idx = np.where(sel)[0]
            if idx.size == 0:
                out[name] = df.copy()
                continue
            best = int(idx[int(np.argmax(y[idx]))])
            if method == "height":
                norm_val = float(y[best])
            else:
                eps = 1e-9
                L, R = best, best
                while L > 0 and y[L - 1] <= y[L] + eps:
                    L -= 1
                while R < len(y) - 1 and y[R + 1] <= y[R] + eps:
                    R += 1
                while L < best and x[L] < xmin:
                    L += 1
                while R > best and x[R] > xmax:
                    R -= 1
                if L >= R:
                    out[name] = df.copy()
                    continue
                norm_val = float(np.trapz(np.clip(y[L:R+1], 0, None), x[L:R+1]))
            if np.isfinite(norm_val) and norm_val > 0:
                out[name] = pd.DataFrame({"time": x, "intensity": y / norm_val})
            else:
                out[name] = df.copy()
        return out

    def _run_norm_action(self, method: str):
        if not self.current_by_sample:
            self.status.object = warn("No input data to normalize.")
            return
        self._last_chosen_method = method
        is_expl = bool(self.exploratory_chk.value) and len(self.current_by_sample) > 10
        target_in = self._get_active_preview_dict() if is_expl else self.current_by_sample
        out = self._compute_normalized_dict(target_in, method)
        if out is None:
            return
        vel_note = " with CE velocity (I/t_m)" if self.ce_velocity_chk.value else ""
        if is_expl:
            self._preview_normalized = out
            self.apply_all_btn.disabled = False
            self._update_after_plot()
            self.status.object = ok(
                f"Exploratory preview ({len(out)}/{len(self.current_by_sample)} samples) normalized by **{method}**{vel_note}. "
                "When satisfied, click **Apply Chosen Parameters to ALL Samples**."
            )
        else:
            self._preview_normalized = {}
            self.normalized_by_sample = out
            self.apply_all_btn.disabled = False
            self._update_after_plot()
            self.export_btn.disabled = False
            self.export_status.object = ok("Ready to export normalized CSV.")
            self.status.object = ok(f"Normalization by **{method}**{vel_note} applied to all {len(out)} samples.")

    def _apply_to_all_samples(self):
        if not self.current_by_sample or not self._last_chosen_method:
            self.status.object = warn("Choose a normalization method first.")
            return
        out = self._compute_normalized_dict(self.current_by_sample, self._last_chosen_method)
        if out is None:
            return
        self.normalized_by_sample = out
        if not self.exploratory_chk.value or not self._preview_normalized:
            self._preview_normalized = {k: out[k] for k in self._exploratory_keys if k in out} if self.exploratory_chk.value else {}
            self._update_after_plot()
        self.export_btn.disabled = False
        self.export_status.object = ok(f"Ready to export normalized CSV ({len(out)} samples).")
        self.status.object = ok(f"Applied **{self._last_chosen_method}** normalization to ALL {len(out)} samples.")

    def _normalize_global(self, method: str = "pqn"):
        self._run_norm_action(method)

    def _normalize(self, method: str = "area"):
        self._run_norm_action(method)

    def _on_skip(self, _=None):
        # Keep input dataset as current without plotting
        self.normalized_by_sample = {k: v.copy() for k, v in self.current_by_sample.items()}
        self._preview_normalized = {}
        self.after_pane.object = None
        self.export_btn.disabled = False
        self.export_status.object = ok("You can export this dataset (no normalization applied).")
        self.status.object = ok("Skipped normalization. Using input data (plotting skipped).")

    # ------------------------ EXPORT ------------------------

    def _export_bytes(self):
        if not self.normalized_by_sample:
            self.export_status.object = warn("No normalized data to export.")
            return None
        # Wide CSV: time + one column per sample
        names = list(self.normalized_by_sample.keys())
        base_time = self.normalized_by_sample[names[0]]["time"].to_numpy()
        merged = pd.DataFrame({"time": base_time})
        for nm in names:
            merged[nm] = self.normalized_by_sample[nm]["intensity"].to_numpy()
        bio = __import__("io").BytesIO()
        merged.to_csv(bio, index=False)
        bio.seek(0)
        return bio

# --- Compatibility shim for older app code ---
from typing import Dict, Tuple
import pandas as pd
import panel as pn

def build_normalization_section(
    initial_by_sample: Dict[str, pd.DataFrame] | None = None,
) -> Tuple[pn.Column, "NormalizationController"]:
    """
    Back-compat factory. Returns (section, controller).
    - initial_by_sample: optional dict{name -> DataFrame(time,intensity)} to pre-load.
    """
    ctrl = NormalizationController(current_by_sample=initial_by_sample or {})
    # Section visibility: show only when data is present
    ctrl.section.visible = bool(ctrl.current_by_sample)
    if ctrl.current_by_sample:
        ctrl._render_before_fig()
        ctrl.apply_btn.disabled = False
        ctrl.skip_btn.disabled = False
    else:
        ctrl.before_pane.object = None
        ctrl.apply_btn.disabled = True
        ctrl.skip_btn.disabled = True
    return ctrl.section, ctrl
