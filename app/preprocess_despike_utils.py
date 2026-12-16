# ======================================
# FILE: app/preprocess_despike_utils.py
# ======================================
from __future__ import annotations
from typing import Dict
import io
import numpy as np
import pandas as pd
import panel as pn
import bokeh.plotting  
from common_plot import apply_export_prefix_to_pane, plot_multi, TitledPlotPane

OK = "OK:"
WARN = "Warning:"
def ok(m): return f"{OK} {m}"
def warn(m): return f"{WARN} {m}"

class DespikeController:
    def __init__(self):
        # I/O datasets
        self.input_by_sample: Dict[str, pd.DataFrame] = {}
        self.output_by_sample: Dict[str, pd.DataFrame] = {}
        self.preview_input_by_sample: Dict[str, pd.DataFrame] = {}
        self.preview_output_by_sample: Dict[str, pd.DataFrame] = {}
        self.exploratory_mode: bool = True
        self.exploratory_keys: list = []

        # Widgets (parameters)
        self.window = pn.widgets.IntSlider(name="Neighborhood window (odd)", start=3, end=101, step=2, value=5, width=260)
        self.z_thresh = pn.widgets.FloatSlider(name="Z-score threshold", start=2.0, end=10.0, step=0.1, value=5.0, width=220)
        self.preproc_offset = pn.widgets.FloatSlider(name="Vertical offset", start=0.0, end=10.0, step=0.5, value=0.0, sizing_mode="stretch_width")
        self.asinh_toggle = pn.widgets.Checkbox(name="Use asinh transform", value=True)

        # Actions
        self.preview_btn = pn.widgets.Button(name="Show despiking preview", button_type="primary", disabled=True)
        self.apply_btn   = pn.widgets.Button(name="Apply despiked data", button_type="success", disabled=True)
        self.skip_btn    = pn.widgets.Button(name="Skip despiking (use input)", button_type="danger", disabled=True)

        # Panes
        self.before_pane = TitledPlotPane(sizing_mode="stretch_width")
        self.after_pane  = TitledPlotPane(sizing_mode="stretch_width")

        # Export
        self.export_name = pn.widgets.TextInput(name="Despiked filename", value="despiked_merged.csv", width=300)
        self.export_btn  = pn.widgets.FileDownload(
            label="Export despiked", filename=self.export_name.value,
            button_type="primary", embed=False, auto=False,
            callback=lambda: io.BytesIO(b""), disabled=True
        )
        self.export_status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.export_name.param.watch(lambda e: setattr(self.export_btn, "filename", e.new or "despiked_merged.csv"), "value")

        # Wiring
        self.preview_btn.on_click(self._on_preview_btn_click)
        self.preproc_offset.param.watch(self._on_offset_change, "value")
        self.asinh_toggle.param.watch(self._on_offset_change, "value")
        self.export_btn.callback = self._export_bytes
        self.apply_btn.on_click(self._on_apply)
        self.skip_btn.on_click(self._on_skip)

        # Layout (with hint text)
        self.section = pn.Column(
            pn.pane.Markdown("### Despiking"),
            pn.Row(self.preview_btn, pn.Spacer(width=10), self.z_thresh, self.window),
            pn.pane.Markdown(
                "_Changes to the controls do not auto-refresh. Click **Show despiking preview** to update the plots._",
                styles={"color": "#555"},
                sizing_mode="stretch_width",
            ),
            pn.Row(self.preproc_offset, self.asinh_toggle),
            pn.Row(self.before_pane, pn.Spacer(width=12), self.after_pane, sizing_mode="stretch_width"),
            pn.Row(self.apply_btn, pn.Spacer(width=8), self.skip_btn),
            pn.Row(self.export_name, self.export_btn),
            self.export_status,
            self.status,
            sizing_mode="stretch_width",
            visible=False,
        )

    # ---------- helpers ----------

    def _remove_single_point_spikes(self, y: np.ndarray, window: int, z_thresh: float) -> np.ndarray:
        """Prefer CEtools.filters.remove_single_point_spikes; else robust fallback."""
        try:
            from CEtools.filters import remove_single_point_spikes  # type: ignore
            return remove_single_point_spikes(y, window=window, z_thresh=z_thresh)
        except Exception:
            y = np.asarray(y, dtype=float)
            n = y.size
            if n == 0: return y.copy()
            w = max(3, int(window) // 2 * 2 + 1)  # odd
            half = w // 2
            out = y.copy()
            for i in range(n):
                lo = max(0, i - half); hi = min(n, i + half + 1)
                win = y[lo:hi]
                med = np.median(win)
                mad = np.median(np.abs(win - med)) + 1e-12
                z = (y[i] - med) / (1.4826 * mad)
                if abs(z) >= z_thresh:
                    out[i] = med
            return out

    # ---------- actions ----------
    def _on_preview_btn_click(self, _=None):
        self._calculate_despiking()
        self._update_plots()

    def _on_offset_change(self, event):
        if self.input_by_sample:
            self._update_plots()

    def _get_preview_input(self) -> Dict[str, pd.DataFrame]:
        if not self.input_by_sample:
            return {}
        if not self.exploratory_mode or len(self.input_by_sample) <= 10:
            return self.input_by_sample
        valid = [k for k in self.exploratory_keys if k in self.input_by_sample]
        if not valid:
            rng = np.random.default_rng()
            valid = list(rng.choice(list(self.input_by_sample.keys()), size=10, replace=False))
            self.exploratory_keys = valid
        return {k: self.input_by_sample[k] for k in valid}

    def _run_despiking_on(self, src_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        z = float(self.z_thresh.value)
        w = int(self.window.value) | 1  # force odd
        out: Dict[str, pd.DataFrame] = {}
        for nm, df in src_dict.items():
            t = df["time"].to_numpy()
            y = df["intensity"].to_numpy()
            try:
                y2 = self._remove_single_point_spikes(y, window=w, z_thresh=z)
            except Exception as e:
                self.status.object = f"Despike failed for {nm}: {e}"
                y2 = y
            out[nm] = pd.DataFrame({"time": t, "intensity": y2})
        return out

    def _calculate_despiking(self, apply_all: bool = False):
        if not self.input_by_sample:
            self.status.object = "No input data. Convert files and unlock preprocessing first."
            return
        if apply_all or not self.exploratory_mode or len(self.input_by_sample) <= 10:
            self.output_by_sample = self._run_despiking_on(self.input_by_sample)
            self.preview_input_by_sample = self._get_preview_input()
            self.preview_output_by_sample = {k: self.output_by_sample[k] for k in self.preview_input_by_sample}
        else:
            self.preview_input_by_sample = self._get_preview_input()
            self.preview_output_by_sample = self._run_despiking_on(self.preview_input_by_sample)
            self.output_by_sample = {}

    def _update_plots(self):
        if not self.input_by_sample:
            return

        off = self.preproc_offset.value
        ash = self.asinh_toggle.value
        inp_disp = self.preview_input_by_sample if self.preview_input_by_sample else self._get_preview_input()
        out_disp = self.preview_output_by_sample if self.preview_output_by_sample else (self.output_by_sample if self.output_by_sample else inp_disp)
        sub_note = f" ({len(inp_disp)}/{len(self.input_by_sample)} exploratory)" if len(inp_disp) < len(self.input_by_sample) else ""

        p_before = plot_multi(inp_disp, f"Before: original{sub_note}", offset=off, asinh=ash)
        p_after = plot_multi(out_disp, f"After: despiked{sub_note}", offset=off, asinh=ash)

        if hasattr(p_before, "x_range") and hasattr(p_after, "x_range"):
            p_after.x_range = p_before.x_range
            p_after.y_range = p_before.y_range
        self.before_pane.object = p_before
        self.after_pane.object = p_after

        if self.preview_output_by_sample or self.output_by_sample:
            self.apply_btn.disabled = False
            self.export_btn.disabled = not bool(self.output_by_sample)
            if self.output_by_sample:
                self.export_status.object = ok("Ready to export despiked CSV.")
            if sub_note:
                self.status.object = f"Exploratory preview updated ({len(inp_disp)}/{len(self.input_by_sample)} samples). Click 'Apply despiked data' to apply to ALL {len(self.input_by_sample)} samples."
            else:
                self.status.object = "Preview updated. If satisfied, click 'Apply despiked data' to continue."

    def _on_apply(self, _=None):
        if not self.input_by_sample:
            self.status.object = "Nothing to apply."
            return
        if len(self.output_by_sample) < len(self.input_by_sample):
            self._calculate_despiking(apply_all=True)
        self.export_btn.disabled = False
        self.export_status.object = ok(f"Ready to export despiked CSV ({len(self.output_by_sample)} samples).")
        self.status.object = ok(f"Despiked data applied to ALL {len(self.output_by_sample)} samples.")

    def _on_skip(self, _=None):
        if not self.input_by_sample:
            self.status.object = "No input data to skip."
            return
        self.output_by_sample = {k: v.copy() for k, v in self.input_by_sample.items()}
        self.before_pane.object = None
        self.after_pane.object = None
        self.apply_btn.disabled = False
        self.export_btn.disabled = True  # unchanged dataset
        self.export_status.object = ""
        self.status.object = "Skipped despiking. Using input data (plotting skipped)."

    def _export_bytes(self):
        if not self.output_by_sample:
            self.export_status.object = "No data to export."
            return None
        names = list(self.output_by_sample.keys())
        base_time = self.output_by_sample[names[0]]["time"].to_numpy()
        merged = pd.DataFrame({"time": base_time})
        for nm in names:
            merged[nm] = self.output_by_sample[nm]["intensity"].to_numpy()
        bio = io.BytesIO()
        merged.to_csv(bio, index=False)
        bio.seek(0)
        return bio


def build_despike_section():
    """Factory returning (section, controller) for app assembly."""
    ctrl = DespikeController()
    return ctrl.section, ctrl
