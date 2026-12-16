# ======================================
# FILE: app/preprocess_smooth_utils.py
# ======================================
from __future__ import annotations
from typing import Dict
import io, zipfile
import numpy as np
import pandas as pd
import panel as pn
from common_plot import apply_export_prefix_to_pane, plot_multi, TitledPlotPane
from scipy.signal import savgol_filter

OK = "OK:"
WARN = "Warning:"
def ok(m): return f"{OK} {m}"
def warn(m): return f"{WARN} {m}"

class SmoothController:
    def __init__(self):
        self.input_by_sample: Dict[str, pd.DataFrame] = {}
        self.smoothed_by_sample: Dict[str, pd.DataFrame] = {}
        self.preview_input_by_sample: Dict[str, pd.DataFrame] = {}
        self.preview_smoothed_by_sample: Dict[str, pd.DataFrame] = {}
        self.exploratory_mode: bool = True
        self.exploratory_keys: list = []

        self.window = pn.widgets.IntSlider(name="Savgol window (odd)", start=5, end=101, step=2, value=11)
        self.poly = pn.widgets.IntSlider(name="Polyorder", start=2, end=5, step=1, value=3)
        self.deriv_slider = pn.widgets.IntSlider(name="Derivative order", start=0, end=3, step=1, value=0, width=200)
        self.preproc_offset = pn.widgets.FloatSlider(name="Vertical offset", start=0.0, end=10.0, step=0.5, value=0.0, sizing_mode="stretch_width")
        self.asinh_toggle = pn.widgets.Checkbox(name="Use asinh transform", value=True)
        self.preview_btn = pn.widgets.Button(name="Show smoothing preview", button_type="primary", disabled=True)
        self.apply_btn   = pn.widgets.Button(name="Apply smoothed data", button_type="success", disabled=True)
        self.skip_btn    = pn.widgets.Button(name="Skip smoothing (use input data)", button_type="danger", disabled=True)


        self.before_pane = TitledPlotPane(sizing_mode="stretch_width")
        self.after_pane  = TitledPlotPane(sizing_mode="stretch_width")

        self.export_name = pn.widgets.TextInput(name="Smoothed filename", value="smoothed_merged.csv", width=300)
        self.export_btn  = pn.widgets.FileDownload(label="Export smoothed", filename=self.export_name.value,
                                                   button_type="primary", embed=False, auto=False,
                                                   callback=lambda: io.BytesIO(b""), disabled=True)
        self.export_status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.export_name.param.watch(lambda e: setattr(self.export_btn, "filename", e.new or "smoothed_merged.csv"), "value")

        self.preview_btn.on_click(self._on_preview_btn_click)
        self.preproc_offset.param.watch(self._on_offset_change, "value")
        self.asinh_toggle.param.watch(self._on_offset_change, "value")
        self.export_btn.callback = self._export_bytes

        self.section = pn.Column(
            pn.pane.Markdown("### Smoothing"),
            pn.Row(self.preview_btn, pn.Spacer(width=10), self.window, self.poly, self.deriv_slider),
            pn.pane.Markdown(
                "_Changes to the controls do not auto-refresh. Click **Show smoothing preview** to update the plots._",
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

    @staticmethod
    def _safe_savgol(y: np.ndarray, window: int, poly: int, deriv: int = 0) -> np.ndarray:
        n = y.size
        if n == 0:
            return y.copy()
        w = int(window)
        if w % 2 == 0:
            w -= 1
        minw = poly + 2 if (poly + 2) % 2 == 1 else (poly + 3)
        w = max(w, minw)
        w = min(w, n - 1 if (n - 1) % 2 == 1 else (n - 2))
        if w < 3:
            w = 3
        if w >= n:
            w = n - 1 if (n - 1) % 2 == 1 else n - 2
        d_eff = max(0, min(int(deriv), int(poly)))
        return savgol_filter(y, window_length=int(w), polyorder=int(poly), deriv=d_eff, mode="interp")

    def _on_preview_btn_click(self, _):
        self._calculate_smoothing()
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

    def _run_smoothing_on(self, src_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        W, P, D = int(self.window.value), int(self.poly.value), int(self.deriv_slider.value)
        out: Dict[str, pd.DataFrame] = {}
        for s, df in src_dict.items():
            y = df["intensity"].to_numpy(dtype=float)
            y2 = self._safe_savgol(y, window=W, poly=P, deriv=D)
            out[s] = pd.DataFrame({"time": df["time"].to_numpy(), "intensity": y2})
        return out

    def _calculate_smoothing(self, apply_all: bool = False):
        if not self.input_by_sample:
            self.status.object = warn("No input for smoothing. Apply despiked data first.")
            return
        if apply_all or not self.exploratory_mode or len(self.input_by_sample) <= 10:
            self.smoothed_by_sample = self._run_smoothing_on(self.input_by_sample)
            self.preview_input_by_sample = self._get_preview_input()
            self.preview_smoothed_by_sample = {k: self.smoothed_by_sample[k] for k in self.preview_input_by_sample}
        else:
            self.preview_input_by_sample = self._get_preview_input()
            self.preview_smoothed_by_sample = self._run_smoothing_on(self.preview_input_by_sample)
            self.smoothed_by_sample = {}

    def _update_plots(self):
        if not self.input_by_sample:
            return
        off = self.preproc_offset.value
        ash = self.asinh_toggle.value
        inp_disp = self.preview_input_by_sample if self.preview_input_by_sample else self._get_preview_input()
        out_disp = self.preview_smoothed_by_sample if self.preview_smoothed_by_sample else (self.smoothed_by_sample if self.smoothed_by_sample else inp_disp)
        sub_note = f" ({len(inp_disp)}/{len(self.input_by_sample)} exploratory)" if len(inp_disp) < len(self.input_by_sample) else ""

        b = plot_multi(inp_disp, f"Before smoothing (input){sub_note}", offset=off, asinh=ash)
        a = plot_multi(out_disp, f"After smoothing{sub_note}", offset=off, asinh=ash)

        if hasattr(b, "x_range") and hasattr(a, "x_range"):
            a.x_range = b.x_range; a.y_range = b.y_range
        self.before_pane.object = b; self.after_pane.object = a

        if self.preview_smoothed_by_sample or self.smoothed_by_sample:
            self.apply_btn.disabled = False
            self.export_btn.disabled = not bool(self.smoothed_by_sample)
            if self.smoothed_by_sample:
                self.export_status.object = ok("Smoothed data ready to export.")
            if int(self.deriv_slider.value) > 0:
                self.status.object = warn("Smoothing preview updated (derivative mode produces signed traces — avoid zero-clipping or direct NMF).")
            elif sub_note:
                self.status.object = ok(f"Exploratory smoothing preview updated ({len(inp_disp)}/{len(self.input_by_sample)} samples). Click 'Apply smoothed data' to apply to ALL {len(self.input_by_sample)} samples.")
            else:
                self.status.object = ok("Smoothing preview updated.")

    def _export_bytes(self) -> io.BytesIO:
        if not self.smoothed_by_sample:
            self.export_status.object = warn("No smoothed data to export.")
            return io.BytesIO(b"")
        names = list(self.smoothed_by_sample.keys())
        t0 = self.smoothed_by_sample[names[0]]["time"].to_numpy()
        same = all(
            df["time"].to_numpy().shape == t0.shape and np.allclose(df["time"].to_numpy(), t0, rtol=1e-9, atol=1e-12)
            for df in self.smoothed_by_sample.values()
        )
        bio = io.BytesIO()
        if same:
            merged = pd.DataFrame({"time": t0})
            for nm in names:
                merged[nm] = self.smoothed_by_sample[nm]["intensity"].to_numpy()
            merged.to_csv(bio, index=False)
            self.export_status.object = ok("Exporting merged smoothed CSV.")
            bio.seek(0); return bio
        with zipfile.ZipFile(bio, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for nm, df in self.smoothed_by_sample.items():
                zf.writestr(f"{nm}.csv", df.to_csv(index=False))
        self.export_status.object = warn("Time stamps differ; exported per-sample CSVs as ZIP.")
        bio.seek(0); return bio

def build_smoothing_section():
    ctrl = SmoothController()
    return ctrl.section, ctrl
