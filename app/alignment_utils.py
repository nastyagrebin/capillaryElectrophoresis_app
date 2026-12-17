# ===============================
# FILE: app/alignment_utils.py
# ===============================
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Callable
import io
import numpy as np
import pandas as pd
import panel as pn
import bokeh.plotting
import bokeh.models
from bokeh.palettes import Category10, Turbo256
from bokeh.models import BoxAnnotation
from common_plot import apply_export_prefix_to_pane, TitledPlotPane
import common_plot

OK = "OK:"; WARN = "Warning:"
def ok(m:str)->str: return f"{OK} {m}"
def warn(m:str)->str: return f"{WARN} {m}"

pn.extension()

class AlignmentController:
    """
    Semi-manual anchor selection and alignment (Panel + Bokeh).

    External API:
      - set_input(by_sample: {name: DataFrame(time, intensity)})
      - on_aligned: Optional[Callable[[pd.DataFrame, pd.DataFrame, bool], None]]
        -> called as on_aligned(P, Y, rows_are_traces=False) after "Align curves"
      - add_aligned_listener(fn): legacy hook, receives aligned_by_sample dict for previews/exports
    """
    def __init__(self):
        # ---------- Data in/out ----------
        self.input_by_sample: Dict[str, pd.DataFrame] = {}
        self.pseudotimes_df: Optional[pd.DataFrame] = None  # P (rows=timepoints, cols=samples)

        # ---------- Internal state ----------
        self._colors: List[str] = []
        self._samples: List[str] = []
        self._times: Optional[np.ndarray] = None
        self._anchor_idx: int = 0
        self._N: int = 0
        self._anchors_per_sample: Dict[str, List[Tuple[float,float]]] = {}

        # ---------- UI widgets ----------
        self.n_anchors_input = pn.widgets.IntInput(name="Number of anchors", value=3, start=2, end=20)
        self.start_btn       = pn.widgets.Button(name="Start anchor selection", button_type="primary", disabled=True)
        self.use_sel_btn     = pn.widgets.Button(
            name="Use selected range for THIS anchor (all samples)",
            button_type="primary", disabled=True
        )
        self.incorrect_samples = pn.widgets.MultiSelect(name="Samples needing correction", options=[], size=8, disabled=True)
        self.refine_sample     = pn.widgets.Select(name="Sample to refine", options=[], disabled=True)
        self.set_sample_btn    = pn.widgets.Button(name="Use selection for THIS sample", button_type="warning", disabled=True)
        self.done_anchor_btn   = pn.widgets.Button(name="Done with this anchor → Next", button_type="success", disabled=True)
        self.targets_input     = pn.widgets.TextInput(
            name="Target pseudotime values (comma-separated)",
            value="0.0, 0.1, 0.4, 0.6, 1.0",
            placeholder="e.g. 0.0, 0.25, 0.5, 0.75, 1.0",
            sizing_mode="stretch_width",
        )
        self.finalize_btn      = pn.widgets.Button(name="Align curves", button_type="primary", disabled=True)
        
        # Alignment Mode (V3: default to Auto Elastic COW so heavy Bokeh anchor picking is only loaded when requested)
        self.align_mode = pn.widgets.RadioButtonGroup(
            name="Alignment Mode", options=["Auto Elastic (COW)", "Align to Reference", "Manual Targets"], value="Auto Elastic (COW)",
            sizing_mode="stretch_width"
        )
        self.reference_sample = pn.widgets.Select(name="Reference Sample (optional for COW)", options=[], disabled=False)
        self.use_mobility_chk = pn.widgets.Checkbox(name="Align in Mobility Space (1/t_m)", value=True)
        self.jacobian_preserve_chk = pn.widgets.Checkbox(name="Preserve Peak Area under Warp (Jacobian |dt/dtau|)", value=True)
        self.exclude_early_min = pn.widgets.FloatInput(name="Exclude early run (min)", value=4.0, start=0.0, step=0.5, width=165)
        self.cow_segments = pn.widgets.IntInput(name="COW Segments", value=20, start=5, end=60, width=130, visible=True)
        self.cow_slack = pn.widgets.IntInput(name="COW Max Slack", value=2, start=1, end=20, width=130, visible=True)
        self.cow_exploratory_chk = pn.widgets.Checkbox(name="Exploratory COW (test on 10 random samples first)", value=True)
        self.cow_resample_btn = pn.widgets.Button(name="Resample 10", button_type="default", width=110)
        self.cow_apply_all_btn = pn.widgets.Button(name="Apply COW Parameters to ALL Samples", button_type="success", disabled=True)
        self.plot_all_aligned_btn = pn.widgets.Button(name="Plot ALL Aligned Samples (Matplotlib)", button_type="primary", disabled=True)
        self._cow_exploratory_keys: List[str] = []
        self._is_exploratory_preview: bool = False
        self.distortion_md = pn.pane.Markdown("", sizing_mode="stretch_width")
        
        self.offset_slider = pn.widgets.FloatSlider(name="Vertical offset (picking)", start=0.0, end=10.0, step=0.5, value=0.0, sizing_mode="stretch_width")
        self.asinh_toggle = pn.widgets.Checkbox(name="Use asinh transform (picking)", value=True)

        self.aligned_offset = pn.widgets.FloatSlider(name="Vertical offset (aligned)", start=0.0, end=10.0, step=0.5, value=0.0, sizing_mode="stretch_width")
        self.aligned_asinh = pn.widgets.Checkbox(name="Use asinh transform (aligned)", value=True)

        # Messages
        self.info   = pn.pane.Markdown("Load/finish Preprocess → then set anchors.", sizing_mode="stretch_width")
        self.status = pn.pane.Markdown("", sizing_mode="stretch_width")

        # Figure & selection
        self.fig: Optional[bokeh.plotting.Figure] = None
        self.sel_box: Optional[BoxAnnotation] = None
        self.scatter_sources: Dict[str, bokeh.models.ColumnDataSource] = {}
        self.anchor_sources: Dict[str, bokeh.models.ColumnDataSource]  = {}

        # Aligned preview (exploratory / <=10 samples) + separate optional full-cohort Matplotlib plot
        self.aligned_fig: Optional[bokeh.plotting.Figure] = None
        self.aligned_pane = TitledPlotPane(default_title="Aligned preview", sizing_mode="stretch_width")
        self.all_aligned_fig = None
        self.all_aligned_pane = TitledPlotPane(default_title="All aligned chromatograms", sizing_mode="stretch_width")
        self.all_aligned_section = pn.Column(
            pn.layout.Divider(),
            pn.pane.Markdown("### Full-Cohort Aligned Plot (Optional)"),
            pn.Row(self.plot_all_aligned_btn),
            self.all_aligned_pane,
            sizing_mode="stretch_width",
            visible=False,
        )

        # File upload for preprocessed CSV
        self.file_input = pn.widgets.FileInput(accept=".csv", multiple=False)
        self.file_input.param.watch(self._on_file_upload, "value")

        # CSV export (enabled after alignment)
        self.csv_name = pn.widgets.TextInput(name="Pseudotimes CSV filename", value="pseudotimes_wide.csv", width=260)
        self.csv_download = pn.widgets.FileDownload(
            label="Download Pseudotimes CSV",
            filename=self.csv_name.value, button_type="primary",
            embed=False, auto=False, callback=lambda: io.BytesIO(b""), disabled=True,
        )
        self.export_status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.csv_name.param.watch(lambda e: setattr(self.csv_download, "filename", e.new or "pseudotimes_wide.csv"), "value")
        self.csv_download.callback = self._csv_bytes

        # ---------- App integration ----------
        self.on_aligned: Optional[Callable[[pd.DataFrame, pd.DataFrame, bool], None]] = None  # P, Y, rows_are_traces
        self._aligned_listeners: List[Callable[[Dict[str, pd.DataFrame]], None]] = []  # legacy preview listeners
        self.aligned_by_sample: Dict[str, pd.DataFrame] = {}

        # ---------- Wire callbacks ----------
        self.start_btn.on_click(self._on_start)
        self.use_sel_btn.on_click(self._on_use_selection)
        self.done_anchor_btn.on_click(self._on_done_anchor)
        self.finalize_btn.on_click(self._on_finalize)
        self.cow_resample_btn.on_click(self._on_cow_resample)
        self.cow_apply_all_btn.on_click(self._on_cow_apply_all)
        self.plot_all_aligned_btn.on_click(self._on_plot_all_aligned)
        self.cow_exploratory_chk.param.watch(self._update_visibility, "value")
        self.incorrect_samples.param.watch(self._on_incorrect_change, "value")
        self.set_sample_btn.on_click(self._on_set_sample)
        self.offset_slider.param.watch(lambda _: self._build_selection_figure(), "value")
        self.asinh_toggle.param.watch(lambda _: self._build_selection_figure(), "value")
        self.aligned_offset.param.watch(lambda _: self._on_aligned_display_change(), "value")
        self.aligned_asinh.param.watch(lambda _: self._on_aligned_display_change(), "value")
        
        self.align_mode.param.watch(self._update_visibility, "value")

        # ---------- Layout ----------
        self.selection_pane = TitledPlotPane(sizing_mode="stretch_width")
        self._figure_row_placeholder = pn.Row(self.selection_pane, sizing_mode="stretch_width")
        self._exports_row = pn.Row(pn.Column(self.csv_name, self.csv_download), sizing_mode="stretch_width")

        self.anchor_section = pn.Column(
            pn.pane.Markdown("### Anchor Selection (Bokeh Interactive)"),
            pn.Row(self.n_anchors_input, pn.Spacer(width=10), self.start_btn),
            pn.Row(self.use_sel_btn, pn.Spacer(width=10), self.done_anchor_btn),
            pn.pane.Markdown(
                "_Use **Box Select** to draw a rectangle over a region. Then either apply to **all samples** "
                "or pick **specific samples** to refine below._",
                styles={"color":"#555"}, sizing_mode="stretch_width"
            ),
            pn.Row(self.incorrect_samples, pn.Spacer(width=10), self.refine_sample, pn.Spacer(width=10), self.set_sample_btn),
            pn.Row(self.offset_slider, self.asinh_toggle),
            self._figure_row_placeholder,
            sizing_mode="stretch_width",
            visible=False,
        )

        self.cow_exploratory_row = pn.Row(self.cow_exploratory_chk, self.cow_resample_btn, visible=True)

        self.section = pn.Column(
            pn.pane.Markdown("## 3) Alignment"),
            self.info,
            pn.Row(pn.pane.Markdown("Load a preprocessed CSV directly:"), self.file_input),
            pn.layout.Divider(),
            pn.pane.Markdown("### Alignment Strategy"),
            self.align_mode,
            pn.Row(self.use_mobility_chk, self.jacobian_preserve_chk, self.exclude_early_min),
            self.cow_exploratory_row,
            pn.Row(self.targets_input, self.reference_sample, self.cow_segments, self.cow_slack),
            pn.Row(self.finalize_btn, pn.Spacer(width=10), self.cow_apply_all_btn),
            pn.pane.Markdown(
                "_**Tip for amyloglucosidase-treated samples:** Uncheck **Align in Mobility Space (`1/t_m`)**, set **Exclude Early** to **`5.5` min**, and set **COW Segments = `20`**, **Max Slack = `3`**. "
                "Prioritize aligning the small but recognizable **mucin peaks** over perfectly aligning late-run spike-ins (e.g., Glc15 or Aga15). "
                "Use **Resample 10** to test several different random 10-sample subsets before applying to all samples._",
                styles={"color": "#475569", "font-size": "0.9em"},
                sizing_mode="stretch_width",
            ),
            pn.pane.Markdown(
                "_**Performance note:** Applying Auto Elastic (COW) alignment to ALL samples on large cohorts is computationally intensive and may take 30–120+ seconds. Always tune COW parameters on the 10-sample exploratory preview first._",
                styles={"color": "#555"},
                sizing_mode="stretch_width",
            ),
            self.distortion_md,
            self.anchor_section,
            pn.layout.Divider(),
            pn.pane.Markdown("### Aligned preview (Exploratory / <=10 samples)"),
            pn.Row(self.aligned_offset, self.aligned_asinh),
            self.aligned_pane,
            self.all_aligned_section,
            self._exports_row,
            self.export_status,
            self.status,
            sizing_mode="stretch_width",
            visible=True,
        )

    # ---------- External API ----------
    def _on_file_upload(self, event):
        if not self.file_input.value: return
        try:
            df = pd.read_csv(io.BytesIO(self.file_input.value))
            if "time" not in df.columns:
                self.status.object = warn("Uploaded CSV must have a 'time' column.")
                return
            
            by_sample = {}
            for col in df.columns:
                if col != "time" and col != "Unnamed: 0":
                    by_sample[col] = pd.DataFrame({"time": df["time"], "intensity": df[col]})
            
            self.set_input(by_sample)
            self.status.object = ok("Successfully loaded preprocessed data from CSV. Proceed with alignment.")
        except Exception as e:
            self.status.object = warn(f"Failed to load CSV: {e}")

    def set_input(self, by_sample: Dict[str, pd.DataFrame]) -> None:
        self.input_by_sample = {k: v.copy() for k, v in by_sample.items()}
        self._samples = list(self.input_by_sample.keys())
        self._times = self.input_by_sample[self._samples[0]]["time"].to_numpy()

        from common_plot import _palette
        n = len(self._samples)
        self._colors = _palette(n)

        self._anchor_idx = 0
        self._N = 0
        self._anchors_per_sample = {s: [] for s in self._samples}
        self.pseudotimes_df = None
        self.aligned_Y_df = None
        self.aligned_fig = None
        self.aligned_pane.object = None
        self.all_aligned_fig = None
        self.all_aligned_pane.object = None
        self.all_aligned_section.visible = False
        self.plot_all_aligned_btn.disabled = True
        self._cow_exploratory_keys = []
        self._is_exploratory_preview = False
        self.cow_apply_all_btn.disabled = True

        # Only build heavy Bokeh anchor-selection plot if an anchor mode is active
        if self.align_mode.value != "Auto Elastic (COW)":
            self._build_selection_figure()
        else:
            self.selection_pane.object = None

        self.start_btn.disabled = False
        self.use_sel_btn.disabled = True
        self.done_anchor_btn.disabled = True
        self.finalize_btn.disabled = False

        self.incorrect_samples.options = self._samples
        self.incorrect_samples.disabled = False
        self.refine_sample.options = []
        self.refine_sample.disabled = True
        self.set_sample_btn.disabled = True

        self.targets_input.value = "0.0, 0.1, 0.4, 0.6, 1.0"
        self.targets_input.name  = "Target pseudotime values (comma-separated)"

        self.csv_download.disabled = True
        self.export_status.object = ""

        self.section.visible = True
        self.info.object = (
            f"Loaded **{len(self._samples)}** samples. Defaulting to **Auto Elastic (COW)** alignment "
            "(test parameters on 10 random samples first, then apply to ALL samples). Switch to **Align to Reference** "
            "or **Manual Targets** only if you need manual Bokeh anchor picking."
        )
        self.status.object = ""
        self.reference_sample.options = ["(Cohort Median)"] + self._samples
        self.reference_sample.value = "(Cohort Median)"
        self._update_visibility()

    def _get_cow_exploratory_subset(self, resample: bool = False) -> Dict[str, pd.DataFrame]:
        if len(self._samples) <= 10:
            return self.input_by_sample
        valid = [k for k in self._cow_exploratory_keys if k in self.input_by_sample]
        if resample or len(valid) != 10:
            rng = np.random.default_rng()
            valid = list(rng.choice(self._samples, size=10, replace=False))
            self._cow_exploratory_keys = valid
        return {k: self.input_by_sample[k] for k in valid}

    def _on_cow_resample(self, _=None):
        if not self._samples:
            return
        self._get_cow_exploratory_subset(resample=True)
        if self.align_mode.value == "Auto Elastic (COW)" and self.cow_exploratory_chk.value:
            self._on_finalize()

    def _on_cow_apply_all(self, _=None):
        self._run_alignment(force_all=True)

    def _update_visibility(self, _=None):
        mode = self.align_mode.value
        is_cow = (mode == "Auto Elastic (COW)")
        self.targets_input.visible = (mode == "Manual Targets")
        self.reference_sample.visible = (mode in ["Align to Reference", "Auto Elastic (COW)"])
        self.reference_sample.disabled = (mode == "Manual Targets")
        self.cow_segments.visible = is_cow
        self.cow_slack.visible = is_cow
        self.cow_exploratory_row.visible = is_cow
        self.cow_apply_all_btn.visible = is_cow
        self.anchor_section.visible = not is_cow
        if is_cow and self.cow_exploratory_chk.value and len(self._samples) > 10:
            self.finalize_btn.name = "Test COW on 10 Samples"
        else:
            self.finalize_btn.name = "Align curves"
        # Lazy-build Bokeh anchor-picking plot only when user switches into anchor mode
        if not is_cow and self._samples and self.selection_pane.object is None:
            self._build_selection_figure()

    # ---------- Figure ----------
    def _build_selection_figure(self):
        t = self._times
        if t is None: return
        
        n_samples = len(self._samples)
        ncols = 6
        rows = int(np.ceil(n_samples / ncols)) if n_samples > 0 else 1
        total_height = 500 + max(0, rows - 1) * 30

        off = self.offset_slider.value
        ash = self.asinh_toggle.value

        p = bokeh.plotting.figure(
            height=total_height, sizing_mode="stretch_width",
            title="Select anchors by Box Select",
            x_axis_label="time (min)", 
            y_axis_label="fluorescence (asinh)" if ash else "fluorescence (raw)",
            tools="pan,box_select,box_zoom,reset,save,hover",
            active_drag="box_select",
        )
        
        p.hover.tooltips = [("x", "$x{0.000}"), ("y", "$y{0.000}"), ("sample", "@sample")]

        sel_box = BoxAnnotation(left=None, right=None, fill_alpha=0.15, fill_color="gray", line_color=None, level="underlay")
        p.add_layout(sel_box)
        self.sel_box = sel_box

        for src in self.scatter_sources.values():
            try:
                src.remove_on_change("indices", self._on_selection_change)
            except Exception:
                pass
        self.scatter_sources.clear()
        self.anchor_sources.clear()
        for i, s in enumerate(self._samples):
            df = self.input_by_sample[s]
            t_s, y_s = common_plot._extract_t_y(df)
            if ash: y_s = np.arcsinh(y_s)
            y_base = y_s.copy()
            y = y_s - i * off
            color = self._colors[i % len(self._colors)]

            p.line(t, y, color=color, line_width=2, alpha=0.9, legend_label=str(s)[:12])

            src = bokeh.models.ColumnDataSource(data=dict(x=t, y=y, sample=[s]*len(t), sample_idx=[i]*len(t), y_base=y_base))
            p.scatter(x="x", y="y", source=src, size=4, alpha=0.001, line_alpha=0.001, fill_color=color, line_color=color)
            self.scatter_sources[s] = src

            a_src = bokeh.models.ColumnDataSource(data=dict(x=[], y=[], sample_idx=[], y_base=[]))
            p.scatter(x="x", y="y", source=a_src, size=8, color="red")
            self.anchor_sources[s] = a_src

            src.selected.on_change("indices", self._on_selection_change)

        if p.legend:
            leg = p.legend[0]
            p.add_layout(leg, "below")
            leg.orientation = "horizontal"
            leg.location = "top_left"
            leg.click_policy = "hide"
            leg.label_text_font_size = "9pt"
            leg.ncols = ncols
        
        self.selection_pane.object = p
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.selection_pane, prefix)
        self.fig = p
        self._refresh_anchor_dots()

    # ---------- Selection helpers ----------
    def _compute_selected_xrange(self) -> Optional[Tuple[float,float]]:
        xs: List[float] = []
        for src in self.scatter_sources.values():
            sel = src.selected.indices
            if sel:
                xs.extend(np.asarray(src.data["x"])[sel].tolist())
        if not xs:
            return None
        return float(np.min(xs)), float(np.max(xs))

    def _update_sel_box(self, xr: Optional[Tuple[float,float]]):
        if self.sel_box is None:
            return
        if xr is None:
            self.sel_box.left = None; self.sel_box.right = None
        else:
            self.sel_box.left, self.sel_box.right = xr[0], xr[1]

    def _on_selection_change(self, attr, old, new):
        if self._N <= 0:
            return
        xr = self._compute_selected_xrange()
        self._update_sel_box(xr)

    # ---------- Anchor helpers ----------
    def _append_or_replace_anchor(self, sample: str, xy: Tuple[float,float]):
        while len(self._anchors_per_sample[sample]) < self._anchor_idx:
            self._anchors_per_sample[sample].append((np.nan, np.nan))
        if len(self._anchors_per_sample[sample]) == self._anchor_idx:
            self._anchors_per_sample[sample].append(xy)
        else:
            self._anchors_per_sample[sample][self._anchor_idx] = xy

    def _auto_pick_for_all(self, xmin: float, xmax: float):
        t = self._times; assert t is not None
        off = self.offset_slider.value
        ash = self.asinh_toggle.value
        for i,s in enumerate(self._samples):
            df = self.input_by_sample[s]
            t_s, y = common_plot._extract_t_y(df)
            if ash: y = np.arcsinh(y)
            y = y - i * off
            m = (t >= xmin) & (t <= xmax)
            if not np.any(m):
                self._append_or_replace_anchor(s, (np.nan, np.nan))
                continue
            i_local = int(np.argmax(y[m]))
            i_global = np.where(m)[0][i_local]
            self._append_or_replace_anchor(s, (float(t[i_global]), float(y[i_global])))

    def _auto_pick_for_one(self, sample: str, xmin: float, xmax: float) -> bool:
        t = self._times; assert t is not None
        df = self.input_by_sample[sample]
        i = self._samples.index(sample)
        off = self.offset_slider.value
        ash = self.asinh_toggle.value
        t_s, y = common_plot._extract_t_y(df)
        if ash: y = np.arcsinh(y)
        y = y - i * off
        m = (t >= xmin) & (t <= xmax)
        if not np.any(m):
            return False
        i_local = int(np.argmax(y[m]))
        i_global = np.where(m)[0][i_local]
        self._append_or_replace_anchor(sample, (float(t[i_global]), float(y[i_global])))
        return True

    def _refresh_anchor_dots(self):
        off = self.offset_slider.value
        ash = self.asinh_toggle.value
        for i, s in enumerate(self._samples):
            if s not in self._anchors_per_sample:
                continue
            # Recalculate Y based on current viz params
            xs = [a[0] for a in self._anchors_per_sample[s]]
            ys = []
            y_base_list = []
            df = self.input_by_sample[s]
            t_arr, y_arr = common_plot._extract_t_y(df)
            if ash: y_arr = np.arcsinh(y_arr)
            y_base_arr = y_arr.copy()
            y_disp_arr = y_arr - i * off

            for tx in xs:
                if np.isnan(tx):
                    ys.append(np.nan)
                    y_base_list.append(np.nan)
                else:
                    # find closest index
                    idx = np.abs(t_arr - tx).argmin()
                    ys.append(float(y_disp_arr[idx]))
                    y_base_list.append(float(y_base_arr[idx]))

            if s in self.anchor_sources:
                self.anchor_sources[s].data = dict(
                    x=xs,
                    y=ys,
                    sample_idx=[i] * len(xs),
                    y_base=y_base_list
                )

    def _all_current_valid(self) -> bool:
        k = self._anchor_idx
        for s in self._samples:
            if len(self._anchors_per_sample[s]) <= k: return False
            x,y = self._anchors_per_sample[s][k]
            if not (np.isfinite(x) and np.isfinite(y)): return False
        return True

    # ---------- Buttons logic ----------
    def _on_start(self, _=None):
        self._N = int(self.n_anchors_input.value)
        if self._N < 2:
            self.status.object = warn("Choose at least 2 anchors.")
            return
        for s in self._samples:
            self._anchors_per_sample[s] = []
            self.anchor_sources[s].data = dict(x=[], y=[])
        self._anchor_idx = 0
        self.use_sel_btn.disabled = False
        self.done_anchor_btn.disabled = True
        self.finalize_btn.disabled = True

        targets = ", ".join(f"{v:.3f}" for v in np.linspace(0.0, 1.0, self._N))
        self.targets_input.value = targets
        self.targets_input.name  = f"Target pseudotime values (comma-separated; length={self._N})"

        self.incorrect_samples.disabled = False
        self.refine_sample.disabled = True
        self.set_sample_btn.disabled = True
        self.info.object = f"**Anchor 1 / {self._N}** — Box-select a region, apply to all, then refine specific samples if needed."
        self.status.object = ok(f"Anchor selection started. Please draw a box on the plot for Anchor 1.")

    def _on_use_selection(self, _=None):
        xr = self._compute_selected_xrange()
        if xr is None:
            self.status.object = warn("No selection found. Draw a rectangle with Box Select.")
            return
        self._auto_pick_for_all(*xr)
        self._refresh_anchor_dots()
        self.done_anchor_btn.disabled = not self._all_current_valid()
        self.status.object = ok(f"Proposed anchors for anchor {self._anchor_idx+1}. Refine specific samples if needed, then click Next.")
        self.refine_sample.disabled = len(self.incorrect_samples.value or []) == 0
        self.set_sample_btn.disabled = self.refine_sample.disabled

    def _on_incorrect_change(self, event):
        vals = list(event.new) if event.new else []
        self.refine_sample.options = vals
        self.refine_sample.disabled = (len(vals) == 0)
        self.set_sample_btn.disabled = self.refine_sample.disabled

    def _on_set_sample(self, _=None):
        sample = self.refine_sample.value
        if not sample:
            self.status.object = warn("Pick a sample to refine.")
            return
        xr = self._compute_selected_xrange()
        if xr is None:
            self.status.object = warn("Draw a rectangle for the chosen sample.")
            return
        ok_one = self._auto_pick_for_one(sample, *xr)
        if not ok_one:
            self.status.object = warn(f"No points in range for {sample}.")
            return
        self._refresh_anchor_dots()
        self.done_anchor_btn.disabled = not self._all_current_valid()
        self.status.object = ok(f"Updated anchor for {sample}.")

    def _on_done_anchor(self, _=None):
        if not self._all_current_valid():
            self.status.object = warn("Some samples have no anchor in this step.")
            return
        nxt = self._anchor_idx + 1
        if nxt >= self._N:
            self.use_sel_btn.disabled = True
            self.done_anchor_btn.disabled = True
            self.finalize_btn.disabled = False
            self.info.object = "All anchors selected. Edit **Targets** if needed, then click **Align curves**."
            self._update_sel_box(None)
            return
        self._anchor_idx = nxt
        self.info.object = f"**Anchor {self._anchor_idx+1} / {self._N}** — Box-select a region, apply to all, refine as needed, then Next."
        self.done_anchor_btn.disabled = True
        self._update_sel_box(None)

    def _parse_targets(self, txt: str, N: int) -> Optional[List[float]]:
        try:
            vals = [float(s.strip()) for s in txt.split(",") if s.strip()!=""]
            if len(vals) != N: return None
            if not all(vals[i] < vals[i+1] for i in range(N-1)): return None
            return vals
        except Exception:
            return None

    def _on_finalize(self, _=None):
        self._run_alignment(force_all=False)

    def _run_alignment(self, force_all: bool = False):
        mode = self.align_mode.value
        try:
            import CEtools as cet
        except Exception as e:
            self.status.object = warn(f"Cannot import CEtools: {e}")
            return

        t = self._times
        if t is None or not self._samples:
            self.status.object = warn("No input data loaded for alignment.")
            return

        use_mob = bool(self.use_mobility_chk.value)
        use_jac = bool(self.jacobian_preserve_chk.value)
        self.distortion_md.object = ""

        is_cow_expl = (
            mode == "Auto Elastic (COW)"
            and not force_all
            and bool(self.cow_exploratory_chk.value)
            and len(self._samples) > 10
        )
        self._is_exploratory_preview = is_cow_expl

        active_samples = list(self._get_cow_exploratory_subset().keys()) if is_cow_expl else list(self._samples)
        active_dict = {s: self.input_by_sample[s] for s in active_samples}

        P = pd.DataFrame(index=self.input_by_sample[active_samples[0]].index)  # pseudotimes_df
        Y_cols = {}  # will become norm_df columns
        distortions = {}

        if mode == "Auto Elastic (COW)":
            ref_val = self.reference_sample.value
            ref_s = ref_val if (ref_val in active_dict) else None
            excl_min = float(self.exclude_early_min.value or 0.0)
            P_cow, distortions = cet.auto_cow_align(
                active_dict,
                ref_sample=ref_s,
                n_segments=int(self.cow_segments.value),
                max_slack=int(self.cow_slack.value),
                use_mobility=use_mob,
                exclude_early_min=excl_min,
            )
            P = P_cow.copy()
            for s in active_samples:
                y_clean = active_dict[s]["intensity"].to_numpy(dtype=float)
                if use_jac:
                    y_clean = cet.jacobian_area_preserve(t, y_clean, P[s].to_numpy(dtype=float), normalize_scale=True)
                Y_cols[s] = y_clean
        else:
            if self._N < 2:
                self.status.object = warn("Start and finish anchor selection first (or switch to Auto Elastic (COW)).")
                return

            excl_min = float(self.exclude_early_min.value or 0.0)
            t_floor = max(excl_min, 0.5) if np.max(t) > max(excl_min, 0.5) else max(float(np.min(t[t > 1e-6])), 0.1)

            if mode == "Manual Targets":
                targets = self._parse_targets(self.targets_input.value, self._N)
                if targets is None:
                    self.status.object = warn(f"Targets must be {self._N} comma-separated, strictly increasing values.")
                    return
            else:
                ref = self.reference_sample.value
                if not ref:
                    self.status.object = warn("Pick a reference sample.")
                    return
                raw_targets = np.array([xy[0] for xy in self._anchors_per_sample[ref]], dtype=float)
                if len(raw_targets) != self._N or not np.all(np.isfinite(raw_targets)):
                    self.status.object = warn(f"Reference sample '{ref}' is missing anchors.")
                    return
                if use_mob:
                    raw_coord = 1.0 / t_floor - 1.0 / np.clip(raw_targets, t_floor, None)
                else:
                    raw_coord = raw_targets
                c_min, c_max = raw_coord[0], raw_coord[-1]
                if c_max == c_min:
                    self.status.object = warn("Reference anchors have same coordinate value.")
                    return
                targets = ((raw_coord - c_min) / (c_max - c_min)).tolist()

            coord_axis = cet.time_to_mobility_axis(t, t_floor=t_floor) if use_mob else t
            t_max_g = float(np.max(t))
            P_cols = {}
            for s in active_samples:
                anchors = [xy[0] for xy in self._anchors_per_sample[s]]
                if len(anchors) != self._N or not np.all(np.isfinite(anchors)):
                    self.status.object = warn(f"Sample {s} is missing anchors for one or more steps.")
                    return
                if use_mob:
                    a_arr = np.asarray(anchors, dtype=float)
                    a_coord = (1.0 / t_floor - 1.0 / np.clip(a_arr, t_floor, None)) / max(1e-12, 1.0 / t_floor - 1.0 / t_max_g)
                else:
                    a_coord = anchors
                pseudo = cet.pseudotime_transform(coord_axis, a_coord, targets=targets, clamp=False)
                y_clean = self.input_by_sample[s]["intensity"].to_numpy(dtype=float)
                if use_jac:
                    y_clean = cet.jacobian_area_preserve(t, y_clean, pseudo, normalize_scale=True)
                P_cols[s] = pseudo
                Y_cols[s] = y_clean
                # Compute warp distortion score
                dtau = np.gradient(pseudo)
                med_dtau = float(np.nanmedian(np.abs(dtau))) + 1e-12
                distortions[s] = float(np.nanmean(np.abs(dtau / med_dtau - 1.0)))
            P = pd.DataFrame(P_cols, index=self.input_by_sample[active_samples[0]].index)

        self.pseudotimes_df = P.copy()
        self.aligned_Y_df = pd.DataFrame({s: Y_cols[s] for s in active_samples}, index=P.index)

        if distortions:
            med_d = float(np.median(list(distortions.values())))
            flagged = [f"`{k}` ({v:.2f})" for k, v in distortions.items() if v > max(0.25, 2.0 * med_d)]
            summary = f"**Warping Distortion QC** — median: `{med_d:.3f}`, max: `{max(distortions.values()):.3f}`."
            if flagged:
                summary += f" High-warp samples (inspect capillary/anchors): {', '.join(flagged[:8])}."
            self.distortion_md.object = summary

        if is_cow_expl:
            self.cow_apply_all_btn.disabled = False
            self.csv_download.disabled = True
            self._on_aligned_display_change()
            self.status.object = ok(
                f"Exploratory COW alignment complete on **{len(active_samples)} / {len(self._samples)}** random samples. "
                "Inspect the aligned preview & distortion QC, then click **Apply COW Parameters to ALL Samples**."
            )
            return

        # B) Build aligned dataset on a common pseudotime grid (for preview/export)
        Npts = len(t)
        grid = np.linspace(0.0, 1.0, Npts)
        aligned_by_sample = {}
        for s in active_samples:
            pseudo = P[s].to_numpy()
            y = Y_cols[s]

            order = np.argsort(pseudo)
            pseudo_sorted = pseudo[order]
            y_sorted      = y[order]

            uniq_x, uniq_idx = np.unique(pseudo_sorted, return_index=True)
            uniq_y = y_sorted[uniq_idx]

            y_grid = np.interp(grid, uniq_x, uniq_y)
            aligned_by_sample[s] = pd.DataFrame({"pseudotime": grid, "intensity": y_grid})

        self.aligned_by_sample = aligned_by_sample

        # C) Compose Y (norm_df) with same index/shape as P; columns are samples
        Y = self.aligned_Y_df.copy()

        # Notify legacy listeners (previews/exports)
        for fn in self._aligned_listeners:
            try:
                fn(self.aligned_by_sample)
            except Exception:
                pass

        # Notify app with strict contract for NMF
        if callable(self.on_aligned):
            try:
                self.on_aligned(self.pseudotimes_df.copy(), Y.copy(), rows_are_traces=False)
            except Exception:
                pass

        # Enable CSV export; do NOT auto-plot >10 samples (avoids Bokeh swap & heavy rendering; user can click Plot ALL)
        if len(active_samples) <= 10:
            self._on_aligned_display_change()
            self.all_aligned_section.visible = False
            self.plot_all_aligned_btn.disabled = True
        else:
            self.all_aligned_section.visible = True
            self.plot_all_aligned_btn.disabled = False
        self.cow_apply_all_btn.disabled = False
        self.csv_download.disabled = False
        self.export_status.object = ok("CSV export is ready.")
        if len(active_samples) > 10:
            self.status.object = ok(
                f"Alignment complete ({mode}, ALL {len(active_samples)} samples). "
                "Full-cohort plotting skipped for speed — click **Plot ALL Aligned Samples (Matplotlib)** below if you want to view all traces, or proceed directly to NMF / Diversity."
            )
        else:
            self.status.object = ok(f"Alignment complete ({mode}, ALL {len(active_samples)} samples). You can export pseudotimes or proceed.")

    def _on_plot_all_aligned(self, _=None):
        if self.pseudotimes_df is None:
            return
        off = self.aligned_offset.value
        ash = self.aligned_asinh.value
        samples_to_plot = [s for s in self._samples if s in self.pseudotimes_df.columns]
        aligned_dict = {}
        for s in samples_to_plot:
            pseudo = self.pseudotimes_df[s].to_numpy()
            if hasattr(self, "aligned_Y_df") and self.aligned_Y_df is not None and s in self.aligned_Y_df.columns:
                y = self.aligned_Y_df[s].to_numpy().copy()
            else:
                y = self.input_by_sample[s]["intensity"].to_numpy().copy()
            aligned_dict[s] = pd.DataFrame({"pseudotime": pseudo, "intensity": y})
        fig = common_plot.plot_multi_mpl(
            aligned_dict,
            title=f"All aligned chromatograms ({len(samples_to_plot)} samples)",
            xlab="pseudotime",
            ylab="fluorescence (asinh)" if ash else "fluorescence (raw)",
            offset=off,
            asinh=ash,
            line_width=1.3,
            x_range=(0.0, 1.0),
        )
        self.all_aligned_fig = fig
        self.all_aligned_pane.object = fig
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.all_aligned_pane, prefix)

    def _on_aligned_display_change(self):
        if self.pseudotimes_df is None:
            return

        # If full-cohort Matplotlib plot has already been rendered by user, keep it updated on offset/asinh change
        if self.all_aligned_fig is not None and self.all_aligned_section.visible:
            self._on_plot_all_aligned()

        off = self.aligned_offset.value
        ash = self.aligned_asinh.value

        # Only plot exploratory / <=10 samples in self.aligned_pane (never overwrite with >10 samples)
        samples_to_plot = [s for s in self._samples if s in self.pseudotimes_df.columns]
        if len(samples_to_plot) > 10:
            return
        n_plotted = len(samples_to_plot)
        expl_tag = f" (Exploratory: {n_plotted}/{len(self._samples)})" if self._is_exploratory_preview else ""
        title_str = f"Aligned chromatograms{expl_tag}"

        # Calculate height: 500px for the chart + 30px per legend row below
        ncols = 6
        legend_rows = int(np.ceil(n_plotted / ncols)) if n_plotted > 0 else 1
        plot_area_height = 500
        legend_height = legend_rows * 30
        total_height = plot_area_height + legend_height

        fig = bokeh.plotting.figure(
            height=total_height, sizing_mode="stretch_width", title=title_str,
            x_axis_label="pseudotime", 
            y_axis_label="fluorescence (asinh)" if ash else "fluorescence (raw)",
            x_range=(0.0, 1.0),
            tools="pan,box_zoom,reset,save,hover",
        )

        fig.hover.tooltips = [("sample", "@sample"), ("pt", "$x{0.000}"), ("y", "$y{0.000}")]

        for i, s in enumerate(samples_to_plot):
            pseudo = self.pseudotimes_df[s].to_numpy()
            if hasattr(self, "aligned_Y_df") and self.aligned_Y_df is not None and s in self.aligned_Y_df.columns:
                y = self.aligned_Y_df[s].to_numpy().copy()
            else:
                y = self.input_by_sample[s]["intensity"].to_numpy().copy()
            if ash: y = np.arcsinh(y)
            y = y - i * off
            color = self._colors[self._samples.index(s) % len(self._colors)]
            src = bokeh.models.ColumnDataSource(dict(x=pseudo, y=y, sample=[str(s)] * len(pseudo)))
            fig.line(x="x", y="y", source=src, color=color, line_width=2, alpha=0.9, legend_label=str(s)[:12])

        if fig.legend:
            leg = fig.legend[0]
            fig.add_layout(leg, "below")
            leg.orientation = "horizontal"
            leg.location = "top_left"
            leg.click_policy = "hide"
            leg.label_text_font_size = "9pt"
            leg.ncols = ncols

        self.aligned_fig = fig
        self.aligned_pane.object = fig
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.aligned_pane, prefix)

    # ---------- Public hooks ----------
    def add_aligned_listener(self, fn: Callable[[Dict[str, pd.DataFrame]], None]):
        """Register a callback that receives aligned_by_sample dict when Align finishes."""
        self._aligned_listeners.append(fn)

    # ---------- CSV export ----------
    def _csv_bytes(self):
        """
        Wide CSV: 'time', then for each sample two columns:
          '{sample}_pt' (pseudotime) and '{sample}' (intensity).
        """
        if self.pseudotimes_df is None:
            self.export_status.object = warn("No pseudotimes available. Align first.")
            return io.BytesIO(b"")

        samples = self._samples
        if not samples:
            return io.BytesIO(b"")

        base_time = self.input_by_sample[samples[0]]["time"].to_numpy()
        out_cols = {"time": base_time}
        for s in samples:
            if s not in self.pseudotimes_df.columns:
                continue
            out_cols[f"{s}_pt"] = self.pseudotimes_df[s].to_numpy()
            if hasattr(self, "aligned_Y_df") and self.aligned_Y_df is not None and s in self.aligned_Y_df.columns:
                out_cols[s] = self.aligned_Y_df[s].to_numpy()
            else:
                out_cols[s] = self.input_by_sample[s]["intensity"].to_numpy()
        out = pd.DataFrame(out_cols)

        bio = io.BytesIO()
        out.to_csv(bio, index=False)
        bio.seek(0)
        self.export_status.object = ok("Pseudotimes CSV prepared.")
        return bio

# Public factory
def build_alignment_section():
    ctrl = AlignmentController()
    return ctrl.section, ctrl


