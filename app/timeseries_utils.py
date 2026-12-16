import io
import itertools
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, kruskal
import panel as pn
from bokeh.plotting import figure
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper, ColorBar, Range1d, Span, SaveTool
from bokeh.palettes import Category10, Magma256

def fdr_bh(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0: return pvals
    sorted_idx = np.argsort(pvals)
    sorted_pvals = pvals[sorted_idx]
    qvals = np.zeros(n)
    qvals[-1] = sorted_pvals[-1]
    for i in range(n-2, -1, -1):
        qvals[i] = min(qvals[i+1], sorted_pvals[i] * n / (i + 1))
    orig_qvals = np.zeros(n)
    orig_qvals[sorted_idx] = qvals
    return orig_qvals

class TimeSeriesController:
    def __init__(self):
        self.master_df = None
        self.sliced_df = None
        self.rules = []
        
        # Uploads
        self.loadings_file = pn.widgets.FileInput(accept=".csv,.xlsx", name="Loadings")
        self.meta_file = pn.widgets.FileInput(accept=".csv,.xlsx", name="Metadata")
        self.div_file = pn.widgets.FileInput(accept=".csv,.xlsx", name="Diversity")
        
        self.merge_btn = pn.widgets.Button(name="Merge Uploaded Data", button_type="primary")
        self.merge_btn.on_click(self._on_merge)
        
        self.visualize_btn = pn.widgets.Button(name="Visualize", button_type="success")
        self.visualize_btn.on_click(self._on_visualize)
        
        self.svg_export = pn.widgets.Checkbox(name="SVG Export Mode (slower)", value=False)
        
        self.preview_pane = pn.pane.DataFrame(pd.DataFrame(), max_height=200, sizing_mode="stretch_width", visible=False)
        self.status = pn.pane.Markdown("")
        
        # Controls
        self.ts_x = pn.widgets.Select(name="Time Column (X-axis)", options=[], width=150)
        self.ts_x_type = pn.widgets.RadioButtonGroup(name="Time Type", options=["Continuous", "Categorical"], value="Continuous")
        self.ts_x_order = pn.widgets.TextInput(name="Categorical Order (comma separated)", placeholder="e.g. Day1, Day2, Day3", visible=False, width=300)
        
        self.ts_y = pn.widgets.Select(name="Y-axis", options=[], width=150)
        self.ts_y_mode = pn.widgets.Select(name="Y-axis Mode", options=["Actual Value", "Net Change from Initial", "Change from Previous"], width=200)
        self.ts_patient = pn.widgets.Select(name="Patient ID", options=[], width=150)
        self.ts_color = pn.widgets.Select(name="Color by (Categorical)", options=[], width=150)
        
        self.html_plots = []
        self.on_send_to_html = None

        self.plot_pane = pn.pane.Bokeh(sizing_mode="fixed", width=800, height=600)
        self.last_traj_fig = None
        self.ts_title = pn.widgets.TextInput(name="Plot Title", placeholder="Auto-detected title...", width=320)
        self.ts_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=250)
        self.ts_send_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", disabled=True, width=120)
        self.ts_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.ts_send_btn.on_click(self._on_send_ts_to_html)

        # Timepoint Change Sub-plot UI (Section 3)
        self.enable_change_plot = pn.widgets.Checkbox(name="Enable Timepoint Change Sub-Plot", value=False)
        self.change_t_a = pn.widgets.Select(name="Timepoint A (Baseline)", options=[], width=170)
        self.change_t_b = pn.widgets.Select(name="Timepoint B (Comparison)", options=[], width=170)
        self.change_cat_timing = pn.widgets.Select(name="Category X-axis Timing", options=["Timepoint B", "Timepoint A"], value="Timepoint B", width=170)
        self.change_color_timing = pn.widgets.Select(name="Point Color Timing", options=["Timepoint B", "Timepoint A"], value="Timepoint B", width=170)
        self.change_stat = pn.widgets.RadioButtonGroup(name="Stat Test", options=["Mann-Whitney", "Kruskal-Wallis"], value="Mann-Whitney")
        self.change_fdr = pn.widgets.Checkbox(name="FDR Correction (BH)", value=True)
        self.change_svg_export = pn.widgets.Checkbox(name="SVG Export Mode (slower)", value=False)
        self.change_plot_warning = pn.pane.Markdown("", visible=False)
        self.change_plot_status = pn.pane.Markdown("", visible=False)
        self.change_plot_pane = pn.pane.Bokeh(sizing_mode="fixed", width=800, height=480, visible=False)
        self.last_change_fig = None
        self.change_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=250)
        self.change_send_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", disabled=True, width=120)
        self.change_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.change_send_btn.on_click(self._on_send_change_to_html)

        self.change_plot_controls_row = pn.Row(
            self.change_t_a, self.change_t_b, self.change_cat_timing, self.change_color_timing, visible=False
        )
        self.change_plot_stat_row = pn.Row(
            pn.Column("Significance Test:", self.change_stat),
            pn.Column("Correction:", self.change_fdr),
            pn.Column("Export:", self.change_svg_export),
            visible=False
        )
        self.change_send_row = pn.Row(self.change_caption, self.change_send_btn, self.change_send_status, visible=False)
        self.change_plot_section = pn.Column(
            pn.layout.Divider(),
            pn.pane.Markdown("#### Timepoint Change Sub-Plot"),
            pn.Row(self.enable_change_plot),
            self.change_plot_warning,
            self.change_plot_controls_row,
            self.change_plot_stat_row,
            self.change_send_row,
            self.change_plot_pane,
            self.change_plot_status,
            sizing_mode="stretch_width"
        )
        
        # Markov UI
        self.markov_state = pn.widgets.Select(name="State Variable", options=[], width=150)
        self.markov_cov = pn.widgets.Select(name="Covariate to Test", options=[], width=150)
        self.markov_timing = pn.widgets.Select(name="Covariate Timing", options=["Time A (Baseline)", "Time B (Outcome)", "Change (B - A)"], width=150)
        self.markov_patient = pn.widgets.Select(name="Patient ID", options=[], width=150)
        self.markov_time = pn.widgets.Select(name="Time Variable", options=[], width=150)
        self.markov_time_type = pn.widgets.RadioButtonGroup(name="Time Type", options=["Continuous", "Categorical"], value="Continuous")
        self.markov_time_order = pn.widgets.TextInput(name="Categorical Order (comma separated)", placeholder="e.g. Day1, Day2, Day3", visible=False, width=200)
        
        self.markov_time_type.param.watch(self._toggle_markov_time_order, 'value')
        
        self.markov_svg_export = pn.widgets.Checkbox(name="SVG Export Mode (slower)", value=False)
        self.markov_show_text = pn.widgets.Checkbox(name="Show text on heatmaps", value=True)
        self.markov_btn = pn.widgets.Button(name="Run Markov Analysis", button_type="primary")
        self.markov_btn.on_click(self._on_markov_run)
        self.markov_caption = pn.widgets.TextInput(placeholder="General Markov caption...", value="", width=220)
        self.markov_send_all_btn = pn.widgets.Button(name="Send All to HTML", button_type="primary", disabled=True, width=140)
        self.markov_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.markov_send_btn = self.markov_send_all_btn
        self.markov_send_all_btn.on_click(self._on_send_markov_all_to_html)

        # Artifact storage & individual send controls
        self.last_markov_fig = None
        self.last_markov_prob_fig = None
        self.last_markov_net_fig = None
        self.last_markov_table_df = None
        self.last_markov_cov_fig = None
        self.last_markov_forest_fig = None
        self.last_markov_interpretation = ""

        self.markov_prob_caption = pn.widgets.TextInput(placeholder="Probabilities caption...", value="", width=240)
        self.markov_prob_send_btn = pn.widgets.Button(name="Send Probabilities to HTML", button_type="default", disabled=True, width=190)
        self.markov_prob_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.markov_prob_send_btn.on_click(self._on_send_markov_prob_to_html)

        self.markov_net_caption = pn.widgets.TextInput(placeholder="Network caption...", value="", width=240)
        self.markov_net_send_btn = pn.widgets.Button(name="Send Network to HTML", button_type="default", disabled=True, width=170)
        self.markov_net_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.markov_net_send_btn.on_click(self._on_send_markov_net_to_html)

        self.markov_table_caption = pn.widgets.TextInput(placeholder="Table caption...", value="", width=240)
        self.markov_table_send_btn = pn.widgets.Button(name="Send Table to HTML", button_type="default", disabled=True, width=160)
        self.markov_table_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.markov_table_send_btn.on_click(self._on_send_markov_table_to_html)

        self.markov_cov_caption = pn.widgets.TextInput(placeholder="Covariate heatmap caption...", value="", width=240)
        self.markov_cov_send_btn = pn.widgets.Button(name="Send Heatmap to HTML", button_type="default", disabled=True, width=170)
        self.markov_cov_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.markov_cov_send_btn.on_click(self._on_send_markov_cov_to_html)

        self.markov_forest_caption = pn.widgets.TextInput(placeholder="Forest plot caption...", value="", width=240)
        self.markov_forest_send_btn = pn.widgets.Button(name="Send Forest Plot to HTML", button_type="default", disabled=True, width=170)
        self.markov_forest_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.markov_forest_send_btn.on_click(self._on_send_markov_forest_to_html)

        self.markov_status = pn.pane.Markdown("")
        self.markov_results_container = pn.Column(sizing_mode="stretch_width")
        self.markov_preview = pn.pane.DataFrame(pd.DataFrame(), max_height=250, sizing_mode="stretch_width", visible=False)
        
        # Slicing UI
        self.slice_col = pn.widgets.Select(name="Variable to Slice By", options=[])
        self.slice_type = pn.widgets.RadioButtonGroup(name="Type", options=["Categorical", "Continuous"], value="Categorical")
        self.slice_val_cat = pn.widgets.MultiChoice(name="Categories to Include", options=[], visible=True)
        self.slice_val_cont_min = pn.widgets.FloatInput(name="Min Value", value=0.0, visible=False)
        self.slice_val_cont_max = pn.widgets.FloatInput(name="Max Value", value=100.0, visible=False)
        self.slice_add_btn = pn.widgets.Button(name="Add Rule", button_type="primary")
        self.slice_clear_btn = pn.widgets.Button(name="Clear Rules", button_type="danger")
        self.slice_apply_btn = pn.widgets.Button(name="Apply Filters", button_type="success")
        self.slice_rules_md = pn.pane.Markdown("**Active Rules:** None", sizing_mode="stretch_width")
        
        self.slice_download = pn.widgets.FileDownload(
            filename="sliced_timeseries_data.csv",
            callback=self._get_sliced_csv,
            button_type="success",
            visible=False
        )
        
        # Watchers
        self.ts_x_type.param.watch(self._toggle_x_order, 'value')
        self.slice_col.param.watch(self._update_slicing_ui, 'value')
        self.slice_type.param.watch(self._update_slicing_ui, 'value')
        self.slice_add_btn.on_click(self._add_rule)
        self.slice_clear_btn.on_click(self._clear_rules)
        self.slice_apply_btn.on_click(self._apply_slicing)

        # Timepoint change sub-plot watchers
        self.enable_change_plot.param.watch(self._update_change_ui_visibility, 'value')
        self.ts_x.param.watch(lambda *_: self._on_ts_x_change(), 'value')
        self.ts_x_order.param.watch(lambda *_: self._update_change_timepoint_options(), 'value')
        self.ts_color.param.watch(lambda *_: self._on_color_change(), 'value')
        self.change_t_a.param.watch(lambda *_: self._render_change_plot(), 'value')
        self.change_t_b.param.watch(lambda *_: self._render_change_plot(), 'value')
        self.change_cat_timing.param.watch(lambda *_: self._render_change_plot(), 'value')
        self.change_color_timing.param.watch(lambda *_: self._render_change_plot(), 'value')
        self.change_stat.param.watch(lambda *_: self._render_change_plot(), 'value')
        self.change_fdr.param.watch(lambda *_: self._render_change_plot(), 'value')
        self.change_svg_export.param.watch(lambda *_: self._render_change_plot(), 'value')
        
        self.ts_y.param.watch(lambda *_: self._auto_update_ts_title(), 'value')
        self.ts_y_mode.param.watch(lambda *_: self._auto_update_ts_title(), 'value')
        self.ts_color.param.watch(lambda *_: self._auto_update_ts_title(), 'value')
        self.ts_title.param.watch(self._on_ts_title_change, 'value')

        self.section = pn.Column(
            pn.pane.Markdown("## Time Series Plot\nUpload standalone files, or let the session automatically bridge generated data here."),
            pn.pane.Markdown("### 1. Manual Data Upload"),
            pn.Row(
                pn.Column("Loadings (CSV/Excel)", self.loadings_file),
                pn.Column("Metadata (CSV/Excel)", self.meta_file),
                pn.Column("Diversity (CSV/Excel)", self.div_file)
            ),
            pn.Row(self.merge_btn, self.status),
            self.preview_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### 2. Subset Data (Optional)"),
            pn.Row(self.slice_col, pn.Column("Type:", self.slice_type)),
            pn.Row(self.slice_val_cat, self.slice_val_cont_min, self.slice_val_cont_max),
            pn.Row(self.slice_add_btn, self.slice_clear_btn, self.slice_apply_btn, self.slice_download),
            self.slice_rules_md,
            pn.layout.Divider(),
            pn.pane.Markdown("### 3. Time Series Configuration"),
            pn.Row(self.ts_x, pn.Column("Time variable type:", self.ts_x_type), self.ts_x_order),
            pn.Row(self.ts_y, self.ts_y_mode, self.ts_patient, self.ts_color),
            pn.Row(self.ts_title, self.svg_export, pn.Spacer(width=12), self.visualize_btn, self.ts_caption, self.ts_send_btn, self.ts_send_status),
            self.plot_pane,
            self.change_plot_section,
            pn.layout.Divider(),
            pn.pane.Markdown("### 4. Markov State Transitions"),
            pn.Row(self.markov_patient, self.markov_time, pn.Column("Time variable type:", self.markov_time_type), self.markov_time_order),
            pn.Row(self.markov_state, self.markov_cov, self.markov_timing),
            pn.Row(self.markov_svg_export, self.markov_show_text, pn.Spacer(width=12), self.markov_btn, self.markov_caption, self.markov_send_btn, self.markov_status, self.markov_send_status),
            self.markov_results_container,
            sizing_mode="stretch_width"
        )

    def _toggle_x_order(self, event):
        self.ts_x_order.visible = (self.ts_x_type.value == "Categorical")
        self._update_change_ui_visibility()
        
    def _toggle_markov_time_order(self, event):
        self.markov_time_order.visible = (self.markov_time_type.value == "Categorical")

    def _get_sliced_csv(self):
        if self.sliced_df is not None:
            sio = io.BytesIO()
            self.sliced_df.to_csv(sio)
            sio.seek(0)
            return sio
        return None

    def _update_slicing_ui(self, event=None):
        if self.master_df is None or not self.slice_col.value: return
        is_cat = (self.slice_type.value == "Categorical")
        self.slice_val_cat.visible = is_cat
        self.slice_val_cont_min.visible = not is_cat
        self.slice_val_cont_max.visible = not is_cat
        
        col = self.slice_col.value
        if is_cat:
            cats = [str(x) for x in self.master_df[col].dropna().unique()]
            self.slice_val_cat.options = cats
            self.slice_val_cat.value = []
        else:
            try:
                numeric_series = pd.to_numeric(self.master_df[col], errors='coerce').dropna()
                self.slice_val_cont_min.value = float(numeric_series.min()) if not numeric_series.empty else 0.0
                self.slice_val_cont_max.value = float(numeric_series.max()) if not numeric_series.empty else 100.0
            except:
                pass

    def _add_rule(self, event):
        if not self.slice_col.value: return
        
        is_cat = (self.slice_type.value == "Categorical")
        if is_cat:
            if not self.slice_val_cat.value: return
            self.rules.append({
                "col": self.slice_col.value,
                "type": "categorical",
                "categories": list(self.slice_val_cat.value)
            })
        else:
            self.rules.append({
                "col": self.slice_col.value,
                "type": "continuous",
                "min": self.slice_val_cont_min.value,
                "max": self.slice_val_cont_max.value
            })
        self._update_rules_display()

    def _clear_rules(self, event):
        self.rules = []
        self._update_rules_display()
        
    def _update_rules_display(self):
        if not self.rules:
            self.slice_rules_md.object = "**Active Rules:** None"
            return
            
        md = "**Active Rules (AND Logic):**\n"
        for i, r in enumerate(self.rules):
            if r["type"] == "categorical":
                md += f"- **{r['col']}** is in `{r['categories']}`\n"
            else:
                md += f"- **{r['col']}** between `{r['min']}` and `{r['max']}`\n"
        self.slice_rules_md.object = md

    def _apply_slicing(self, event):
        if self.master_df is None: return
        df = self.master_df.copy()
        
        for r in self.rules:
            if r["type"] == "categorical":
                df = df[df[r["col"]].astype(str).isin(r["categories"])]
            else:
                df[r["col"]] = pd.to_numeric(df[r["col"]], errors='coerce')
                df = df[(df[r["col"]] >= r["min"]) & (df[r["col"]] <= r["max"])]
                
        self.sliced_df = df.copy()
        self.slice_download.visible = True
        self.status.object = f"**Data Sliced:** {len(self.sliced_df)} samples remain."
        self._on_visualize(None)

    def _get_df(self) -> pd.DataFrame:
        if self.sliced_df is not None:
            return self.sliced_df
        return self.master_df

    def _read_file(self, file_input):
        if not file_input.value: return None
        if file_input.filename.endswith(".csv"):
            return pd.read_csv(io.BytesIO(file_input.value), index_col=0)
        else:
            return pd.read_excel(io.BytesIO(file_input.value), index_col=0)

    def _on_merge(self, event):
        dfs = []
        l = self._read_file(self.loadings_file)
        m = self._read_file(self.meta_file)
        d = self._read_file(self.div_file)
        if m is not None: dfs.append(m)
        if d is not None: dfs.append(d)
        if l is not None: dfs.append(l)
        
        if not dfs:
            self.status.object = "**No files uploaded to merge.**"
            return
            
        master = dfs[0]
        for df in dfs[1:]:
            master = master.merge(df, left_index=True, right_index=True, how="outer", suffixes=("", "_dup"))
        master = master.loc[:, ~master.columns.duplicated()].copy()
            
        self.bridge_data(master_df=master)
        self.status.object = f"**Successfully merged {len(dfs)} uploaded files.**"

    def bridge_data(self, loadings_df=None, meta_df=None, div_df=None, master_df=None, aligned_P=None, aligned_Y=None, rows_are_traces=False):
        if master_df is not None:
            self.master_df = master_df.loc[:, ~master_df.columns.duplicated()].copy()
        else:
            dfs = []
            if meta_df is not None and not meta_df.empty: dfs.append(meta_df.copy())
            if div_df is not None and not div_df.empty: dfs.append(div_df.copy())
            if loadings_df is not None and not loadings_df.empty: dfs.append(loadings_df.copy())
            if not dfs: return
            
            master = dfs[0]
            for d in dfs[1:]:
                master = master.merge(d, left_index=True, right_index=True, how='outer', suffixes=("", "_dup"))
            self.master_df = master.loc[:, ~master.columns.duplicated()].copy()

        # V3: If aligned traces are available, attach 1D Wasserstein distance to cohort barycenter
        if aligned_P is not None and aligned_Y is not None and self.master_df is not None:
            try:
                import CEtools as cet
                grid, X, names = cet.traces_to_common_grid(aligned_P, aligned_Y, rows_are_traces=rows_are_traces)
                bary = cet.wasserstein_barycenter_1d(grid, X)
                X_plus = np.vstack([bary[None, :], X])
                D_all = cet.pairwise_wasserstein_1d(grid, X_plus, p=1)
                w1_bary = pd.Series(D_all[0, 1:], index=names, name="W1_to_barycenter")
                self.master_df["W1_to_barycenter"] = self.master_df.index.astype(str).map(w1_bary)
            except Exception:
                pass
            
        self._populate_dropdowns()

    def _populate_dropdowns(self):
        if self.master_df is None: return
        self.preview_pane.object = self.master_df.head(10)
        self.preview_pane.visible = True
        
        cols = list(self.master_df.columns)
        self.slice_col.options = cols
        
        self.ts_x.options = cols
        self.ts_y.options = cols
        self.ts_patient.options = cols
        self.ts_color.options = ["None"] + cols
        self.markov_state.options = cols
        self.markov_cov.options = ["None"] + cols
        self.markov_time.options = cols
        self.markov_patient.options = cols
        if cols:
            self.markov_time.value = cols[0]
            self.markov_patient.value = cols[0]
        
        if cols:
            self.slice_col.value = cols[0]
            self.ts_x.value = cols[0]
            self.ts_y.value = cols[0]
            self.ts_patient.value = cols[0]
        self._auto_update_ts_title()
        self._update_slicing_ui()
        self._update_change_timepoint_options()

    def _get_default_ts_title(self) -> str:
        y_col = str(self.ts_y.value or "Value")
        mode_val = str(self.ts_y_mode.value or "Actual Value")
        if "Net Change" in mode_val or "Initial" in mode_val:
            mode_str = "Change from Initial"
        elif "Previous" in mode_val:
            mode_str = "Change from Previous"
        else:
            mode_str = "Actual Value"

        color_col = str(self.ts_color.value or "None")
        if color_col and color_col != "None":
            color_str = f", colored by {color_col}"
        else:
            color_str = ""

        return f"{y_col} ({mode_str}){color_str}"

    def _auto_update_ts_title(self, *_):
        if hasattr(self, "ts_title"):
            self.ts_title.value = self._get_default_ts_title()

    def _on_ts_title_change(self, event):
        if self.last_traj_fig is not None and event.new:
            self.last_traj_fig.title.text = event.new
            if getattr(self.last_traj_fig, "_cetools_sent", False):
                import uuid
                self.last_traj_fig._cetools_uid = uuid.uuid4().hex[:8]
                self.last_traj_fig._cetools_sent = False

    def _on_visualize(self, event):
        self.plot_pane.object = None
        current_df = self._get_df()
        
        if current_df is None or not self.ts_x.value or not self.ts_y.value or not self.ts_patient.value:
            return
            
        x_col = self.ts_x.value
        y_col = self.ts_y.value
        y_mode = self.ts_y_mode.value
        p_col = self.ts_patient.value
        color_col = str(self.ts_color.value or "None")
        
        df = current_df[[x_col, y_col, p_col]].copy()
        if color_col != "None" and color_col in current_df.columns:
            # Treat color variable as categorical by casting to string
            df[color_col] = current_df[color_col].astype(str)
        df = df.dropna()
        if df.empty:
            self.status.object = "**Warning:** Plotting data is empty after removing NaNs."
            return

        # Handle Y-axis
        # Try to convert to numeric, if fails, treat as categorical
        y_is_cat = False
        try:
            df[y_col] = pd.to_numeric(df[y_col])
            y_range = None
        except ValueError:
            y_is_cat = True
            y_cats = list(df[y_col].astype(str).unique())
            y_range = y_cats

        # Handle X-axis
        x_is_cat = (self.ts_x_type.value == "Categorical")
        x_order = []
        if x_is_cat:
            user_order = [s.strip() for s in self.ts_x_order.value.split(",") if s.strip()]
            df[x_col] = df[x_col].astype(str)
            if user_order:
                # Filter to only ordered
                df = df[df[x_col].isin(user_order)]
                x_order = [s for s in user_order if s in df[x_col].unique()]
                # Map to numeric values internally so we can draw lines across categories easily in Bokeh
                # Bokeh can draw lines over categorical axes natively too.
            else:
                x_order = list(df[x_col].unique())
            x_range = x_order
        else:
            df[x_col] = pd.to_numeric(df[x_col], errors='coerce')
            df = df.dropna(subset=[x_col])
            x_range = None
            
        if df.empty:
            self.status.object = "**Warning:** Plotting data is empty."
            return

        # Sort data for connecting lines
        if x_is_cat:
            order_map = {val: i for i, val in enumerate(x_order)}
            df["_x_sort"] = df[x_col].map(order_map)
            df = df.sort_values(by=[p_col, "_x_sort"])
            
            # Apply Jitter evenly to categories
            df["_jitter"] = 0.0
            for cat in x_order:
                mask = df[x_col] == cat
                n = mask.sum()
                if n > 0:
                    if n == 1:
                        df.loc[mask, "_jitter"] = 0.0
                    else:
                        df.loc[mask, "_jitter"] = np.linspace(-0.25, 0.25, n)
            
            df["x_plot"] = list(zip(df[x_col], df["_jitter"]))
        else:
            df = df.sort_values(by=[p_col, x_col])
            df["x_plot"] = df[x_col]

        if not y_is_cat and y_mode != "Actual Value":
            new_dfs = []
            for p in df[p_col].unique():
                pdf = df[df[p_col] == p].copy()
                if len(pdf) < 2: 
                    if y_mode == "Net Change from Initial":
                        pdf[y_col] = 0.0
                        new_dfs.append(pdf)
                    continue
                
                if y_mode == "Net Change from Initial":
                    base_val = pdf.iloc[0][y_col]
                    pdf[y_col] = pdf[y_col] - base_val
                    new_dfs.append(pdf)
                elif y_mode == "Change from Previous":
                    pdf[y_col] = pdf[y_col].diff()
                    pdf = pdf.dropna(subset=[y_col])
                    new_dfs.append(pdf)
                    
            if new_dfs:
                df = pd.concat(new_dfs, ignore_index=True)
            else:
                df = pd.DataFrame(columns=df.columns)
            y_range = None

        # Prepare Bokeh Plot
        plot_title = self.ts_title.value.strip() if (hasattr(self, "ts_title") and self.ts_title.value) else self._get_default_ts_title()
        kwargs = {
            "width": 800, "height": 600, "title": plot_title,
            "x_axis_label": x_col, "y_axis_label": f"{y_col} ({y_mode})",
            "tools": "pan,wheel_zoom,box_zoom,reset,save",
            "output_backend": "svg" if self.svg_export.value else "canvas"
        }
        if x_range is not None:
            kwargs["x_range"] = x_range
        if y_range is not None:
            kwargs["y_range"] = y_range

        p_fig = figure(**kwargs)

        from bokeh.models import CustomJS
        patients = df[p_col].unique()
        line_palette = list(Category10[10])

        # MultiLine for connecting dots (drawn first)
        xs = []
        ys = []
        pats = []
        colors = []
        for i, p in enumerate(patients):
            pdf = df[df[p_col] == p]
            if len(pdf) > 1:
                xs.append(pdf["x_plot"].values)
                ys.append(pdf[y_col].values)
                pats.append(p)
                colors.append(line_palette[i % 10])

        lines_src = None
        if xs:
            lines_src = ColumnDataSource({'xs': xs, 'ys': ys, 'patient': pats, 'color': colors})
            lines_renderer = p_fig.multi_line(xs='xs', ys='ys', color='color', line_width=1.5, alpha=0.6, 
                                              hover_line_width=3, hover_line_alpha=1.0, hover_line_color='color', source=lines_src)

        # Draw dots colored by variable
        circle_srcs = []
        circles = []
        if color_col == "None":
            src = ColumnDataSource(df)
            circle_srcs.append(src)
            r = p_fig.circle("x_plot", y_col, size=8, alpha=0.8, fill_color=line_palette[0], line_color="black", 
                             source=src, legend_label="Data",
                             selection_line_color="black", selection_line_width=3, selection_fill_alpha=1.0,
                             nonselection_alpha=0.8, nonselection_line_color="black")
            circles.append(r)
        else:
            c_vals = df[color_col].astype(str)
            unique = sorted(c_vals.unique())
            palette = list(Category10[10]) if len(unique) <= 10 else [Magma256[i] for i in np.linspace(0, 255, len(unique), dtype=int)]
            cmap = {c: palette[i % len(palette)] for i, c in enumerate(unique)}
            
            for c in unique:
                mask = (df[color_col] == c)
                src = ColumnDataSource(df[mask])
                circle_srcs.append(src)
                r = p_fig.circle("x_plot", y_col, size=8, alpha=0.8, fill_color=cmap[c], line_color="black", 
                                 source=src, legend_label=str(c)[:12],
                                 selection_line_color="black", selection_line_width=3, selection_fill_alpha=1.0,
                                 nonselection_alpha=0.8, nonselection_line_color="black")
                circles.append(r)

        if p_fig.legend:
            p_fig.legend.click_policy = "hide"
            p_fig.add_layout(p_fig.legend[0], "right")

        # Standard hover tool for individual points
        p_fig.add_tools(HoverTool(renderers=circles, tooltips=[
            ("Patient", f"@{p_col}"),
            ("Time", f"@{x_col}"),
            ("Value", f"@{y_col}")
        ]))

        if lines_src:
            callback = CustomJS(args=dict(circle_srcs=circle_srcs, lines_src=lines_src, p_col=p_col), code="""
                var line_indices = cb_data.index.line_indices;
                if (!line_indices && cb_data.index.1d) line_indices = cb_data.index.1d.indices;
                if (line_indices && line_indices.length > 0) {
                    var line_idx = line_indices[0];
                    var hovered_patient = lines_src.data['patient'][line_idx];
                    
                    for (var j = 0; j < circle_srcs.length; j++) {
                        var src = circle_srcs[j];
                        var circle_indices = [];
                        var all_patients = src.data[p_col];
                        if (all_patients) {
                            for (var i = 0; i < all_patients.length; i++) {
                                if (all_patients[i] == hovered_patient) {
                                    circle_indices.push(i);
                                }
                            }
                        }
                        src.selected.indices = circle_indices;
                        src.change.emit();
                    }
                } else {
                    for (var j = 0; j < circle_srcs.length; j++) {
                        circle_srcs[j].selected.indices = [];
                        circle_srcs[j].change.emit();
                    }
                }
            """)
            
            line_hover = HoverTool(renderers=[lines_renderer], tooltips=[("Patient", "@patient")], callback=callback, mode='mouse')
            p_fig.add_tools(line_hover)

        import uuid
        p_fig._cetools_uid = uuid.uuid4().hex[:8]
        p_fig._cetools_sent = False
        self.last_traj_fig = p_fig
        self.ts_send_btn.disabled = False
        self.plot_pane.object = p_fig
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.plot_pane, prefix)
        self.status.object = "Plot updated."
        if self.enable_change_plot.value:
            self._render_change_plot()

    def _on_ts_x_change(self):
        self._update_change_timepoint_options()
        if self.enable_change_plot.value:
            self._render_change_plot()

    def _on_color_change(self):
        self._update_change_ui_visibility()
        if self.enable_change_plot.value:
            self._render_change_plot()

    def _on_enable_change_plot_change(self, event):
        self._update_change_ui_visibility()
        if event.new:
            self._update_change_timepoint_options()
            self._render_change_plot()

    def _update_change_ui_visibility(self, event=None):
        enabled = self.enable_change_plot.value
        is_cat = (self.ts_x_type.value == "Categorical")
        
        self.change_plot_controls_row.visible = (enabled and is_cat)
        self.change_plot_stat_row.visible = (enabled and is_cat)
        self.change_send_row.visible = (enabled and is_cat)
        self.change_plot_pane.visible = (enabled and is_cat)
        self.change_plot_status.visible = (enabled and is_cat)
        
        if enabled and not is_cat:
            self.change_plot_warning.object = "*Note: Timepoint change sub-plot requires a Categorical time variable. Please set 'Time variable type' to 'Categorical' above.*"
            self.change_plot_warning.visible = True
        elif enabled and self.ts_color.value == "None":
            self.change_plot_warning.object = "*Note: Please select a 'Color by (Categorical)' variable above to use on the X-axis.*"
            self.change_plot_warning.visible = True
        else:
            self.change_plot_warning.object = ""
            self.change_plot_warning.visible = False

    def _update_change_timepoint_options(self):
        current_df = self._get_df()
        if current_df is None or not self.ts_x.value or self.ts_x.value not in current_df.columns:
            self.change_t_a.options = []
            self.change_t_b.options = []
            return

        x_col = self.ts_x.value
        user_order = [s.strip() for s in self.ts_x_order.value.split(",") if s.strip()]
        unique_vals = list(current_df[x_col].dropna().astype(str).unique())

        if user_order:
            ordered_vals = [s for s in user_order if s in unique_vals]
            for v in unique_vals:
                if v not in ordered_vals:
                    ordered_vals.append(v)
            timepoints = ordered_vals
        else:
            timepoints = sorted(unique_vals)

        self.change_t_a.options = timepoints
        self.change_t_b.options = timepoints

        if len(timepoints) >= 2:
            if not self.change_t_a.value or self.change_t_a.value not in timepoints:
                self.change_t_a.value = timepoints[0]
            if not self.change_t_b.value or self.change_t_b.value not in timepoints:
                self.change_t_b.value = timepoints[1]
        elif len(timepoints) == 1:
            self.change_t_a.value = timepoints[0]
            self.change_t_b.value = timepoints[0]

        timing_opts = ["Timepoint B", "Timepoint A"]
        for tp in timepoints:
            if tp not in timing_opts:
                timing_opts.append(tp)

        self.change_cat_timing.options = timing_opts
        if not self.change_cat_timing.value or self.change_cat_timing.value not in timing_opts:
            self.change_cat_timing.value = "Timepoint B"

        self.change_color_timing.options = timing_opts
        if not self.change_color_timing.value or self.change_color_timing.value not in timing_opts:
            self.change_color_timing.value = "Timepoint B"

    def _render_change_plot(self):
        self.change_plot_pane.object = None
        self.last_change_fig = None
        
        if not self.enable_change_plot.value:
            return
            
        if self.ts_x_type.value != "Categorical":
            self.change_plot_status.object = "*Timepoint change sub-plot requires a Categorical time variable.*"
            return
            
        current_df = self._get_df()
        if current_df is None or current_df.empty:
            return
            
        x_col = self.ts_x.value
        y_col = self.ts_y.value
        p_col = self.ts_patient.value
        color_col = str(self.ts_color.value or "None")
        
        if not x_col or not y_col or not p_col:
            return
            
        if color_col == "None":
            self.change_plot_status.object = "*Please select a 'Color by (Categorical)' variable to use on the X-axis.*"
            return
            
        t_a = str(self.change_t_a.value) if self.change_t_a.value else None
        t_b = str(self.change_t_b.value) if self.change_t_b.value else None
        
        if not t_a or not t_b:
            self.change_plot_status.object = "*Please select both Timepoint A and Timepoint B.*"
            return
            
        if t_a == t_b:
            self.change_plot_status.object = "*Timepoint A and Timepoint B must be different.*"
            return

        cat_timing = str(self.change_cat_timing.value or "Timepoint B")
        color_timing = str(self.change_color_timing.value or "Timepoint B")

        def _resolve_timing(val):
            if val == "Timepoint B":
                return t_b
            elif val == "Timepoint A":
                return t_a
            return val

        x_t = _resolve_timing(cat_timing)
        color_t = _resolve_timing(color_timing)

        needed_cols = [x_col, y_col, p_col, color_col]
        for c in needed_cols:
            if c not in current_df.columns:
                self.change_plot_status.object = f"*Column '{c}' not found in dataset.*"
                return

        sub_df = current_df[needed_cols].copy()
        sub_df[x_col] = sub_df[x_col].astype(str)
        sub_df[p_col] = sub_df[p_col].astype(str)
        sub_df[color_col] = sub_df[color_col].astype(str)
        sub_df[y_col] = pd.to_numeric(sub_df[y_col], errors='coerce')
        sub_df = sub_df.dropna(subset=[y_col, p_col, x_col])

        df_a = sub_df[sub_df[x_col] == t_a]
        df_b = sub_df[sub_df[x_col] == t_b]

        if df_a.empty or df_b.empty:
            self.change_plot_status.object = f"*No valid samples found at timepoint '{t_a}' or '{t_b}'.*"
            return

        val_a = df_a.groupby(p_col)[y_col].mean()
        val_b = df_b.groupby(p_col)[y_col].mean()

        df_x_cat = sub_df[sub_df[x_col] == x_t]
        if df_x_cat.empty:
            self.change_plot_status.object = f"*No valid samples found for X-axis categories at timepoint '{x_t}'.*"
            return

        df_color = sub_df[sub_df[x_col] == color_t]
        if df_color.empty:
            self.change_plot_status.object = f"*No valid samples found for point colors at timepoint '{color_t}'.*"
            return

        x_cat_map = df_x_cat.groupby(p_col)[color_col].first()
        color_map = df_color.groupby(p_col)[color_col].first()

        common_patients = val_a.index.intersection(val_b.index).intersection(x_cat_map.dropna().index).intersection(color_map.dropna().index)
        if len(common_patients) == 0:
            self.change_plot_status.object = f"*No overlapping patients found between '{t_a}' and '{t_b}' with valid '{color_col}'.*"
            return

        records = []
        for p in common_patients:
            ya = float(val_a.loc[p])
            yb = float(val_b.loc[p])
            dy = yb - ya
            x_cat_val = str(x_cat_map.loc[p])
            col_cat_val = str(color_map.loc[p])
            records.append({
                "patient": p,
                "x_category": x_cat_val,
                "color_category": col_cat_val,
                "category": x_cat_val,
                "y_a": ya,
                "y_b": yb,
                "delta_y": dy
            })

        delta_df = pd.DataFrame(records)
        x_groups = sorted(delta_df["x_category"].dropna().unique().tolist())
        color_groups = sorted(delta_df["color_category"].dropna().unique().tolist())
        groups = x_groups
        if len(x_groups) < 1:
            self.change_plot_status.object = "*No valid categories found.*"
            return

        # Significance testing between categories
        pairs = list(itertools.combinations(x_groups, 2)) if len(x_groups) >= 2 else []
        pvals = []
        for g1, g2 in pairs:
            v1 = delta_df[delta_df["x_category"] == g1]["delta_y"].dropna().values
            v2 = delta_df[delta_df["x_category"] == g2]["delta_y"].dropna().values
            if len(v1) == 0 or len(v2) == 0:
                pvals.append(1.0)
                continue
            if self.change_stat.value == "Mann-Whitney":
                try:
                    _, p = mannwhitneyu(v1, v2, alternative='two-sided')
                except Exception:
                    p = 1.0
            else:
                try:
                    _, p = kruskal(v1, v2)
                except Exception:
                    p = 1.0
            pvals.append(p)

        if self.change_fdr.value and len(pvals) > 0:
            pvals = fdr_bh(pvals)

        def get_asterisks(p):
            if p < 0.001: return "***"
            if p < 0.01: return "**"
            if p < 0.05: return "*"
            return "n.s."

        import math
        import common_plot

        is_svg = bool(self.change_svg_export.value or self.svg_export.value)
        if x_t == color_t:
            title_str = f"Change in {y_col} ({t_b} - {t_a}) by {color_col} (at {x_t})"
        else:
            title_str = f"Change in {y_col} ({t_b} - {t_a}) by {color_col} (X: {x_t}, Color: {color_t})"

        p_fig = figure(
            width=800, height=480,
            title=title_str,
            x_axis_label=f"{color_col} (at {x_t})",
            y_axis_label=f"Change in {y_col} ({t_b} - {t_a})",
            tools="pan,wheel_zoom,box_zoom,reset,save",
            output_backend="svg" if is_svg else "canvas"
        )

        p_fig.xaxis.ticker = list(range(len(x_groups)))
        p_fig.xaxis.major_label_overrides = {i: g for i, g in enumerate(x_groups)}
        if any(len(str(g)) > 6 for g in x_groups):
            p_fig.xaxis.major_label_orientation = math.pi / 4

        zero_line = Span(location=0, dimension='width', line_dash='dashed', line_color='#94a3b8', line_width=1.5)
        p_fig.add_layout(zero_line)

        palette = common_plot._palette(len(color_groups)) if len(color_groups) > 1 else ["#2563eb"]
        color_map_dict = {cg: palette[idx % len(palette)] for idx, cg in enumerate(color_groups)}

        rng = np.random.default_rng(42)

        x_group_indices = {g: i for i, g in enumerate(x_groups)}
        delta_df["x_base"] = delta_df["x_category"].map(x_group_indices)
        delta_df["x_jitter"] = delta_df["x_base"] + rng.uniform(-0.15, 0.15, size=len(delta_df))

        circle_renderers = []
        for cg in color_groups:
            gdf = delta_df[delta_df["color_category"] == cg].copy()
            if gdf.empty:
                continue
            src = ColumnDataSource(gdf)
            col_color = color_map_dict[cg]
            r = p_fig.circle(
                "x_jitter", "delta_y", size=8, alpha=0.8,
                fill_color=col_color, line_color="#1e293b", line_width=1,
                source=src, legend_label=str(cg)[:15]
            )
            circle_renderers.append(r)

        # Median bar per X-axis category
        for i, xg in enumerate(x_groups):
            vals = delta_df[delta_df["x_category"] == xg]["delta_y"].values
            if len(vals) > 0:
                med = float(np.median(vals))
                p_fig.line([i - 0.22, i + 0.22], [med, med], color='black', line_width=2.5)

        if x_t == color_t:
            hover_tooltips = [
                ("Patient", "@patient"),
                ("Category", "@x_category"),
                (f"Change ({t_b} - {t_a})", "@delta_y{0.000}"),
                (f"Value at {t_a}", "@y_a{0.000}"),
                (f"Value at {t_b}", "@y_b{0.000}")
            ]
        else:
            hover_tooltips = [
                ("Patient", "@patient"),
                (f"X Category ({x_t})", "@x_category"),
                (f"Color Category ({color_t})", "@color_category"),
                (f"Change ({t_b} - {t_a})", "@delta_y{0.000}"),
                (f"Value at {t_a}", "@y_a{0.000}"),
                (f"Value at {t_b}", "@y_b{0.000}")
            ]

        hover = HoverTool(
            renderers=circle_renderers,
            tooltips=hover_tooltips
        )
        p_fig.add_tools(hover)

        if p_fig.legend:
            p_fig.legend.click_policy = "hide"
            p_fig.legend.location = "top_left"
            p_fig.legend.orientation = "horizontal"
            if x_t != color_t:
                p_fig.legend.title = f"{color_col} ({color_t})"
            p_fig.add_layout(p_fig.legend[0], "above")

        min_y = float(delta_df["delta_y"].min())
        max_y = float(delta_df["delta_y"].max())
        y_span = max_y - min_y
        if y_span == 0: y_span = 1.0
        step = y_span * 0.12
        current_y = max_y + step * 0.6

        bracket_count = 0
        for (g1, g2), p in zip(pairs, pvals):
            ast = get_asterisks(p)
            if ast == "n.s.":
                continue
            bracket_count += 1
            i1 = x_groups.index(g1)
            i2 = x_groups.index(g2)
            p_fig.line(
                [i1, i1, i2, i2],
                [current_y - step * 0.25, current_y, current_y, current_y - step * 0.25],
                color='black', line_width=1.5
            )
            p_fig.text(
                x=[(i1 + i2) / 2], y=[current_y], text=[ast],
                text_align="center", text_baseline="bottom"
            )
            current_y += step

        y_bot = min(min_y - step * 0.5, -step * 0.2)
        y_top = current_y + step * 0.4 if bracket_count > 0 else max_y + step * 0.6
        p_fig.y_range = Range1d(start=y_bot, end=y_top)

        import uuid
        p_fig._cetools_uid = uuid.uuid4().hex[:8]
        p_fig._cetools_sent = False
        self.last_change_fig = p_fig
        self.change_send_btn.disabled = False
        self.change_plot_pane.object = p_fig
        save_tool = p_fig.select_one(SaveTool)
        if save_tool:
            prefix = getattr(self, "export_prefix", "CE_analysis")
            save_tool.filename = f"{prefix}_{y_col}_change_{t_b}_minus_{t_a}".replace(' ', '_').replace('/', '_')
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.change_plot_pane, prefix)
        self.change_plot_status.object = f"Rendered comparison of **{len(common_patients)}** patients across **{len(x_groups)}** categories."


    def _on_markov_run(self, event):
        self.markov_status.object = "Running..."
        self.markov_results_container.clear()
        
        current_df = self._get_df()
        if current_df is None or current_df.empty:
            self.markov_status.object = "**Error:** No data available."
            return
            
        p_col = self.markov_patient.value
        t_col = self.markov_time.value
        state_col = self.markov_state.value
        cov_col = self.markov_cov.value
        timing = self.markov_timing.value
        
        if not p_col or not t_col or not state_col:
            self.markov_status.object = "**Error:** Must select Patient, Time, and State variables."
            return
            
        df = current_df.copy()
        debug_log = [f"Initial rows: {len(df)}"]
        
        # Sort by patient and time
        if self.markov_time_type.value == "Categorical":
            user_order = [s.strip() for s in self.markov_time_order.value.split(",") if s.strip()]
            if user_order:
                # Robust matching between strings and floats
                t_str = df[t_col].astype(str).str.replace(r'\.0$', '', regex=True)
                order_clean = [s.replace('.0', '') for s in user_order]
                df = df[t_str.isin(order_clean)]
                debug_log.append(f"After filtering to Categorical Order: {len(df)} rows")
                if df.empty:
                    self.markov_status.object = "<br>".join(debug_log) + f"<br>**Error:** Time order '{self.markov_time_order.value}' did not match any values in time column '{t_col}'."
                    return
                order_map = {val: i for i, val in enumerate(order_clean)}
                df["_t_sort"] = t_str.map(order_map)
                df = df.sort_values(by=[p_col, "_t_sort"])
            else:
                df = df.sort_values(by=[p_col, t_col])
        else:
            orig_len = len(df)
            df[t_col] = pd.to_numeric(df[t_col], errors='coerce')
            df = df.dropna(subset=[t_col])
            debug_log.append(f"After dropping NA in time '{t_col}': {len(df)} rows")
            if df.empty and orig_len > 0:
                self.markov_status.object = f"**Error:** Time variable '{t_col}' was parsed as Continuous but all values became missing. Try switching to Categorical."
                return
            df = df.sort_values(by=[p_col, t_col])
            
        orig_len = len(df)
        df = df.dropna(subset=[state_col])
        debug_log.append(f"After dropping NA in state '{state_col}': {len(df)} rows")
        if df.empty and orig_len > 0:
            self.markov_status.object = f"**Error:** State variable '{state_col}' is completely empty."
            return
            
        # Exclude patients with duplicate time points
        patient_time_counts = df.groupby([p_col, t_col]).size()
        patients_with_dupes = patient_time_counts[patient_time_counts > 1].index.get_level_values(0).unique()
        if len(patients_with_dupes) > 0:
            df = df[~df[p_col].isin(patients_with_dupes)]
            debug_log.append(f"Excluded {len(patients_with_dupes)} patients due to duplicate time points. Remaining rows: {len(df)}")
            if df.empty:
                self.markov_status.object = "<br>".join(debug_log) + "<br>**Error:** All patients were excluded because they had multiple readings at the exact same time point."
                return
            self.markov_status.object = "<br>".join(debug_log) + "<br>"
        else:
            self.markov_status.object = "<br>".join(debug_log) + "<br>"
            
        # Exclude patients with < 2 timepoints
        patient_counts = df[p_col].value_counts()
        
        # Let's add debug info about the patient counts
        top_patients = patient_counts.head(5).to_dict()
        msg_patients = f"<br>Patient ID column selected: '{p_col}'. <br>Top patients and their row counts: {top_patients}."
        
        valid_patients = patient_counts[patient_counts >= 2].index
        df = df[df[p_col].isin(valid_patients)]
        
        # Remove the preview table
        self.markov_preview.visible = False
        
        if df.empty:
            msg = f"<br>**Error:** No patients left with >= 2 valid timepoints." + msg_patients
            self.markov_status.object += msg
            return
            
        self.markov_status.object += msg_patients
            
        df['Next_State'] = df.groupby(p_col)[state_col].shift(-1)
        if self.markov_time_type.value == "Continuous":
            df['Delta_t'] = df.groupby(p_col)[t_col].shift(-1) - df[t_col]
        
        if cov_col and cov_col != "None":
            df['Next_Cov'] = df.groupby(p_col)[cov_col].shift(-1)
            
        # Filter to valid transitions
        trans_df = df.dropna(subset=['Next_State']).copy()
        
        if trans_df.empty:
            if len(df) > 0:
                self.markov_status.object += f"<br>**Error:** Found {len(df)} rows, but NO patient had 2 or more consecutive timepoints. Check that you selected the correct Patient ID (currently '{p_col}')."
            else:
                self.markov_status.object += "<br>**Error:** No valid step-to-step transitions found."
            return
            
        # 1. Baseline Transition Matrix Heatmap
        # Count transitions A -> B
        state_counts = trans_df.groupby([state_col, 'Next_State']).size().reset_index(name='Count')
        total_from_A = trans_df.groupby(state_col).size().reset_index(name='Total')
        state_counts = pd.merge(state_counts, total_from_A, on=state_col)
        state_counts['Prob'] = state_counts['Count'] / state_counts['Total']
        
        states = sorted(list(set(trans_df[state_col].unique()) | set(trans_df['Next_State'].unique())))
        states_str = [str(s) for s in states]
        
        state_counts[state_col] = state_counts[state_col].astype(str)
        state_counts['Next_State'] = state_counts['Next_State'].astype(str)
        
        import itertools
        full_grid = pd.DataFrame(list(itertools.product(states_str, states_str)), columns=[state_col, 'Next_State'])
        state_counts = pd.merge(full_grid, state_counts, on=[state_col, 'Next_State'], how='left')
        
        state_counts['Prob'] = state_counts['Prob'].fillna(0.0)
        state_counts['Count'] = state_counts['Count'].fillna(0)
        state_counts['Total'] = state_counts['Total'].fillna(0)
        state_counts['Prob_Str'] = state_counts['Prob'].apply(lambda x: f"{x:.2f}")
        
        from bokeh.palettes import Blues8
        from bokeh.models import ColorBar
        
        # User requested: X-axis = "initial state", Y-axis = "next state"
        p = figure(width=450, height=400, title=f"Transition Probabilities ({state_col})",
                   x_range=states_str, y_range=states_str[::-1],
                   toolbar_location="right", tools="hover,save")
                   
        import math
        p.xaxis.axis_label = "Initial State"
        p.yaxis.axis_label = "Next State"
        p.xaxis.major_label_orientation = math.pi/4
        
        if self.markov_svg_export.value:
            p.output_backend = "svg"
        
        cmap = LinearColorMapper(palette=Blues8[::-1], low=0, high=1.0)
        src = ColumnDataSource(state_counts)
        p.rect(x=state_col, y="Next_State", width=1, height=1, source=src,
               line_color="black", fill_color={"field": "Prob", "transform": cmap})
               
        if self.markov_show_text.value:
            p.text(x=state_col, y="Next_State", text="Prob_Str", text_color="gray",
                   text_font_size="9pt", text_align="center", text_baseline="middle", source=src)
               
        hover = p.select_one(HoverTool)
        hover.tooltips = [
            ("Transition", f"@{state_col} -> @Next_State"),
            ("Probability", "@Prob{0.00}"),
            ("N", "@Count / @Total")
        ]
        
        cbar = ColorBar(color_mapper=cmap, width=8, location=(0,0))
        p.add_layout(cbar, 'right')
        
        # 1b. Transition Network Graph
        import numpy as np
        from bokeh.models import Arrow, NormalHead
        
        N = len(states_str)
        p2 = figure(width=650, height=650, title=f"Transition Network ({state_col})",
                    x_range=(-1.8, 1.8), y_range=(-1.8, 1.8),
                    toolbar_location="right", tools="save")
        p2.axis.visible = False
        p2.grid.visible = False
        
        nodes = {}
        for i, s in enumerate(states_str):
            angle = 2 * np.pi * i / N - np.pi / 2
            nodes[s] = (np.cos(angle), np.sin(angle), angle)
            
        # Draw edges first so they are behind nodes
        for idx, row in state_counts.iterrows():
            u = row[state_col]
            v = row['Next_State']
            prob = row['Prob']
            if prob <= 0: continue
            
            thick = max(1, int(prob * 10))
            if u == v:
                angle = nodes[u][2]
                cx = nodes[u][0] + 0.15 * np.cos(angle)
                cy = nodes[u][1] + 0.15 * np.sin(angle)
                p2.circle([cx], [cy], radius=0.2, fill_color=None, line_color="black", line_width=thick)
                tx = nodes[u][0] + 0.45 * np.cos(angle)
                ty = nodes[u][1] + 0.45 * np.sin(angle)
                p2.text([tx], [ty], text=[f"{prob:.2f}"], text_align="center", text_baseline="middle", text_font_size="8pt", text_color="gray", level="overlay")
            else:
                xA, yA, _ = nodes[u]
                xB, yB, _ = nodes[v]
                dx = xB - xA
                dy = yB - yA
                length = np.hypot(dx, dy)
                ux, uy = dx/length, dy/length
                nx, ny = uy, -ux
                
                offset = 0.1
                gap = 0.2
                sx = xA + nx*offset + ux*gap
                sy = yA + ny*offset + uy*gap
                ex = xB + nx*offset - ux*gap
                ey = yB + ny*offset - uy*gap
                
                arrow = Arrow(end=NormalHead(size=10, fill_color="black", line_color="black"),
                              x_start=sx, y_start=sy, x_end=ex, y_end=ey,
                              line_color="black", line_width=thick)
                p2.add_layout(arrow)
                
                tx = (sx + ex)/2 + nx*0.1
                ty = (sy + ey)/2 + ny*0.1
                p2.text([tx], [ty], text=[f"{prob:.2f}"], text_align="center", text_baseline="middle", text_font_size="8pt", text_color="gray", level="overlay")
                
        if self.markov_svg_export.value:
            p2.output_backend = "svg"
            
        # Draw nodes on top
        node_x = [nodes[s][0] for s in states_str]
        node_y = [nodes[s][1] for s in states_str]
        states_capped = [s[:12] for s in states_str]
        p2.circle(node_x, node_y, size=80, color="lightblue", line_color="black")
        p2.text(x=node_x, y=node_y, text=states_capped, text_align="center", text_baseline="middle", text_font_style="bold", text_font_size="10pt")
                
        plot_col = pn.Column(
            pn.Row(self.markov_prob_caption, self.markov_prob_send_btn, self.markov_prob_send_status),
            pn.pane.Bokeh(p),
            pn.layout.Divider(),
            pn.Row(self.markov_net_caption, self.markov_net_send_btn, self.markov_net_send_status),
            pn.pane.Bokeh(p2),
            sizing_mode="stretch_width"
        )
        self.markov_results_container.append(plot_col)
        self.last_markov_prob_fig = p
        self.last_markov_net_fig = p2
        self.last_markov_fig = p
        self.markov_prob_send_btn.disabled = False
        self.markov_net_send_btn.disabled = False
        self.markov_send_btn.disabled = False
        self.markov_send_all_btn.disabled = False
        
        # 2. Covariate Statistical Analysis
        if cov_col == "None":
            msg = "Baseline transitions calculated (No covariate selected)."
            if "Excluded" in self.markov_status.object:
                self.markov_status.object += msg
            else:
                self.markov_status.object = msg
            return
            
        # Construct X
        if timing == "Time A (Baseline)":
            trans_df['X'] = trans_df[cov_col]
        elif timing == "Time B (Outcome)":
            trans_df['X'] = trans_df['Next_Cov']
        else: # Change
            trans_df['X'] = pd.to_numeric(trans_df['Next_Cov'], errors='coerce') - pd.to_numeric(trans_df[cov_col], errors='coerce')
            
        trans_df = trans_df.dropna(subset=['X'])
        if trans_df.empty:
            self.markov_status.object = "**Error:** Covariate data is empty for transitions."
            return
            
        # Clean string covariates to prevent invisible categories from spacing
        if trans_df['X'].dtype == object:
            trans_df['X'] = trans_df['X'].astype(str).str.strip()
            
        # Is X continuous or categorical?
        try:
            trans_df['X'] = pd.to_numeric(trans_df['X'])
            x_is_cont = True
        except:
            x_is_cont = False
            
        results = []
        # For each starting state A, test if X predicts going to B
        for stateA in states:
            df_A = trans_df[trans_df[state_col] == stateA]
            next_states = df_A['Next_State'].unique()
            
            if len(df_A) < 5:
                for stateB in next_states:
                    n_B = len(df_A[df_A['Next_State'] == stateB])
                    results.append({
                        'From': stateA, 'To': stateB, 'N (Event/Total)': f"{n_B}/{len(df_A)}",
                        'Odds Ratio': float('nan'), 'CI_Lower': float('nan'), 'CI_Upper': float('nan'), 'Coef': float('nan'), 'p-value': float('nan'), 'Test': 'Insufficient N (Total < 5)'
                    })
                continue
                
            for stateB in next_states:
                df_A_to_B = df_A[df_A['Next_State'] == stateB]
                df_A_to_Other = df_A[df_A['Next_State'] != stateB]
                
                n_B = len(df_A_to_B)
                n_Other = len(df_A_to_Other)
                
                if n_B < 3 or n_Other < 3:
                    results.append({
                        'From': stateA, 'To': stateB, 'N (Event/Total)': f"{n_B}/{len(df_A)}",
                        'Odds Ratio': float('nan'), 'CI_Lower': float('nan'), 'CI_Upper': float('nan'), 'Coef': float('nan'), 'p-value': float('nan'), 'Test': 'Insufficient N (<3)'
                    })
                    continue
                    
                y = (df_A['Next_State'] == stateB).astype(int)
                X = df_A['X']
                
                if x_is_cont:
                    # V3: Subject-Clustered GEE Logistic Regression (+ log(dt) adjustment if continuous time)
                    try:
                        import CEtools as cet
                        dt_vals = df_A['Delta_t'].to_numpy(dtype=float) if 'Delta_t' in df_A.columns else None
                        res_gee = cet.fit_clustered_transition_logit(
                            y.to_numpy(dtype=float),
                            X.to_numpy(dtype=float),
                            df_A[p_col].astype(str).to_numpy(),
                            dt=dt_vals,
                        )
                        results.append({
                            'From': stateA, 'To': stateB, 'N (Event/Total)': f"{n_B}/{len(df_A)}",
                            'Odds Ratio': res_gee['or'], 'CI_Lower': res_gee['ci_lo'], 'CI_Upper': res_gee['ci_hi'],
                            'Coef': res_gee['coef'], 'p-value': res_gee['p_value'], 'Test': res_gee['test']
                        })
                    except Exception:
                        # Fallback to Mann-Whitney
                        from scipy.stats import mannwhitneyu
                        stat, pval = mannwhitneyu(X[y==1], X[y==0], alternative='two-sided')
                        results.append({
                            'From': stateA, 'To': stateB, 'N (Event/Total)': f"{n_B}/{len(df_A)}",
                            'Odds Ratio': np.nan, 'CI_Lower': np.nan, 'CI_Upper': np.nan, 'Coef': np.nan, 'p-value': pval, 'Test': 'MWU'
                        })
                else:
                    # Categorical X -> Chi-square or Fisher
                    from scipy.stats import fisher_exact, chi2_contingency
                    contingency = pd.crosstab(y, X)
                    if contingency.shape[1] < 2 or contingency.shape[0] < 2:
                        results.append({
                            'From': stateA, 'To': stateB, 'N (Event/Total)': f"{n_B}/{len(df_A)}",
                            'Odds Ratio': np.nan, 'CI_Lower': np.nan, 'CI_Upper': np.nan, 'Coef': np.nan, 'p-value': np.nan, 'Test': 'Invariant Covariate'
                        })
                    elif contingency.shape == (2,2):
                        oddsr, pval = fisher_exact(contingency)
                        try:
                            a, b = contingency.iloc[1,1], contingency.iloc[1,0]
                            c, d = contingency.iloc[0,1], contingency.iloc[0,0]
                            se = np.sqrt(1/(a+0.5) + 1/(b+0.5) + 1/(c+0.5) + 1/(d+0.5))
                            log_or = np.log(oddsr) if oddsr > 0 else np.nan
                            cil = np.exp(log_or - 1.96*se)
                            ciu = np.exp(log_or + 1.96*se)
                        except:
                            cil, ciu = np.nan, np.nan
                            
                        results.append({
                            'From': stateA, 'To': stateB, 'N (Event/Total)': f"{n_B}/{len(df_A)}",
                            'Odds Ratio': oddsr, 'CI_Lower': cil, 'CI_Upper': ciu, 'Coef': np.nan, 'p-value': pval, 'Test': 'Fisher'
                        })
                    else:
                        try:
                            chi2, pval, dof, ex = chi2_contingency(contingency)
                            results.append({
                                'From': stateA, 'To': stateB, 'N (Event/Total)': f"{n_B}/{len(df_A)}",
                                'Odds Ratio': np.nan, 'CI_Lower': np.nan, 'CI_Upper': np.nan, 'Coef': np.nan, 'p-value': pval, 'Test': 'Chi2'
                            })
                        except:
                            pass
                            
        if results:
            res_df = pd.DataFrame(results)
            # FDR correction
            from statsmodels.stats.multitest import multipletests
            pvals = res_df['p-value'].values
            valid_idx = ~np.isnan(pvals)
            if valid_idx.any():
                _, pvals_fdr, _, _ = multipletests(pvals[valid_idx], method='fdr_bh')
                res_df['FDR_p'] = np.nan
                res_df.loc[valid_idx, 'FDR_p'] = pvals_fdr
                
            if 'FDR_p' in res_df.columns:
                res_df = res_df.sort_values(['FDR_p', 'p-value'])
            else:
                res_df = res_df.sort_values('p-value')
                
            def generate_interpretation(row):
                if pd.notnull(row.get('Odds Ratio')):
                    direction = "increase" if row['Odds Ratio'] > 1 else "decrease"
                elif pd.notnull(row.get('Coef')):
                    direction = "increase" if row['Coef'] > 0 else "decrease"
                else:
                    return "Direction unavailable (Chi2 test/insufficient data)"
                
                return f"Higher {cov_col} values at {timing} {direction} the likelihood of transition from {row['From']} to {row['To']}"
                
            res_df['Interpretation'] = res_df.apply(generate_interpretation, axis=1)
                
            # Format numeric columns for display
            for col in ['Odds Ratio', 'Coef', 'p-value', 'FDR_p']:
                if col in res_df.columns:
                    res_df[col] = res_df[col].apply(lambda x: f"{x:.4g}" if pd.notnull(x) else "")
                    
            interpretation = """
**Statistical Tests Performed:**
- **Continuous Covariates**: Logistic Regression is used to test if the numeric value of the covariate predicts the binary outcome of transitioning to the "To" state (vs all other available states). If regression fails, it falls back to a non-parametric Mann-Whitney U test.
- **Categorical Covariates**: Fisher's Exact Test (for 2x2) or Chi-Square Test is used.
- **FDR**: p-values are corrected for multiple comparisons using the Benjamini-Hochberg method.

**How to interpret these results:**
- **Odds Ratio > 1 (Positive Coef)**: Higher covariate values increase the likelihood of transitioning to the "To" state instead of any other state.
- **Odds Ratio < 1 (Negative Coef)**: Higher covariate values decrease the likelihood.
- **FDR_p < 0.05**: The association is statistically significant after correcting for multiple comparisons.
"""
            # Build plotting df (keep raw values)
            plot_df = res_df.copy()
            for col in ['Odds Ratio', 'Coef', 'p-value', 'FDR_p']:
                plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')
                
            # Replace infinity with NaN to prevent Bokeh JS renderer crashes
            import numpy as np
            plot_df = plot_df.replace([np.inf, -np.inf], np.nan)
            
            try:
                # Covariate Heatmap
                import itertools
                from bokeh.models import Span
                
                full_grid = pd.DataFrame(list(itertools.product(states_str, states_str)), columns=['From', 'To'])
                plot_df['From'] = plot_df['From'].astype(str)
                plot_df['To'] = plot_df['To'].astype(str)
                heat_df = pd.merge(full_grid, plot_df, on=['From', 'To'], how='left')
                
                heat_df['Score'] = 0.0
                mask = heat_df['FDR_p'].notnull() & heat_df['Odds Ratio'].notnull()
                
                fdr_safe = np.where(heat_df['FDR_p'] == 0, 1e-10, heat_df['FDR_p'])
                heat_df.loc[mask, 'Score'] = -np.log10(fdr_safe[mask]) * np.sign(np.log(heat_df.loc[mask, 'Odds Ratio'].astype(float) + 1e-10))
                
                def make_label(row):
                    if pd.isna(row['Odds Ratio']):
                        return ""
                    fdr_str = f"FDR: {row['FDR_p']:.3f}" if not pd.isna(row['FDR_p']) else ""
                    or_str = f"OR: {row['Odds Ratio']:.1e}"
                    return f"{or_str}\n{fdr_str}"
                    
                heat_df['Label'] = heat_df.apply(make_label, axis=1)
                
                hover3 = HoverTool(tooltips=[
                    ("Transition", "@From -> @To"),
                    ("OR", "@{Odds Ratio}{0.0e}"),
                    ("95% CI", "@{CI_Lower}{0.0e} - @{CI_Upper}{0.0e}"),
                    ("FDR", "@{FDR_p}{0.000}")
                ])
                
                p3 = figure(width=400, height=400, title=f"Covariate Effect Heatmap ({cov_col})",
                           x_range=states_str, y_range=states_str[::-1],
                           toolbar_location="right", tools=[hover3, "save"])
                
                p3.xaxis.axis_label = "Initial State"
                p3.yaxis.axis_label = "Next State"
                p3.xaxis.major_label_orientation = math.pi/4
                
                from bokeh.palettes import RdBu10
                cmap3 = LinearColorMapper(palette=RdBu10[::-1], low=-3, high=3)
                src3 = ColumnDataSource(heat_df)
                p3.rect(x="From", y="To", width=1, height=1, source=src3,
                       line_color="white", fill_color={"field": "Score", "transform": cmap3})
                       
                if self.markov_show_text.value:
                    p3.text(x="From", y="To", text="Label", text_color="gray",
                           text_align="center", text_baseline="middle", text_font_size="9pt", source=src3)
                
                cbar3 = ColorBar(color_mapper=cmap3, width=8, location=(0,0), title="-log(FDR) * dir")
                p3.add_layout(cbar3, 'right')
                
                # Forest Plot
                forest_df = plot_df.dropna(subset=['Odds Ratio', 'CI_Lower']).copy()
                if not forest_df.empty:
                    forest_df['Transition'] = forest_df['From'] + " -> " + forest_df['To']
                    if 'FDR_p' in forest_df.columns:
                        forest_df = forest_df.sort_values('FDR_p', ascending=False)
                    
                    trans_list = forest_df['Transition'].tolist()
                    
                    p4 = figure(width=500, height=max(200, len(forest_df)*40 + 50), title="Forest Plot (Odds Ratios)",
                                y_range=trans_list, x_axis_type="log", toolbar_location="right", tools="hover,save")
                    p4.xaxis.axis_label = "Odds Ratio (log scale)"
                    
                    # Safe min/max for x-axis to prevent bokeh crashes
                    min_x = max(0.01, forest_df['CI_Lower'].min() * 0.5)
                    max_x = min(100, forest_df['CI_Upper'].max() * 1.5)
                    if min_x >= max_x:
                        min_x, max_x = 0.01, 100
                    p4.x_range.start = min_x
                    p4.x_range.end = max_x
                    
                    src4 = ColumnDataSource(forest_df)
                    p4.segment(x0="CI_Lower", x1="CI_Upper", y0="Transition", y1="Transition", source=src4, line_width=2, line_color="black")
                    p4.circle(x="Odds Ratio", y="Transition", source=src4, size=8, color="blue")
                    
                    vline = Span(location=1, dimension='height', line_dash='dashed', line_color='red', line_width=2)
                    p4.add_layout(vline)
                    
                    if self.markov_svg_export.value:
                        p3.output_backend = "svg"
                        p4.output_backend = "svg"
                        
                    self.last_markov_forest_fig = p4
                    self.markov_forest_send_btn.disabled = False
                    cov_viz_col = pn.Column(
                        pn.Row(self.markov_cov_caption, self.markov_cov_send_btn, self.markov_cov_send_status),
                        pn.pane.Bokeh(p3),
                        pn.layout.Divider(),
                        pn.Row(self.markov_forest_caption, self.markov_forest_send_btn, self.markov_forest_send_status),
                        pn.pane.Bokeh(p4),
                        sizing_mode="stretch_width"
                    )
                else:
                    if self.markov_svg_export.value:
                        p3.output_backend = "svg"
                    self.last_markov_forest_fig = None
                    self.markov_forest_send_btn.disabled = True
                    cov_viz_col = pn.Column(
                        pn.Row(self.markov_cov_caption, self.markov_cov_send_btn, self.markov_cov_send_status),
                        pn.pane.Bokeh(p3),
                        sizing_mode="stretch_width"
                    )
                    
                self.last_markov_table_df = res_df
                self.last_markov_interpretation = interpretation
                self.last_markov_cov_fig = p3
                self.markov_table_send_btn.disabled = False
                self.markov_cov_send_btn.disabled = False
                self.markov_status.object += "<br>[OK] Covariate Heatmap and Forest Plot successfully rendered."
            except Exception as e:
                cov_viz_col = pn.pane.Markdown(f"**Error plotting covariate visuals:** {str(e)}")
                self.markov_status.object += f"<br>[Error] Error plotting visuals: {str(e)}"
                
            table_col = pn.Column(
                pn.pane.Markdown(interpretation, sizing_mode="stretch_width"),
                pn.Row(self.markov_table_caption, self.markov_table_send_btn, self.markov_table_send_status),
                pn.widgets.Tabulator(res_df, sizing_mode="stretch_width", height=300, pagination=None, show_index=False),
                pn.pane.Markdown("### Covariate Visualizations", sizing_mode="stretch_width"),
                cov_viz_col,
                sizing_mode="stretch_width"
            )
            self.markov_results_container.append(table_col)
            self.markov_status.object += "<br>Analysis complete."
        else:
            self.markov_status.object += "<br>Analysis complete, but no valid tests could be run (insufficient N)."

    def _send_plot_to_html(self, entry: dict, status_pane: pn.pane.Markdown):
        existing_idx = None
        for i, p in enumerate(self.html_plots):
            if p.get("id") == entry.get("id"):
                existing_idx = i
                break
        if existing_idx is not None:
            self.html_plots[existing_idx] = entry
        else:
            self.html_plots.append(entry)

        status_pane.object = f"**Sent '{entry.get('title', 'plot')}' to HTML Report export.**"
        if callable(self.on_send_to_html):
            try:
                self.on_send_to_html(entry)
            except Exception as e:
                print(f"[TimeSeriesController] Failed to send plot to HTML report controller: {e}")

    def _on_send_ts_to_html(self, _=None):
        if self.last_traj_fig is None:
            return
        import re, uuid
        x_col = str(self.ts_x.value or "Time")
        y_col = str(self.ts_y.value or "Value")
        title = self.ts_title.value.strip() if (hasattr(self, "ts_title") and self.ts_title.value) else self._get_default_ts_title()

        fig_uid = getattr(self.last_traj_fig, "_cetools_uid", None)
        if not fig_uid:
            fig_uid = uuid.uuid4().hex[:8]
            self.last_traj_fig._cetools_uid = fig_uid
        self.last_traj_fig._cetools_sent = True

        safe_y = re.sub(r'[^a-zA-Z0-9_]', '_', y_col)
        safe_x = re.sub(r'[^a-zA-Z0-9_]', '_', x_col)
        entry = {
            "id": f"ts_traj_{safe_y}_{safe_x}_{fig_uid}",
            "type": "ts_trajectories",
            "category": "Time Series & Pseudotime",
            "title": title,
            "figure": self.last_traj_fig,
            "caption": self.ts_caption.value.strip() if self.ts_caption.value else ""
        }
        self._send_plot_to_html(entry, self.ts_send_status)

    def _on_send_change_to_html(self, _=None):
        if self.last_change_fig is None:
            return
        import re, uuid
        y_col = str(self.ts_y.value or "Value")
        t_a = str(self.change_t_a.value or "T_A")
        t_b = str(self.change_t_b.value or "T_B")
        if hasattr(self.last_change_fig, "title") and self.last_change_fig.title and self.last_change_fig.title.text:
            title = self.last_change_fig.title.text
        else:
            title = f"Timepoint Change: {y_col} ({t_b} - {t_a})"

        fig_uid = getattr(self.last_change_fig, "_cetools_uid", None)
        if not fig_uid:
            fig_uid = uuid.uuid4().hex[:8]
            self.last_change_fig._cetools_uid = fig_uid
        self.last_change_fig._cetools_sent = True

        safe_y = re.sub(r'[^a-zA-Z0-9_]', '_', y_col)
        safe_ta = re.sub(r'[^a-zA-Z0-9_]', '_', t_a)
        safe_tb = re.sub(r'[^a-zA-Z0-9_]', '_', t_b)
        entry = {
            "id": f"ts_change_{safe_y}_{safe_ta}_{safe_tb}_{fig_uid}",
            "type": "ts_change",
            "category": "Time Series & Pseudotime",
            "title": title,
            "figure": self.last_change_fig,
            "caption": self.change_caption.value.strip() if self.change_caption.value else ""
        }
        self._send_plot_to_html(entry, self.change_send_status)

    def _on_send_markov_prob_to_html(self, _=None):
        if self.last_markov_prob_fig is None:
            return
        import re
        state_col = str(self.markov_state.value or "State")
        title = f"Markov Transition Probabilities ({state_col})"
        cap = self.markov_prob_caption.value.strip() or self.markov_caption.value.strip()
        entry = {
            "id": f"ts_markov_prob_{re.sub(r'[^a-zA-Z0-9_]', '_', state_col)}",
            "type": "ts_markov_prob",
            "category": "Time Series & Pseudotime",
            "title": title,
            "figure": self.last_markov_prob_fig,
            "caption": cap
        }
        self._send_plot_to_html(entry, self.markov_prob_send_status)

    def _on_send_markov_net_to_html(self, _=None):
        if self.last_markov_net_fig is None:
            return
        import re
        state_col = str(self.markov_state.value or "State")
        title = f"Markov Transition Network ({state_col})"
        cap = self.markov_net_caption.value.strip() or self.markov_caption.value.strip()
        entry = {
            "id": f"ts_markov_net_{re.sub(r'[^a-zA-Z0-9_]', '_', state_col)}",
            "type": "ts_markov_net",
            "category": "Time Series & Pseudotime",
            "title": title,
            "figure": self.last_markov_net_fig,
            "caption": cap
        }
        self._send_plot_to_html(entry, self.markov_net_send_status)

    def _on_send_markov_table_to_html(self, _=None):
        if self.last_markov_table_df is None or self.last_markov_table_df.empty:
            return
        import re
        state_col = str(self.markov_state.value or "State")
        cov_col = str(self.markov_cov.value or "Covariate")
        title = f"Markov Covariate Analysis Table ({state_col} ~ {cov_col})"
        cap = self.markov_table_caption.value.strip() or self.markov_caption.value.strip()
        entry = {
            "id": f"ts_markov_table_{re.sub(r'[^a-zA-Z0-9_]', '_', state_col)}_{re.sub(r'[^a-zA-Z0-9_]', '_', cov_col)}",
            "type": "markov_table",
            "category": "Time Series & Pseudotime",
            "title": title,
            "figure": None,
            "markov_table_data": {
                "df": self.last_markov_table_df.copy(),
                "interpretation": self.last_markov_interpretation,
                "state_col": state_col,
                "cov_col": cov_col
            },
            "caption": cap
        }
        self._send_plot_to_html(entry, self.markov_table_send_status)

    def _on_send_markov_cov_to_html(self, _=None):
        if self.last_markov_cov_fig is None:
            return
        import re
        state_col = str(self.markov_state.value or "State")
        cov_col = str(self.markov_cov.value or "Covariate")
        title = f"Markov Covariate Heatmap ({state_col} ~ {cov_col})"
        cap = self.markov_cov_caption.value.strip() or self.markov_caption.value.strip()
        entry = {
            "id": f"ts_markov_cov_{re.sub(r'[^a-zA-Z0-9_]', '_', state_col)}_{re.sub(r'[^a-zA-Z0-9_]', '_', cov_col)}",
            "type": "ts_markov_cov",
            "category": "Time Series & Pseudotime",
            "title": title,
            "figure": self.last_markov_cov_fig,
            "caption": cap
        }
        self._send_plot_to_html(entry, self.markov_cov_send_status)

    def _on_send_markov_forest_to_html(self, _=None):
        if self.last_markov_forest_fig is None:
            return
        import re
        state_col = str(self.markov_state.value or "State")
        cov_col = str(self.markov_cov.value or "Covariate")
        title = f"Markov Odds Ratio Forest Plot ({state_col} ~ {cov_col})"
        cap = self.markov_forest_caption.value.strip() or self.markov_caption.value.strip()
        entry = {
            "id": f"ts_markov_forest_{re.sub(r'[^a-zA-Z0-9_]', '_', state_col)}_{re.sub(r'[^a-zA-Z0-9_]', '_', cov_col)}",
            "type": "ts_markov_forest",
            "category": "Time Series & Pseudotime",
            "title": title,
            "figure": self.last_markov_forest_fig,
            "caption": cap
        }
        self._send_plot_to_html(entry, self.markov_forest_send_status)

    def _on_send_markov_all_to_html(self, _=None):
        sent_items = []
        if self.last_markov_prob_fig is not None:
            self._on_send_markov_prob_to_html()
            sent_items.append("Probabilities")
        if self.last_markov_net_fig is not None:
            self._on_send_markov_net_to_html()
            sent_items.append("Network")
        if self.last_markov_table_df is not None and not self.last_markov_table_df.empty:
            self._on_send_markov_table_to_html()
            sent_items.append("Table")
        if self.last_markov_cov_fig is not None:
            self._on_send_markov_cov_to_html()
            sent_items.append("Covariate Heatmap")
        if self.last_markov_forest_fig is not None:
            self._on_send_markov_forest_to_html()
            sent_items.append("Forest Plot")

        if sent_items:
            self.markov_send_status.object = f"**Sent {len(sent_items)} Markov outputs to HTML export ({', '.join(sent_items)}).**"
        else:
            self.markov_send_status.object = "**No Markov outputs available to send.**"

    def _on_send_markov_to_html(self, _=None):
        return self._on_send_markov_all_to_html(_)

def build_timeseries_section():
    ctrl = TimeSeriesController()
    return ctrl.section, ctrl
