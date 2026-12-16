import io
import numpy as np
import pandas as pd
import panel as pn
from bokeh.plotting import figure
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper, ColorBar, Legend
import scipy.stats as stats
import common_plot

pn.extension()

def no_bokeh_show():
    import bokeh.io
    class DummyContext:
        def __init__(self):
            self.orig = bokeh.io.show
        def __enter__(self):
            bokeh.io.show = lambda *args, **kw: None
        def __exit__(self, *args):
            bokeh.io.show = self.orig
    return DummyContext()

def fdr_bh(pvals):
    pvals = np.asarray(pvals)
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

class MiscController:
    def __init__(self):
        self.master_df = None
        
        # Uploads
        self.loadings_file = pn.widgets.FileInput(accept=".csv,.xlsx", name="Loadings")
        self.meta_file = pn.widgets.FileInput(accept=".csv,.xlsx", name="Metadata")
        self.div_file = pn.widgets.FileInput(accept=".csv,.xlsx", name="Diversity")
        
        self.merge_btn = pn.widgets.Button(name="Merge Uploaded Data", button_type="primary")
        self.merge_btn.on_click(self._on_merge)
        
        self.svg_export = pn.widgets.Checkbox(name="SVG Export Mode (slower)", value=False)
        
        self.preview_pane = pn.pane.DataFrame(pd.DataFrame(), max_height=200, sizing_mode="stretch_width", visible=False)
        self.status = pn.pane.Markdown("")
        
        # Data Slicing
        self.rules = []
        self.sliced_df = None
        
        self.slice_col = pn.widgets.Select(name="Variable to slice by", options=[], width=200)
        self.slice_type = pn.widgets.RadioButtonGroup(name="Type", options=["Categorical", "Continuous"], value="Categorical")
        
        self.slice_cat_val = pn.widgets.MultiChoice(name="Categories to Keep", options=[], width=400)
        self.slice_cont_min = pn.widgets.FloatInput(name="Min", width=100)
        self.slice_cont_max = pn.widgets.FloatInput(name="Max", width=100)
        
        self.slice_input_area = pn.Row(self.slice_cat_val) # dynamic
        
        self.slice_add_btn = pn.widgets.Button(name="Add Rule", button_type="primary", width=100)
        self.slice_clear_btn = pn.widgets.Button(name="Clear Rules", button_type="danger", width=100)
        self.slice_apply_btn = pn.widgets.Button(name="Apply Filters", button_type="success", width=150)
        
        self.slice_rules_pane = pn.pane.Markdown("**Active Rules:** None", sizing_mode="stretch_width")
        self.slice_status = pn.pane.Markdown("")
        
        self.slice_download_btn = pn.widgets.FileDownload(
            filename="sliced_data.csv",
            button_type="primary",
            name="Download Sliced CSV",
            visible=False,
            width=200
        )
        
        self.slice_col.param.watch(self._update_slicing_ui, "value")
        self.slice_type.param.watch(self._update_slicing_ui, "value")
        self.slice_add_btn.on_click(self._add_rule)
        self.slice_clear_btn.on_click(self._clear_rules)
        self.slice_apply_btn.on_click(self._apply_slicing)

        
        self.html_plots = []
        self.on_send_to_html = None

        # Continuous vs Continuous
        self.cvc_btn = pn.widgets.Button(name="Visualize", button_type="success")
        self.cvc_btn.on_click(self._update_cvc)
        self.cvc_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=250)
        self.cvc_send_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", disabled=True, width=120)
        self.cvc_send_btn.on_click(self._on_send_cvc_to_html)
        self.cvc_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.last_cvc_fig = None
        self.cvc_x = pn.widgets.Select(name="X (Continuous)", options=[], width=150)
        self.cvc_y = pn.widgets.Select(name="Y (Continuous)", options=[], width=150)
        self.cvc_color = pn.widgets.Select(name="Color by", options=[], width=150)
        self.cvc_color_mode = pn.widgets.RadioButtonGroup(name="Color Mode", options=["categorical", "continuous"], value="categorical")
        self.cvc_corr = pn.widgets.RadioButtonGroup(name="Correlation", options=["pearson", "spearman"], value="pearson")
        self.cvc_reg = pn.widgets.Checkbox(name="Show Regression & Envelope", value=True)
        
        self.cvc_plot_pane = pn.pane.Bokeh(sizing_mode="fixed", width=600, height=400)
        self.cvc_stats_pane = pn.pane.Markdown("")
        
        # Categorical vs Continuous
        self.cat_btn = pn.widgets.Button(name="Visualize", button_type="success")
        self.cat_btn.on_click(self._update_cat)
        self.cat_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=250)
        self.cat_send_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", disabled=True, width=120)
        self.cat_send_btn.on_click(self._on_send_cat_to_html)
        self.cat_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.last_cat_fig = None
        self.cat_x = pn.widgets.Select(name="X (Categorical)", options=[], width=150)
        self.cat_y = pn.widgets.Select(name="Y (Continuous)", options=[], width=150)
        self.cat_stat = pn.widgets.RadioButtonGroup(name="Test", options=["mann-whitney", "kruskal-wallis"], value="kruskal-wallis")
        self.cat_fdr = pn.widgets.Checkbox(name="FDR Correction", value=True)
        
        self.cat_plot_pane = pn.pane.Bokeh(sizing_mode="fixed", width=600, height=400)

        # Regression Matrix
        self.reg_btn = pn.widgets.Button(name="Visualize", button_type="success")
        self.reg_btn.on_click(self._update_reg)
        self.reg_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=250)
        self.reg_send_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", disabled=True, width=120)
        self.reg_send_btn.on_click(self._on_send_reg_to_html)
        self.reg_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.last_reg_fig = None
        self.reg_vars = pn.widgets.MultiChoice(name="Continuous variables to correlate", options=[], width=500)
        self.reg_plot_pane = pn.pane.Bokeh(sizing_mode="fixed", width=850, height=600)
        self.reg_status = pn.pane.Markdown("")

        # Categorical Covariance Matrix
        self.cat_cov_btn = pn.widgets.Button(name="Visualize", button_type="success")
        self.cat_cov_btn.on_click(self._update_cat_cov)
        self.cat_cov_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=250)
        self.cat_cov_send_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", disabled=True, width=120)
        self.cat_cov_send_btn.on_click(self._on_send_cat_cov_to_html)
        self.cat_cov_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.last_cat_cov_fig = None
        self.cat_cov_vars = pn.widgets.MultiChoice(name="Categorical variables to correlate", options=[], width=500)
        self.cat_cov_plot_pane = pn.pane.Bokeh(sizing_mode="fixed", width=850, height=600)
        self.cat_cov_status = pn.pane.Markdown("")
        
        self.reg_show_overlay = pn.widgets.Checkbox(name="Show text overlay", value=True)
        self.cat_cov_show_overlay = pn.widgets.Checkbox(name="Show text overlay", value=True)
        self.reg_show_overlay.param.watch(self._update_reg, "value")
        self.cat_cov_show_overlay.param.watch(self._update_cat_cov, "value")

        # ---- V3 Dataset Quality & Diagnostic Plots ----
        self.diag_select = pn.widgets.Select(
            name="Diagnostic / Insight Plot",
            options=[
                "Signal Depth vs. Richness (roi_auc vs. richness)",
                "ROI Capture Ratio (roi_auc / total_auc)",
                "Dominance Skew (Effective Diversity hill_q1 vs. Peak Count richness)",
                "Peak vs. Continuous Diversity Concordance (shannon vs. continuous_shannon)",
                "Diversity Structure: Richness vs. Shannon (richness vs. shannon)",
                "Diversity Structure: Rare vs. Dominant Peaks (hill_q1 vs. hill_q2)",
                "Diversity Structure: Entropy vs. Chemical Spread (continuous_shannon vs. rao_q)",
                "Diversity Structure: Evenness vs. Richness (pielou_evenness vs. richness)",
                "Run-Order / Instrument Drift Check (Order/Time vs. roi_auc)",
            ],
            value="Signal Depth vs. Richness (roi_auc vs. richness)",
            width=520,
        )
        self.diag_color_col = pn.widgets.Select(name="Color by (optional)", options=["None"], value="None", width=180)
        self.diag_order_col = pn.widgets.Select(name="Run-order / Drift X col (for Drift Check)", options=["Auto"], value="Auto", width=220)
        self.diag_run_btn = pn.widgets.Button(name="Generate Diagnostic Plot", button_type="success", width=180)
        self.diag_run_btn.on_click(self._update_diagnostic)
        self.diag_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=200)
        self.diag_send_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", disabled=True, width=120)
        self.diag_send_btn.on_click(self._on_send_diag_to_html)
        self.diag_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.last_diag_fig = None
        self.last_diag_title = ""
        self.diag_interp_md = pn.pane.Markdown(
            "_Select a diagnostic check above and click **Generate Diagnostic Plot** to inspect potential dataset biases with a plain-English interpretation._",
            styles={
                "background": "#f8fafc",
                "border-left": "4px solid #94a3b8",
                "padding": "10px 14px",
                "border-radius": "4px",
                "color": "#334155",
            },
            sizing_mode="stretch_width",
        )
        self.diag_plot_pane = pn.pane.Bokeh(sizing_mode="fixed", width=680, height=420)
        
        self.section = pn.Column(
            pn.pane.Markdown("## Miscellaneous Visualizations\nUpload standalone files, or let the session automatically bridge generated data here."),
            pn.pane.Markdown("### 1. Manual Data Upload"),
            pn.Row(
                pn.Column("Loadings (CSV/Excel)", self.loadings_file),
                pn.Column("Metadata (CSV/Excel)", self.meta_file),
                pn.Column("Diversity (CSV/Excel)", self.div_file)
            ),
            pn.Row(self.merge_btn, self.status),
            self.preview_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### Data Slicing"),
            pn.Row(self.slice_col, pn.Column("Type:", self.slice_type), self.slice_input_area, pn.Column("", self.slice_add_btn)),
            self.slice_rules_pane,
            pn.Row(self.slice_apply_btn, self.slice_clear_btn, self.slice_download_btn),
            self.slice_status,
            pn.layout.Divider(),
            pn.Row(self.svg_export),
            pn.pane.Markdown("### Continuous vs Continuous"),
            pn.Row(self.cvc_x, self.cvc_y, self.cvc_color, pn.Column("Color mode:", self.cvc_color_mode)),
            pn.Row(self.cvc_corr, self.cvc_reg, pn.Spacer(width=12), self.cvc_btn, self.cvc_caption, self.cvc_send_btn, self.cvc_send_status),
            self.cvc_stats_pane,
            self.cvc_plot_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### Categorical vs Continuous"),
            pn.Row(self.cat_x, self.cat_y),
            pn.Row(self.cat_stat, self.cat_fdr, pn.Spacer(width=12), self.cat_btn, self.cat_caption, self.cat_send_btn, self.cat_send_status),
            self.cat_plot_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### Regression Matrix (Continuous)"),
            pn.Row(self.reg_vars, pn.Spacer(width=12), self.reg_show_overlay, self.reg_btn, self.reg_caption, self.reg_send_btn, self.reg_send_status),
            self.reg_status,
            self.reg_plot_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### Covariance Matrix (Categorical)"),
            pn.Row(self.cat_cov_vars, pn.Spacer(width=12), self.cat_cov_show_overlay, self.cat_cov_btn, self.cat_cov_caption, self.cat_cov_send_btn, self.cat_cov_send_status),
            self.cat_cov_status,
            self.cat_cov_plot_pane,
            pn.layout.Divider(),
            pn.pane.Markdown("### Dataset Quality & Diagnostic Plots (V3)\n_Check for hidden technical biases (signal depth, ROI clipping, single-peak dominance, peak-calling divergence, or run-order drift)._"),
            pn.Row(self.diag_select, self.diag_color_col, self.diag_order_col),
            pn.Row(self.diag_run_btn, pn.Spacer(width=12), self.diag_caption, self.diag_send_btn, self.diag_send_status),
            self.diag_interp_md,
            self.diag_plot_pane,
            sizing_mode="stretch_width"
        )

    def _get_df(self):
        if getattr(self, 'sliced_df', None) is not None:
            return self.sliced_df
        return self.master_df

    def _update_slicing_ui(self, *_):
        if self.master_df is None or not self.slice_col.value: return
        
        col = self.slice_col.value
        if self.slice_type.value == "Categorical":
            unique_vals = [str(x) for x in self.master_df[col].dropna().unique()]
            self.slice_cat_val.options = sorted(unique_vals)
            self.slice_cat_val.value = []
            self.slice_input_area[:] = [self.slice_cat_val]
        else:
            s = pd.to_numeric(self.master_df[col], errors='coerce').dropna()
            if not s.empty:
                self.slice_cont_min.value = float(s.min())
                self.slice_cont_max.value = float(s.max())
            self.slice_input_area[:] = [self.slice_cont_min, self.slice_cont_max]

    def _add_rule(self, *_):
        if not self.slice_col.value: return
        col = self.slice_col.value
        stype = self.slice_type.value
        
        if stype == "Categorical":
            vals = self.slice_cat_val.value
            if not vals: return
            self.rules.append({
                "col": col, "type": "Categorical", "vals": vals,
                "desc": f"`{col}` in {vals}"
            })
        else:
            vmin = self.slice_cont_min.value
            vmax = self.slice_cont_max.value
            if vmin is None or vmax is None: return
            self.rules.append({
                "col": col, "type": "Continuous", "min": vmin, "max": vmax,
                "desc": f"{vmin} <= `{col}` <= {vmax}"
            })
            
        self._update_rules_display()
        
    def _clear_rules(self, *_):
        self.rules = []
        self._update_rules_display()
        
    def _update_rules_display(self):
        if not self.rules:
            self.slice_rules_pane.object = "**Active Rules:** None"
        else:
            lines = ["**Active Rules:**"]
            for i, r in enumerate(self.rules):
                lines.append(f"{i+1}. {r['desc']}")
            self.slice_rules_pane.object = "\n".join(lines)

    def _apply_slicing(self, *_):
        if self.master_df is None: return
        
        df = self.master_df.copy()
        for r in self.rules:
            col = r["col"]
            if r["type"] == "Categorical":
                df = df[df[col].astype(str).isin(r["vals"])]
            else:
                s = pd.to_numeric(df[col], errors='coerce')
                df = df[(s >= r["min"]) & (s <= r["max"])]
                
        self.sliced_df = df.copy()
        self.slice_status.object = f"**Sliced dataframe created:** {len(self.sliced_df)} rows remaining (from {len(self.master_df)})."
        self.preview_pane.object = self.sliced_df.head(10)
        
        sio = io.BytesIO()
        self.sliced_df.to_csv(sio)
        sio.seek(0)
        self.slice_download_btn.file = sio
        self.slice_download_btn.visible = True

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

    def bridge_data(self, loadings_df=None, meta_df=None, div_df=None, master_df=None):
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
            
        self._populate_dropdowns()

    def _populate_dropdowns(self):
        if self.master_df is None: return
        self.preview_pane.object = self.master_df.head(10)
        self.preview_pane.visible = True
        self.sliced_df = None
        self._clear_rules()
        self.slice_status.object = ""
        self.slice_download_btn.visible = False
        
        cols = list(self.master_df.columns)
        num_cols = []
        cat_cols = []
        for c in cols:
            if pd.api.types.is_numeric_dtype(self.master_df[c]):
                num_cols.append(c)
            else:
                try:
                    pd.to_numeric(self.master_df[c])
                    num_cols.append(c)
                except:
                    cat_cols.append(c)
                    
        self.cvc_x.options = num_cols
        self.cvc_y.options = num_cols
        self.cvc_color.options = ["None"] + cols
        
        self.cat_x.options = cols
        self.cat_y.options = num_cols

        self.reg_vars.options = num_cols
        self.reg_vars.value = [c for c in num_cols if "basis" not in str(c).lower()]
        
        self.cat_cov_vars.options = cols
        self.cat_cov_vars.value = [c for c in cols if c not in num_cols]
        
        if num_cols:
            self.cvc_x.value = num_cols[0]
            self.cvc_y.value = num_cols[min(1, len(num_cols)-1)]
            self.cat_y.value = num_cols[0]
        if cols:
            self.cat_x.value = cols[0]
            
        self.slice_col.options = cols
        if cols: self.slice_col.value = cols[0]
        self._update_slicing_ui()

        self.diag_color_col.options = ["None"] + cols
        self.diag_order_col.options = ["Auto"] + num_cols
        self.diag_order_col.value = "Auto"
            
        # Do not automatically update plots here. Let user hit Visualize.

    def _update_cvc(self, *_):
        self.cvc_plot_pane.object = None
        self.last_cvc_fig = None
        self.cvc_send_btn.disabled = True
        self.cvc_send_status.object = ""
        df_source = self._get_df()
        if df_source is None or df_source.empty:
            self.cvc_stats_pane.object = "**Error: No data available.**"
            return
        if not self.cvc_x.value or not self.cvc_y.value:
            return
            
        x_col = self.cvc_x.value
        y_col = self.cvc_y.value
        color_col = self.cvc_color.value
        
        x_s = pd.to_numeric(df_source[x_col], errors='coerce')
        if isinstance(x_s, pd.DataFrame): x_s = x_s.iloc[:, 0]
        y_s = pd.to_numeric(df_source[y_col], errors='coerce')
        if isinstance(y_s, pd.DataFrame): y_s = y_s.iloc[:, 0]
        
        df = pd.DataFrame({x_col: x_s, y_col: y_s})
        
        if color_col is not None and color_col != "None" and color_col in df_source.columns:
            c_s = df_source[color_col]
            if isinstance(c_s, pd.DataFrame): c_s = c_s.iloc[:, 0]
            df[color_col] = c_s
        else:
            color_col = "None"
        
        df = df.dropna(subset=[x_col, y_col])
        if df.empty:
            return
            
        x = df[x_col].values
        y = df[y_col].values
        
        if self.cvc_corr.value == "pearson":
            r, p = stats.pearsonr(x, y)
            stat_txt = f"**Pearson r:** {r:.3f} (p-value: {p:.3e})"
        else:
            r, p = stats.spearmanr(x, y)
            stat_txt = f"**Spearman r:** {r:.3f} (p-value: {p:.3e})"
        self.cvc_stats_pane.object = stat_txt
        
        p_fig = figure(width=400, height=400, title=f"{y_col} vs {x_col}",
                       x_axis_label=x_col, y_axis_label=y_col,
                       tools="pan,wheel_zoom,box_zoom,reset,save",
                       output_backend="svg" if self.svg_export.value else "canvas")
                       
        if color_col == "None":
            p_fig.circle(x, y, size=8, alpha=0.7)
        else:
            c_vals = df[color_col]
            is_cont = False
            if self.cvc_color_mode.value == "continuous":
                c_vals = pd.to_numeric(c_vals, errors='coerce')
                is_cont = True
                
            if is_cont:
                from bokeh.palettes import Magma256
                valid_c = c_vals.dropna()
                c_min = valid_c.min() if len(valid_c) > 0 else 0
                c_max = valid_c.max() if len(valid_c) > 0 else 1
                mapper = LinearColorMapper(palette=Magma256, low=c_min, high=c_max)
                src = ColumnDataSource(dict(x=x, y=y, c=c_vals))
                p_fig.circle("x", "y", size=8, alpha=0.7, fill_color={"field": "c", "transform": mapper}, line_color=None, source=src)
                bar = ColorBar(color_mapper=mapper, title=color_col)
                p_fig.add_layout(bar, "right")
            else:
                c_vals = c_vals.astype(str)
                unique = sorted(c_vals.unique())
                from bokeh.palettes import Category10, Magma256
                palette = list(Category10[10]) if len(unique) <= 10 else [Magma256[i] for i in np.linspace(0, 255, len(unique), dtype=int)]
                cmap = {c: palette[i%len(palette)] for i, c in enumerate(unique)}
                
                from bokeh.models import Legend, LegendItem
                color_items = []
                for c in unique:
                    mask = (c_vals == c).values
                    src = ColumnDataSource(dict(x=x[mask], y=y[mask]))
                    renderer = p_fig.circle("x", "y", size=8, alpha=0.7, fill_color=cmap[c], line_color=None, source=src)
                    color_items.append(LegendItem(label=str(c)[:12], renderers=[renderer]))
                
                if color_items:
                    color_legend = Legend(items=color_items, click_policy="hide")
                    p_fig.add_layout(color_legend, "right")

        if self.cvc_reg.value and len(x) > 2:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            x_seq = np.linspace(x.min(), x.max(), 100)
            y_seq = intercept + slope * x_seq
            if self.cvc_corr.value == "pearson":
                reg_label = f"Regression (r={r:.3f}, p={p:.3e})"
            else:
                reg_label = f"Regression (rho={r:.3f}, p={p:.3e})"
            reg_renderer = p_fig.line(x_seq, y_seq, color='red', line_width=2)
            
            n = len(x)
            if n > 2:
                y_pred = intercept + slope * x
                sse = np.sum((y - y_pred)**2)
                s_e = np.sqrt(sse / (n - 2))
                t_val = stats.t.ppf(0.975, n - 2)
                x_mean = np.mean(x)
                me = t_val * s_e * np.sqrt(1/n + (x_seq - x_mean)**2 / np.sum((x - x_mean)**2))
                y_ci_lower = y_seq - me
                y_ci_upper = y_seq + me
                
                p_fig.patch(
                    np.append(x_seq, x_seq[::-1]),
                    np.append(y_ci_lower, y_ci_upper[::-1]),
                    color='red', alpha=0.2, line_width=0
                )
            
            from bokeh.models import Legend, LegendItem
            reg_legend = Legend(items=[LegendItem(label=reg_label, renderers=[reg_renderer])], click_policy="hide")
            p_fig.add_layout(reg_legend, "below")

        self.last_cvc_fig = p_fig
        self.cvc_send_btn.disabled = False
        self.cvc_plot_pane.object = p_fig
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.cvc_plot_pane, prefix)

    def _update_cat(self, *_):
        self.cat_plot_pane.object = None
        self.last_cat_fig = None
        self.cat_send_btn.disabled = True
        self.cat_send_status.object = ""
        df_source = self._get_df()
        if df_source is None or df_source.empty:
            return
        if not self.cat_x.value or not self.cat_y.value:
            return
            
        x_col = self.cat_x.value
        y_col = self.cat_y.value
        
        x_s = df_source[x_col]
        if isinstance(x_s, pd.DataFrame): x_s = x_s.iloc[:, 0]
        y_s = pd.to_numeric(df_source[y_col], errors='coerce')
        if isinstance(y_s, pd.DataFrame): y_s = y_s.iloc[:, 0]
        
        df = pd.DataFrame({x_col: x_s.astype(str), y_col: y_s})
        df = df.dropna(subset=[y_col])
        
        if df.empty:
            self.cat_plot_pane.object = None
            return
            
        groups = sorted(df[x_col].unique())
        if len(groups) < 2:
            self.cat_plot_pane.object = None
            return
            
        import itertools
        pairs = list(itertools.combinations(groups, 2))
        pvals = []
        for g1, g2 in pairs:
            v1 = df[df[x_col] == g1][y_col].values
            v2 = df[df[x_col] == g2][y_col].values
            if len(v1) == 0 or len(v2) == 0:
                pvals.append(1.0)
                continue
            if self.cat_stat.value == "mann-whitney":
                try:
                    _, p = stats.mannwhitneyu(v1, v2, alternative='two-sided')
                except:
                    p = 1.0
            else:
                try:
                    _, p = stats.kruskal(v1, v2)
                except:
                    p = 1.0
            pvals.append(p)
            
        if self.cat_fdr.value and len(pvals) > 0:
            pvals = fdr_bh(pvals)
            
        def get_asterisks(p):
            if p < 0.001: return "***"
            if p < 0.01: return "**"
            if p < 0.05: return "*"
            return "n.s."
            
        import math
        p_fig = figure(width=600, height=400, title=f"{y_col} by {x_col}",
                       tools="pan,wheel_zoom,box_zoom,reset,save",
                       output_backend="svg" if self.svg_export.value else "canvas")
                       
        p_fig.xaxis.ticker = list(range(len(groups)))
        p_fig.xaxis.major_label_overrides = {i: g for i, g in enumerate(groups)}
        p_fig.xaxis.major_label_orientation = math.pi / 4
        
        rng = np.random.default_rng(42)
        for i, g in enumerate(groups):
            vals = df[df[x_col] == g][y_col].values
            if len(vals) == 0: continue
            xs = i + rng.uniform(-0.15, 0.15, size=len(vals))
            p_fig.circle(xs, vals, size=6, alpha=0.6)
            med = np.median(vals)
            p_fig.line([i-0.2, i+0.2], [med, med], color='black', line_width=2)
            
        max_y = df[y_col].max()
        y_range = max_y - df[y_col].min()
        if y_range == 0: y_range = 1
        step = y_range * 0.1
        current_y = max_y + step
        
        for (g1, g2), p in zip(pairs, pvals):
            ast = get_asterisks(p)
            if ast == "n.s.": continue
            
            i1 = groups.index(g1)
            i2 = groups.index(g2)
            
            p_fig.line([i1, i1, i2, i2], [current_y - step*0.2, current_y, current_y, current_y - step*0.2], color='black', line_width=1.5)
            p_fig.text(x=[(i1+i2)/2], y=[current_y], text=[ast], text_align="center", text_baseline="bottom")
            current_y += step
            
        self.last_cat_fig = p_fig
        self.cat_send_btn.disabled = False
        self.cat_plot_pane.object = p_fig
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.cat_plot_pane, prefix)

    def _update_reg(self, *_):
        from bokeh.models import LinearColorMapper, HoverTool, ColorBar
        from bokeh.plotting import figure
        from scipy import stats
        import math
        
        self.last_reg_fig = None
        self.reg_send_btn.disabled = True
        self.reg_send_status.object = ""
        df_source = self._get_df()
        if df_source is None or df_source.empty:
            self.reg_status.object = "**Error: No data available.**"
            return
            
        vars = self.reg_vars.value
        if not vars or len(vars) < 2:
            self.reg_status.object = "**Error: Please select at least two variables.**"
            return
            
        data = []
        for i, v1 in enumerate(vars):
            for j, v2 in enumerate(vars):
                if i > j: # Half square (lower triangle)
                    df_pair = df_source[[v1, v2]].dropna()
                    if len(df_pair) < 3:
                        data.append({'var1': v1, 'var2': v2, 'r': np.nan, 'p': np.nan})
                        continue
                    try:
                        res = stats.linregress(df_pair[v2], df_pair[v1])
                        data.append({'var1': v1, 'var2': v2, 'r': res.rvalue, 'p': res.pvalue})
                    except Exception:
                        data.append({'var1': v1, 'var2': v2, 'r': np.nan, 'p': np.nan})
                        
        plot_df = pd.DataFrame(data)
        def format_text(row):
            if pd.isna(row['r']): return ""
            p = row['p']
            if pd.isna(p): return f"r={row['r']:.2f}\np=NaN"
            p_str = "<0.001" if p < 0.001 else f"{p:.3f}"
            return f"r={row['r']:.2f}\np={p_str}"
        plot_df['text'] = plot_df.apply(format_text, axis=1)
        
        from bokeh.palettes import RdBu
        cmap = LinearColorMapper(palette=list(reversed(RdBu[11])), low=-1.0, high=1.0, nan_color="lightgray")
        
        p = figure(title="Regression Matrix (r-value)",
                   x_range=vars[:-1], y_range=list(reversed(vars[1:])),
                   x_axis_location="above", width=850, height=600,
                   tools="hover,save,pan,wheel_zoom,box_zoom,reset", toolbar_location="right")
                   
        p.xaxis.major_label_orientation = math.pi / 4
        
        p.rect(x="var2", y="var1", width=1, height=1, source=plot_df,
               line_color="white", fill_color={"field": "r", "transform": cmap})
               
        if self.reg_show_overlay.value:
            p.text(x="var2", y="var1", text="text", text_color="gray", 
                   text_align="center", text_baseline="middle", 
                   text_font_size="10pt", source=plot_df)
               
        hover = p.select_one(HoverTool)
        hover.tooltips = [
            ("Pair", "@var1 vs @var2"),
            ("r", "@r{0.000}"),
            ("p-value", "@p{0.00e-0}")
        ]
        
        color_bar = ColorBar(color_mapper=cmap, width=8, location=(0,0))
        p.add_layout(color_bar, 'right')
        
        if self.svg_export.value:
            p.output_backend = "svg"
            
        self.last_reg_fig = p
        self.reg_send_btn.disabled = False
        self.reg_plot_pane.object = p
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.reg_plot_pane, prefix)
        self.reg_status.object = ""


    def _update_cat_cov(self, *_):
        from bokeh.models import LinearColorMapper, HoverTool, ColorBar
        from bokeh.plotting import figure
        import scipy.stats as ss
        import math
        
        self.last_cat_cov_fig = None
        self.cat_cov_send_btn.disabled = True
        self.cat_cov_send_status.object = ""
        def cramers_v_and_p(x, y):
            confusion_matrix = pd.crosstab(x, y)
            chi2, p_value, _, _ = ss.chi2_contingency(confusion_matrix)
            n = confusion_matrix.sum().sum()
            phi2 = chi2 / n
            r, k = confusion_matrix.shape
            if n == 0 or min(r, k) == 1:
                return np.nan, np.nan
            phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
            rcorr = r - ((r-1)**2)/(n-1)
            kcorr = k - ((k-1)**2)/(n-1)
            denom = min((kcorr-1), (rcorr-1))
            if denom == 0: return np.nan, np.nan
            v = np.sqrt(phi2corr / denom)
            return v, p_value

        df_source = self._get_df()
        if df_source is None or df_source.empty:
            self.cat_cov_status.object = "**Error: No data available.**"
            return
            
        vars = self.cat_cov_vars.value
        if not vars or len(vars) < 2:
            self.cat_cov_status.object = "**Error: Please select at least two variables.**"
            return
            
        data = []
        for i, v1 in enumerate(vars):
            for j, v2 in enumerate(vars):
                if i > j:
                    df_pair = df_source[[v1, v2]].dropna()
                    if len(df_pair) < 3:
                        data.append({'var1': v1, 'var2': v2, 'v': np.nan, 'p': np.nan})
                        continue
                    try:
                        v_val, p_val = cramers_v_and_p(df_pair[v1], df_pair[v2])
                        data.append({'var1': v1, 'var2': v2, 'v': v_val, 'p': p_val})
                    except Exception:
                        data.append({'var1': v1, 'var2': v2, 'v': np.nan, 'p': np.nan})
                        
        plot_df = pd.DataFrame(data)
        def format_text(row):
            if pd.isna(row['v']):
                return ""
            p = row['p']
            if pd.isna(p): return f"V={row['v']:.2f}\np=NaN"
            p_str = "<0.001" if p < 0.001 else f"{p:.3f}"
            return f"V={row['v']:.2f}\np={p_str}"
        plot_df['text'] = plot_df.apply(format_text, axis=1)
        
        from bokeh.palettes import Blues
        cmap = LinearColorMapper(palette=list(reversed(Blues[9])), low=0.0, high=1.0, nan_color="lightgray")
        
        p = figure(title="Categorical Covariance Matrix (Cramér's V)",
                   x_range=vars[:-1], y_range=list(reversed(vars[1:])),
                   x_axis_location="above", width=850, height=600,
                   tools="hover,save,pan,wheel_zoom,box_zoom,reset", toolbar_location="right")
                   
        p.xaxis.major_label_orientation = math.pi / 4
        
        p.rect(x="var2", y="var1", width=1, height=1, source=plot_df,
               line_color="white", fill_color={"field": "v", "transform": cmap})
               
        if self.cat_cov_show_overlay.value:
            p.text(x="var2", y="var1", text="text", text_color="gray", 
                   text_align="center", text_baseline="middle", 
                   text_font_size="10pt", source=plot_df)
               
        hover = p.select_one(HoverTool)
        hover.tooltips = [
            ("Pair", "@var1 vs @var2"),
            ("Cramér's V", "@v{0.000}"),
            ("p-value", "@p{0.00e-0}")
        ]
        
        color_bar = ColorBar(color_mapper=cmap, width=8, location=(0,0))
        p.add_layout(color_bar, 'right')
        
        if self.svg_export.value:
            p.output_backend = "svg"
            
        self.last_cat_cov_fig = p
        self.cat_cov_send_btn.disabled = False
        self.cat_cov_plot_pane.object = p
        from common_plot import apply_export_prefix_to_pane
        prefix = getattr(self, "export_prefix", "CE_analysis")
        apply_export_prefix_to_pane(self.cat_cov_plot_pane, prefix)
        self.cat_cov_status.object = ""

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
                print(f"[MiscController] Failed to send plot to HTML report controller: {e}")

    def _on_send_cvc_to_html(self, _=None):
        if self.last_cvc_fig is None:
            return
        import re
        x_col = str(self.cvc_x.value or "X")
        y_col = str(self.cvc_y.value or "Y")
        safe_x = re.sub(r'[^a-zA-Z0-9_]', '_', x_col)
        safe_y = re.sub(r'[^a-zA-Z0-9_]', '_', y_col)
        title = f"CVC: {y_col} vs {x_col}"
        entry = {
            "id": f"misc_cvc_{safe_x}_{safe_y}",
            "title": title,
            "figure": self.last_cvc_fig,
            "caption": self.cvc_caption.value.strip() if self.cvc_caption.value else ""
        }
        self._send_plot_to_html(entry, self.cvc_send_status)

    def _on_send_cat_to_html(self, _=None):
        if self.last_cat_fig is None:
            return
        import re
        x_col = str(self.cat_x.value or "X")
        y_col = str(self.cat_y.value or "Y")
        safe_x = re.sub(r'[^a-zA-Z0-9_]', '_', x_col)
        safe_y = re.sub(r'[^a-zA-Z0-9_]', '_', y_col)
        title = f"Comparison: {y_col} by {x_col}"
        entry = {
            "id": f"misc_cat_{safe_x}_{safe_y}",
            "title": title,
            "figure": self.last_cat_fig,
            "caption": self.cat_caption.value.strip() if self.cat_caption.value else ""
        }
        self._send_plot_to_html(entry, self.cat_send_status)

    def _on_send_reg_to_html(self, _=None):
        if self.last_reg_fig is None:
            return
        import re
        vars_list = [re.sub(r'[^a-zA-Z0-9_]', '_', str(v)) for v in (self.reg_vars.value or [])]
        vars_tag = "_".join(vars_list[:4]) if vars_list else "all"
        title = "Regression Matrix (Continuous)"
        entry = {
            "id": f"misc_reg_{vars_tag}",
            "title": title,
            "figure": self.last_reg_fig,
            "caption": self.reg_caption.value.strip() if self.reg_caption.value else ""
        }
        self._send_plot_to_html(entry, self.reg_send_status)

    def _on_send_cat_cov_to_html(self, _=None):
        if self.last_cat_cov_fig is None:
            return
        import re
        vars_list = [re.sub(r'[^a-zA-Z0-9_]', '_', str(v)) for v in (self.cat_cov_vars.value or [])]
        vars_tag = "_".join(vars_list[:4]) if vars_list else "all"
        title = "Categorical Covariance Matrix (Cramér's V)"
        entry = {
            "id": f"misc_cat_cov_{vars_tag}",
            "title": title,
            "figure": self.last_cat_cov_fig,
            "caption": self.cat_cov_caption.value.strip() if self.cat_cov_caption.value else ""
        }
        self._send_plot_to_html(entry, self.cat_cov_send_status)

    def _set_diag_card(self, level: str, title: str, body: str):
        colors = {
            "ok": ("#f0fdf4", "#16a34a", "#14532d"),
            "warn": ("#fffbeb", "#d97706", "#78350f"),
            "alert": ("#fef2f2", "#dc2626", "#7f1d1d"),
            "insight": ("#eff6ff", "#2563eb", "#1e3a8a"),
            "info": ("#f8fafc", "#64748b", "#334155"),
        }
        bg, border, fg = colors.get(level, colors["info"])
        self.diag_interp_md.styles = {
            "background": bg,
            "border-left": f"4px solid {border}",
            "padding": "10px 14px",
            "border-radius": "4px",
            "color": fg,
        }
        self.diag_interp_md.object = f"**{title}**\n\n{body}"

    def _update_diagnostic(self, *_):
        self.diag_plot_pane.object = None
        self.last_diag_fig = None
        self.diag_send_btn.disabled = True
        self.diag_send_status.object = ""

        df_src = self._get_df()
        if df_src is None or df_src.empty:
            self._set_diag_card("alert", "No Data Loaded", "Merge or bridge Alpha Diversity and Metadata tables above first.")
            return

        choice = str(self.diag_select.value or "")
        color_col = self.diag_color_col.value
        backend = "svg" if self.svg_export.value else "canvas"
        samples_idx = [str(i) for i in df_src.index]

        def _make_scatter(x_vals, y_vals, sids, x_label, y_label, title, color_vals=None, diag_line=False, trend_line=False):
            p = figure(
                width=680, height=420, title=title,
                x_axis_label=x_label, y_axis_label=y_label,
                tools="pan,wheel_zoom,box_zoom,reset,save",
                active_scroll=None, output_backend=backend,
            )
            renderers = []
            if color_vals is not None:
                uniq = sorted(set(str(v) for v in color_vals))
                pal = common_plot._palette(max(1, len(uniq)))
                for idx_g, g in enumerate(uniq):
                    mask = [i for i, v in enumerate(color_vals) if str(v) == g]
                    src_g = ColumnDataSource(data=dict(
                        x=[x_vals[i] for i in mask],
                        y=[y_vals[i] for i in mask],
                        sample=[sids[i] for i in mask],
                        group=[g] * len(mask),
                    ))
                    r = p.circle(
                        "x", "y", source=src_g, size=8,
                        fill_color=pal[idx_g % len(pal)], fill_alpha=0.82,
                        line_color="#1e293b", line_width=0.5,
                        legend_label=g[:20],
                    )
                    renderers.append(r)
            else:
                src = ColumnDataSource(data=dict(
                    x=x_vals, y=y_vals, sample=sids, group=["All"] * len(sids),
                ))
                r = p.circle(
                    "x", "y", source=src, size=8,
                    fill_color="#2563eb", fill_alpha=0.82,
                    line_color="#1e293b", line_width=0.5,
                )
                renderers.append(r)

            if diag_line and len(x_vals) > 0:
                hi = float(max(np.max(x_vals), np.max(y_vals)))
                p.line([0.0, hi], [0.0, hi], line_color="#64748b", line_dash="dashed", line_width=1.4, legend_label="Equality (y = x)")
            if trend_line and len(x_vals) >= 3:
                try:
                    slope, intercept, _, _, _ = stats.linregress(x_vals, y_vals)
                    xs_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 50)
                    p.line(xs_line, slope * xs_line + intercept, line_color="#dc2626", line_dash="dashed", line_width=1.6)
                except Exception:
                    pass

            if p.legend:
                p.legend.click_policy = "hide"
                p.add_layout(p.legend[0], "right")

            p.add_tools(HoverTool(
                renderers=renderers,
                tooltips=[("Sample", "@sample"), ("Group", "@group"), (x_label, "@x{0.000}"), (y_label, "@y{0.000}")],
            ))
            return p

        def _get_pair(cx, cy):
            if cx not in df_src.columns or cy not in df_src.columns:
                return None
            xs = pd.to_numeric(df_src[cx], errors="coerce")
            ys = pd.to_numeric(df_src[cy], errors="coerce")
            valid = xs.notna() & ys.notna() & np.isfinite(xs) & np.isfinite(ys)
            sub_idx = np.where(valid.to_numpy())[0]
            if len(sub_idx) < 3:
                return None
            cvals = None
            if color_col and color_col != "None" and color_col in df_src.columns:
                cvals = [str(df_src[color_col].iloc[i]) for i in sub_idx]
            return (
                xs.iloc[sub_idx].to_numpy(dtype=float),
                ys.iloc[sub_idx].to_numpy(dtype=float),
                [samples_idx[i] for i in sub_idx],
                cvals,
            )

        try:
            if choice.startswith("Signal Depth"):
                depth_col = "roi_auc" if "roi_auc" in df_src.columns else "total_auc"
                pair = _get_pair(depth_col, "richness")
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `roi_auc` (or `total_auc`) and `richness` from the Alpha Diversity tab.")
                    return
                xv, yv, sids, cvals = pair
                rho, pval = stats.spearmanr(xv, yv)
                title = f"Diagnostic: ROI Signal Depth vs. Richness (Spearman rho={rho:.2f}, p={pval:.2e})"
                fig = _make_scatter(xv, yv, sids, f"{depth_col} (In-ROI Signal Depth)", "Peak Richness (# peaks)", title, cvals, trend_line=True)
                if abs(rho) > 0.4 and pval < 0.05:
                    self._set_diag_card(
                        "warn",
                        f"Potential In-ROI Signal-Depth Bias (rho = {rho:.2f}, p = {pval:.2e})",
                        f"Using `{depth_col}` (which excludes unresolved dye fronts outside your ROI), samples with stronger in-ROI signal are systematically showing more (or fewer) detected peaks. "
                        "This can make concentrated samples look artificially 'more diverse' if faint peaks cross a fixed prominence cutoff. "
                        "**Recommendation:** Switch Alpha Diversity prominence mode to `snr_adaptive`, check PQN normalization, or cross-check with threshold-free `continuous_shannon`.",
                    )
                else:
                    self._set_diag_card(
                        "ok",
                        f"Healthy: Minimal In-ROI Signal-Depth Bias (rho = {rho:.2f}, p = {pval:.2e})",
                        f"Detected peak count is largely independent of `{depth_col}` (signal inside the ROI). Richness differences between groups are unlikely to be a simple concentration or injection-volume artifact.",
                    )

            elif choice.startswith("ROI Capture"):
                pair = _get_pair("total_auc", "roi_auc")
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `total_auc` and `roi_auc` from the Alpha Diversity tab.")
                    return
                tot, roi_a, sids, cvals = pair
                ratio = np.where(tot > 0, 100.0 * roi_a / tot, np.nan)
                ok_m = np.isfinite(ratio)
                ratio, sids = ratio[ok_m], [sids[i] for i in np.where(ok_m)[0]]
                cvals = [cvals[i] for i in np.where(ok_m)[0]] if cvals is not None else None
                order = np.argsort(ratio)
                ratio_s = ratio[order]
                sids_s = [sids[i] for i in order]
                cvals_s = [cvals[i] for i in order] if cvals is not None else None
                x_ord = np.arange(1, len(ratio_s) + 1, dtype=float)
                med = float(np.median(ratio_s))
                iqr = float(np.percentile(ratio_s, 75) - np.percentile(ratio_s, 25))
                low_outliers = int(np.sum(ratio_s < max(5.0, med - 2.0 * max(iqr, 5.0))))
                title = f"Diagnostic: ROI Capture Ratio (Median = {med:.1f}%)"
                fig = _make_scatter(x_ord, ratio_s, sids_s, "Samples (sorted lowest to highest)", "ROI AUC / Total AUC (%)", title, cvals_s)
                fig.line([1, len(ratio_s)], [med, med], line_color="#16a34a", line_dash="dashed", line_width=1.5)
                if low_outliers > 0:
                    self._set_diag_card(
                        "warn",
                        f"ROI Capture Outliers Detected (Median = {med:.1f}%, {low_outliers} unusually low samples)",
                        "Note: If your runs contain a large unresolved dye front ahead of the ROI, a low overall median (e.g., 20-50%) is completely normal—what matters most is **consistency across samples**. "
                        f"Here, {low_outliers} sample(s) sit far below the cohort median, which can indicate a failed injection, extreme dye-front spike, or alignment shift pushing peaks outside the ROI. Hover over the leftmost points to inspect them.",
                    )
                else:
                    self._set_diag_card(
                        "ok",
                        f"Consistent ROI Capture Across Cohort (Median = {med:.1f}%, IQR = {iqr:.1f}%)",
                        "Even if an unresolved dye front sits ahead of your ROI, the fraction of signal captured inside the ROI is consistent across samples with no extreme drop-out outliers.",
                    )

            elif choice.startswith("Dominance Skew"):
                pair = _get_pair("richness", "hill_q1")
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `richness` and `hill_q1` from the Alpha Diversity tab.")
                    return
                xv, yv, sids, cvals = pair
                even_ratio = np.where(xv > 0, yv / xv, np.nan)
                med_r = float(np.nanmedian(even_ratio))
                title = f"Diagnostic: Effective Diversity (Hill q1) vs. Peak Count (Median ratio = {med_r:.2f})"
                fig = _make_scatter(xv, yv, sids, "Peak Count (Richness, Hill q=0)", "Effective Diversity (Hill q=1 = exp(Shannon))", title, cvals, diag_line=True)
                if med_r < 0.35:
                    self._set_diag_card(
                        "insight",
                        f"Strong Single-Peak Dominance (Median Hill q1 / Richness = {med_r:.2f})",
                        "Samples have many detectable peaks, yet their effective diversity is much smaller than the peak count (points lie far below the dashed equality line). "
                        "This is classic for glycogen-enriched or single-component-dominated traces where 1-2 massive peaks account for most of the area. "
                        "**How to look at this dataset:** Standard raw-area Shannon/Simpson will mostly reflect that dominant peak. Compare with the **Square-Root (Hellinger)** abundance transform in Alpha Diversity to see whether minor peaks carry a different biological signal.",
                    )
                else:
                    self._set_diag_card(
                        "ok",
                        f"Balanced Peak Abundances (Median Hill q1 / Richness = {med_r:.2f})",
                        "Peak areas are reasonably distributed across detected peaks rather than completely dominated by a single massive feature. Standard raw-area Shannon and Hill numbers are well-behaved here.",
                    )

            elif choice.startswith("Peak vs. Continuous"):
                c_col = "continuous_shannon" if "continuous_shannon" in df_src.columns else "continuous_hill_q1"
                pair = _get_pair("shannon", c_col)
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `shannon` and `continuous_shannon` from the Alpha Diversity tab.")
                    return
                xv, yv, sids, cvals = pair
                rho, pval = stats.spearmanr(xv, yv)
                title = f"Diagnostic: Peak vs. Continuous Diversity (Spearman rho={rho:.2f}, p={pval:.2e})"
                fig = _make_scatter(xv, yv, sids, "Peak-Based Shannon Entropy", f"Threshold-Free {c_col}", title, cvals, trend_line=True)
                if rho >= 0.6 and pval < 0.05:
                    self._set_diag_card(
                        "ok",
                        f"Strong Concordance (rho = {rho:.2f}, p = {pval:.2e})",
                        "Peak-based Shannon diversity agrees strongly with threshold-free continuous spectral entropy. "
                        "This is reassuring: your diversity conclusions are robust and not an artifact of the peak-finding prominence threshold.",
                    )
                else:
                    self._set_diag_card(
                        "insight",
                        f"Peak and Continuous Diversity Capture Different Signals (rho = {rho:.2f}, p = {pval:.2e})",
                        "Peak-based and threshold-free continuous diversity do not track closely. "
                        "In CE data, this commonly happens when broad unresolved humps (such as polymeric/glycogen envelopes) carry lots of fluorescence that discrete peak-calling misses or splits inconsistently. "
                        "**How to look at this dataset:** Treat `shannon` (discrete resolved peaks) and `continuous_shannon` (full envelope including unresolved humps) as complementary readouts rather than interchangeable.",
                    )

            elif choice.startswith("Diversity Structure: Richness vs. Shannon"):
                pair = _get_pair("richness", "shannon")
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `richness` and `shannon` from the Alpha Diversity tab.")
                    return
                xv, yv, sids, cvals = pair
                rho, pval = stats.spearmanr(xv, yv)
                title = f"Diversity Structure: Richness vs. Shannon (Spearman rho={rho:.2f}, p={pval:.2e})"
                fig = _make_scatter(xv, yv, sids, "Peak Richness (Hill q=0)", "Shannon Entropy (H')", title, cvals, trend_line=True)
                if rho >= 0.70 and pval < 0.05:
                    self._set_diag_card(
                        "insight",
                        f"Richness-Driven Diversity (rho = {rho:.2f}, p = {pval:.2e})",
                        "Shannon diversity is very strongly correlated with raw peak count. "
                        "**What this means for your dataset:** Differences in Shannon diversity across groups are primarily driven by gaining or losing distinct peaks, rather than by rebalancing the proportions of the same set of peaks. You can simplify reporting by highlighting one primary metric (e.g., `richness` or `hill_q1`) instead of treating both as independent discoveries.",
                    )
                elif rho >= 0.35 and pval < 0.05:
                    self._set_diag_card(
                        "insight",
                        f"Mixed Richness + Evenness Signal (rho = {rho:.2f}, p = {pval:.2e})",
                        "Shannon tracks peak count moderately, but samples with similar peak counts still spread noticeably along the y-axis. "
                        "**What this means:** Both the *number* of peaks and their *relative balance* are shifting across samples. Check `pielou_evenness` alongside `richness` to separate those two effects.",
                    )
                else:
                    self._set_diag_card(
                        "insight",
                        f"Evenness-Driven / Decoupled Diversity (rho = {rho:.2f}, p = {pval:.2e})",
                        "Peak count and Shannon entropy are largely decoupled. Two samples with the exact same number of peaks can have very different Shannon diversity depending on how dominant the top peak is. "
                        "**What this means:** Reporting `richness` alone would miss the main story—focus on `shannon`/`hill_q1` and `pielou_evenness`.",
                    )

            elif choice.startswith("Diversity Structure: Rare vs. Dominant"):
                pair = _get_pair("hill_q1", "hill_q2")
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `hill_q1` and `hill_q2` from the Alpha Diversity tab.")
                    return
                xv, yv, sids, cvals = pair
                rho, pval = stats.spearmanr(xv, yv)
                title = f"Diversity Structure: Hill q=1 (Shannon) vs. Hill q=2 (Simpson) (rho={rho:.2f})"
                fig = _make_scatter(xv, yv, sids, "Hill q=1 (exp(Shannon) — sensitive to moderate/minor peaks)", "Hill q=2 (1/Simpson — sensitive to dominant peaks)", title, cvals, diag_line=True, trend_line=True)
                if rho >= 0.90 and pval < 0.05:
                    self._set_diag_card(
                        "insight",
                        f"Consistent Diversity Across Rare & Dominant Peaks (rho = {rho:.2f}, p = {pval:.2e})",
                        "Hill q=1 (Shannon) and Hill q=2 (Simpson) are nearly redundant in this dataset. "
                        "**What this means:** The diversity ranking of your samples is stable whether you emphasize dominant peaks or include minor peaks. You only need to report one of them (typically `hill_q1` or `shannon`) to avoid redundant statistical tests.",
                    )
                else:
                    self._set_diag_card(
                        "insight",
                        f"Minor Peaks Tell a Distinct Story from Dominant Peaks (rho = {rho:.2f}, p = {pval:.2e})",
                        "Hill q=1 and Hill q=2 diverge meaningfully across samples (points falling far below the dashed line have a rich tail of minor peaks sitting next to 1-2 dominant peaks). "
                        "**What this means:** Reporting both `hill_q1` and `hill_q2` is genuinely informative here—one tracks the broad minor-peak tail while the other tracks the dominant major-peak core.",
                    )

            elif choice.startswith("Diversity Structure: Entropy vs. Chemical Spread"):
                c_col = "continuous_shannon" if "continuous_shannon" in df_src.columns else "shannon"
                r_col = "rao_q" if "rao_q" in df_src.columns else "rao_quadratic_entropy"
                pair = _get_pair(c_col, r_col)
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `continuous_shannon` and `rao_q` from the Alpha Diversity tab.")
                    return
                xv, yv, sids, cvals = pair
                rho, pval = stats.spearmanr(xv, yv)
                title = f"Diversity Structure: Entropy vs. Migration Spread (Rao's Q) (rho={rho:.2f})"
                fig = _make_scatter(xv, yv, sids, f"Spectral Entropy ({c_col})", f"Rao's Quadratic Entropy ({r_col})", title, cvals, trend_line=True)
                if rho >= 0.70 and pval < 0.05:
                    self._set_diag_card(
                        "insight",
                        f"Higher Diversity Means Broader Migration-Time Spread (rho = {rho:.2f}, p = {pval:.2e})",
                        "Entropy and Rao's Q move together tightly. "
                        "**What this means:** When a sample is more diverse, its signal is genuinely spreading across a wider range of electrophoretic mobilities (sizes/charges), not just splitting into tightly clustered isomers.",
                    )
                else:
                    self._set_diag_card(
                        "insight",
                        f"Clustered Isomers vs. Broad Chemical Span (rho = {rho:.2f}, p = {pval:.2e})",
                        "Spectral entropy and Rao's Quadratic Entropy are not tightly locked together. "
                        "**What this means:** Some samples achieve high entropy via many closely spaced peaks in one narrow migration band (high entropy, lower Rao's Q), whereas others have fewer peaks spread far apart across the trace (lower entropy, higher Rao's Q). Both metrics capture distinct structural biology.",
                    )

            elif choice.startswith("Diversity Structure: Evenness vs. Richness"):
                pair = _get_pair("richness", "pielou_evenness")
                if pair is None:
                    self._set_diag_card("alert", "Missing Columns", "Requires `richness` and `pielou_evenness` from the Alpha Diversity tab.")
                    return
                xv, yv, sids, cvals = pair
                rho, pval = stats.spearmanr(xv, yv)
                title = f"Diversity Structure: Evenness vs. Richness (Spearman rho={rho:.2f}, p={pval:.2e})"
                fig = _make_scatter(xv, yv, sids, "Peak Richness (# peaks)", "Pielou Evenness (J = H' / ln(S))", title, cvals, trend_line=True)
                if rho <= -0.35 and pval < 0.05:
                    self._set_diag_card(
                        "insight",
                        f"Long-Tail Pattern: More Peaks = Lower Evenness (rho = {rho:.2f}, p = {pval:.2e})",
                        "Samples with more detected peaks tend to be *less* even. "
                        "**What this means:** Extra peaks in rich samples are mostly low-abundance minor features added alongside a persistent dominant peak, pulling Pielou evenness down as peak count rises.",
                    )
                elif rho >= 0.35 and pval < 0.05:
                    self._set_diag_card(
                        "insight",
                        f"Balanced Expansion: More Peaks = Higher Evenness (rho = {rho:.2f}, p = {pval:.2e})",
                        "Samples with more peaks also distribute their signal more evenly across those peaks. "
                        "**What this means:** Consistent with a dominant polymer/precursor breaking down into multiple comparable-sized products—richness and evenness reinforce each other.",
                    )
                else:
                    self._set_diag_card(
                        "insight",
                        f"Independent Richness and Evenness (rho = {rho:.2f}, p = {pval:.2e})",
                        "Peak count and peak balance vary independently across your cohort. "
                        "**What this means:** These are two orthogonal axes of sample complexity—it is worth inspecting both separately in group comparisons and time-series plots.",
                    )

            else:  # Run-Order / Instrument Drift Check
                x_choice = self.diag_order_col.value
                x_col = None
                if x_choice and x_choice != "Auto" and x_choice in df_src.columns:
                    x_col = x_choice
                else:
                    import re as _re
                    for c in df_src.columns:
                        if _re.search(r"order|run|seq|inject|batch|plate|time", str(c), _re.I):
                            s_try = pd.to_numeric(df_src[c], errors="coerce")
                            if s_try.notna().sum() >= 3:
                                x_col = c
                                break
                y_col = "roi_auc" if "roi_auc" in df_src.columns else ("total_auc" if "total_auc" in df_src.columns else "shannon")
                if x_col is None or y_col not in df_src.columns:
                    self._set_diag_card(
                        "info",
                        "Select a Run-Order Column",
                        "No numeric run-order/batch/time column was auto-detected. Pick a numeric column from **Run-order / Drift X col** above (e.g., injection order or batch number) and click Generate again.",
                    )
                    return
                pair = _get_pair(x_col, y_col)
                if pair is None:
                    self._set_diag_card("alert", "Insufficient Numeric Data", f"Could not find >=3 finite pairs for `{x_col}` vs `{y_col}`.")
                    return
                xv, yv, sids, cvals = pair
                rho, pval = stats.spearmanr(xv, yv)
                title = f"Diagnostic: Run-Order Drift ({y_col} vs. {x_col}, rho={rho:.2f}, p={pval:.2e})"
                fig = _make_scatter(xv, yv, sids, x_col, y_col, title, cvals, trend_line=True)
                if abs(rho) > 0.35 and pval < 0.05:
                    self._set_diag_card(
                        "warn",
                        f"Instrument / Run-Order Drift Detected (rho = {rho:.2f}, p = {pval:.2e})",
                        f"`{y_col}` systematically trends across `{x_col}`. In capillary electrophoresis, this often reflects capillary coating wear, buffer depletion, laser drift, or sample evaporation over long batches. "
                        "**Recommendation:** Verify that PQN normalization and COW alignment were applied to the full dataset, and check whether your biological groups were randomized across run order.",
                    )
                else:
                    self._set_diag_card(
                        "ok",
                        f"Stable Across Run Order (rho = {rho:.2f}, p = {pval:.2e})",
                        f"No systematic drift was detected in `{y_col}` across `{x_col}`. Instrument performance appears consistent over the run.",
                    )

            self.last_diag_fig = fig
            self.last_diag_title = title
            self.diag_plot_pane.object = fig
            self.diag_send_btn.disabled = False
        except Exception as e:
            self._set_diag_card("alert", "Diagnostic Failed", f"Error generating diagnostic plot: {e}")

    def _on_send_diag_to_html(self, _=None):
        if self.last_diag_fig is None:
            return
        import re
        safe_t = re.sub(r"[^a-zA-Z0-9_]", "_", str(self.diag_select.value or "diagnostic"))[:40]
        cap = self.diag_caption.value.strip() if self.diag_caption.value else ""
        if not cap and self.diag_interp_md.object:
            cap = self.diag_interp_md.object.replace("\n\n", " — ")
        entry = {
            "id": f"misc_diag_{safe_t}",
            "type": "misc_diagnostic",
            "category": "Miscellaneous",
            "title": self.last_diag_title or "Dataset Quality Diagnostic",
            "figure": self.last_diag_fig,
            "caption": cap,
        }
        self._send_plot_to_html(entry, self.diag_send_status)

def build_misc_section():

    ctrl = MiscController()
    return ctrl.section, ctrl
