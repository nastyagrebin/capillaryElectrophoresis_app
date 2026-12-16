# app/common_plot.py
from __future__ import annotations
import io
import math
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
matplotlib.rcParams["svg.fonttype"] = "none"
import bokeh.plotting
from bokeh.palettes import Category10, Turbo256
import panel as pn

# scrollable legend logic removed for simpler approach

import param

class TitledPlotPane(pn.viewable.Viewer):
    object = param.Parameter(default=None)
    sizing_mode = param.String(default="stretch_width")
    
    def __init__(self, object=None, default_title="Plot", **params):
        super().__init__(object=object, **params)
        self.title_input = pn.widgets.TextInput(name="Plot Title", value=default_title, sizing_mode="stretch_width")
        self.bokeh_pane = pn.pane.Bokeh(object=None)
        self.mpl_pane = pn.pane.Matplotlib(object=None, tight=True, dpi=115, sizing_mode="stretch_width")
        self.mpl_export_fmt = pn.widgets.RadioButtonGroup(
            name="Format", options=["png", "svg"], value="png", button_type="default", width=110, align="end"
        )
        self.mpl_download_btn = pn.widgets.FileDownload(
            label="Download Plot",
            filename=f"{default_title.replace(' ', '_')}.png",
            button_type="primary",
            embed=False,
            auto=False,
            callback=self._mpl_download_bytes,
            align="end",
            width=135,
        )
        self._mpl_export_row = pn.Row(self.mpl_export_fmt, self.mpl_download_btn, visible=False, align="end")
        self._header_row = pn.Row(self.title_input, self._mpl_export_row, sizing_mode="stretch_width")
        self._plot_holder = pn.Column(sizing_mode=self.sizing_mode)
        self._layout = pn.Column(self._header_row, self._plot_holder, sizing_mode=self.sizing_mode)
        self.title_input.param.watch(self._update_title, "value")
        self.mpl_export_fmt.param.watch(self._sync_mpl_filename, "value")
        if self.object is not None:
            self._update_object()

    def __panel__(self):
        return self._layout

    def select(self, selector=None):
        return self._layout.select(selector)

    @staticmethod
    def _is_mpl_figure(obj) -> bool:
        if obj is None:
            return False
        try:
            from matplotlib.figure import Figure as MplFigure
            return isinstance(obj, MplFigure)
        except Exception:
            return False

    def _sync_mpl_filename(self, *_):
        fmt = str(self.mpl_export_fmt.value or "png").lower()
        t_str = (self.title_input.value or "plot").strip()
        clean = "".join(c if (c.isalnum() or c in "-_") else "_" for c in t_str)
        prefix = getattr(self, "_export_prefix", "")
        fname = f"{prefix}_{clean}.{fmt}" if (prefix and not clean.startswith(prefix + "_")) else f"{clean}.{fmt}"
        self.mpl_download_btn.filename = fname

    def _mpl_download_bytes(self):
        if not self._is_mpl_figure(self.object):
            return io.BytesIO(b"")
        fmt = str(self.mpl_export_fmt.value or "png").lower()
        bio = io.BytesIO()
        if fmt == "svg":
            self.object.savefig(bio, format="svg", bbox_inches="tight", facecolor="white")
        else:
            self.object.savefig(bio, format="png", dpi=300, bbox_inches="tight", facecolor="white")
        bio.seek(0)
        return bio

    @param.depends("object", watch=True)
    def _update_object(self):
        if self.object is None:
            self._mpl_export_row.visible = False
            self._plot_holder.objects = []
            self.bokeh_pane = pn.pane.Bokeh(object=None)
            self.mpl_pane = pn.pane.Matplotlib(object=None, tight=True, dpi=115, sizing_mode="stretch_width")
            return

        if self._is_mpl_figure(self.object):
            # Create a fresh Matplotlib pane inside _plot_holder without mutating any detached Bokeh pane
            # (prevents Bokeh 3.1 DeserializationError on stale model references)
            self.mpl_pane = pn.pane.Matplotlib(object=self.object, tight=True, dpi=115, sizing_mode="stretch_width")
            self._mpl_export_row.visible = True
            self._plot_holder.objects = [self.mpl_pane]
            if self.object.axes:
                cur_t = self.object.axes[0].get_title()
                if cur_t and not getattr(self, "_user_edited", False):
                    self._updating_from_object = True
                    try:
                        self.title_input.value = cur_t
                    finally:
                        self._updating_from_object = False
            self._update_title()
            self._sync_mpl_filename()
            return

        self._mpl_export_row.visible = False
        self.bokeh_pane = pn.pane.Bokeh(object=self.object, sizing_mode=self.sizing_mode)
        self._plot_holder.objects = [self.bokeh_pane]
        title = getattr(self.object, "title", None)
        if title and hasattr(title, "text"):
            if not getattr(self, "_user_edited", False):
                self._updating_from_object = True
                try:
                    self.title_input.value = title.text
                finally:
                    self._updating_from_object = False
        self._update_title()

    def _update_title(self, event=None):
        if event is not None and not getattr(self, "_updating_from_object", False):
            self._user_edited = True
        if self._is_mpl_figure(self.object):
            if self.object.axes:
                self.object.axes[0].set_title(
                    self.title_input.value,
                    fontsize=11, fontweight="bold", fontfamily="Helvetica", color="#333333"
                )
                self.mpl_pane.param.trigger("object")
            self._sync_mpl_filename()
            return
        fig = self.bokeh_pane.object
        if fig and getattr(fig, "title", None) and hasattr(fig.title, "text"):
            fig.title.text = self.title_input.value
            
            # Sync the SaveTool filename with the current title
            if hasattr(fig, "tools"):
                for t in fig.tools:
                    if type(t).__name__ == "SaveTool":
                        t_str = self.title_input.value or "plot"
                        t.filename = t_str.replace(' ', '_').replace('/', '_')

def apply_export_prefix_to_pane(pane_obj, prefix: str, old_prefix: str = ""):
    if pane_obj is None: return
    if hasattr(pane_obj, "objects"):
        for child in pane_obj.objects:
            apply_export_prefix_to_pane(child, prefix, old_prefix)
    
    if isinstance(pane_obj, TitledPlotPane):
        pane_obj._export_prefix = prefix
        if hasattr(pane_obj, "_sync_mpl_filename"):
            pane_obj._sync_mpl_filename()
        fig = getattr(pane_obj.bokeh_pane, "object", None)
        if fig and hasattr(fig, "tools"):
            for t in fig.tools:
                if type(t).__name__ == "SaveTool":
                    t_str = pane_obj.title_input.value or "plot"
                    clean_str = t_str.replace(' ', '_').replace('/', '_')
                    t.filename = f"{prefix}_{clean_str}" if prefix else clean_str
    elif isinstance(pane_obj, pn.widgets.FileDownload):
        if getattr(pane_obj, "_manually_prefixed", False):
            return
        if not hasattr(pane_obj, "_base_filename"):
            pane_obj._base_filename = pane_obj.filename or "export"
        pane_obj.filename = f"{prefix}_{pane_obj._base_filename}"
    elif isinstance(pane_obj, pn.widgets.TextInput) and "pattern" not in (pane_obj.name or "").lower() and any(x in (pane_obj.name or "").lower() for x in ["filename", "csv", "zip"]):
        val = pane_obj.value
        if old_prefix and val.startswith(f"{old_prefix}_"):
            pane_obj.value = f"{prefix}_{val[len(old_prefix)+1:]}"
        elif not val.startswith(f"{prefix}_"):
            pane_obj.value = f"{prefix}_{val}"
    elif hasattr(pane_obj, "object") and pane_obj.object is not None:
        fig = pane_obj.object
        if hasattr(fig, "tools"):
            for t in fig.tools:
                if type(t).__name__ == "SaveTool":
                    title = getattr(fig, "title", None)
                    t_str = title.text if title and hasattr(title, "text") else "plot"
                    if not t_str.startswith(prefix + "_"):
                        t.filename = f"{prefix}_{t_str.replace(' ', '_').replace('/', '_')}"
import colorcet as cc
import cmcrameri.cm as cmc
import bokeh.palettes as bp

CURRENT_PALETTE_NAME = "glasbey"

def get_available_palettes() -> Dict[str, str]:
    # Hardcode some well-known divergent maps in cmcrameri
    divergent_bases = {"broc", "cork", "vik", "lisbon", "tofino", "berlin", "roma", "bam", "vanimo"}
    
    palettes = {}
    
    # 1. Add colorcet glasbey maps
    palettes["glasbey (Categorical)"] = "glasbey"
    palettes["glasbey_cool (Categorical)"] = "glasbey_cool"
    palettes["glasbey_warm (Categorical)"] = "glasbey_warm"

    # 2. Add Bokeh default categorical maps
    palettes["Bokeh (Categorical)"] = "Bokeh"
    palettes["Category10 (Bokeh Default, Categorical)"] = "Category10"
    palettes["Category20 (Categorical)"] = "Category20"
    
    # 3. Add cmcrameri maps (only continuous and divergent, no categorical)
    for name in dir(cmc):
        if name.startswith("_") or name.endswith("_r") or name.endswith("S"):
            continue
            
        base = name
        is_divergent = base in divergent_bases
        
        type_str = "Continuous"
        div_str = ", Divergent" if is_divergent else ""
        
        display_name = f"{name} ({type_str}{div_str})"
        palettes[display_name] = name
        
    # Sort the dictionary by display name
    return {k: palettes[k] for k in sorted(palettes.keys())}

def _palette(n: int, force_name: str = None):
    # Try to find the palette in cmcrameri first
    palette_data = None
    target_name = force_name or CURRENT_PALETTE_NAME
    
    if hasattr(cmc, target_name):
        cmap = getattr(cmc, target_name)
        import matplotlib.colors as mcolors
        import numpy as np
        
        # Categorical: use explicit distinct colors
        if target_name.endswith("S") and hasattr(cmap, "colors"):
            palette_data = [mcolors.to_hex(c) for c in cmap.colors]
        else:
            # Continuous: sample exactly n colors across the gradient
            if n == 1:
                return [mcolors.to_hex(cmap(0.5))]
            return [mcolors.to_hex(cmap(i)) for i in np.linspace(0, 1, max(n, 2))]
            
    elif hasattr(cc, target_name):
        palette_data = getattr(cc, target_name)

    elif hasattr(bp, target_name):
        b_pal = getattr(bp, target_name)
        if isinstance(b_pal, dict):
            max_len = max(b_pal.keys())
            if n in b_pal:
                palette_data = list(b_pal[n])
            elif n <= max_len and n >= min(b_pal.keys()):
                palette_data = list(b_pal[n])
            else:
                palette_data = list(b_pal[max_len])
        elif isinstance(b_pal, (list, tuple)):
            palette_data = list(b_pal)
        
    if palette_data is None:
        # Fallback to Category10 / Turbo256
        if n <= 10:
            palette_data = list(Category10[10])
        else:
            idxs = np.linspace(0, 255, num=n, dtype=int)
            return [Turbo256[i] for i in idxs]

    # For categorical maps, cycle if we have more samples than distinct colors
    return [palette_data[i % len(palette_data)] for i in range(n)]

def is_categorical(name: str = None) -> bool:
    name = name or CURRENT_PALETTE_NAME
    return (
        name.startswith("glasbey")
        or name.startswith("Category")
        or name == "Bokeh"
        or name.endswith("S")
    )

def is_divergent(name: str = None) -> bool:
    name = name or CURRENT_PALETTE_NAME
    divergent_bases = {"broc", "cork", "vik", "lisbon", "tofino", "berlin", "roma", "bam", "vanimo"}
    return name in divergent_bases

def get_continuous_palette(n: int = 256) -> List[str]:
    if is_categorical():
        return _palette(n, force_name="lajolla")
    return _palette(n)

def get_divergent_palette(n: int = 256) -> List[str]:
    if not is_divergent():
        return _palette(n, force_name="vik")
    return _palette(n)

def _extract_t_y(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Extract x/time and y/intensity arrays safely from any dataframe."""
    cols_map = {str(c).lower().strip(): c for c in df.columns}

    # Extract x
    if "time" in cols_map:
        t = df[cols_map["time"]].to_numpy()
    elif "pseudotime" in cols_map:
        t = df[cols_map["pseudotime"]].to_numpy()
    elif len(df.columns) >= 2:
        t = df.iloc[:, 0].to_numpy()
    else:
        t = df.index.to_numpy()

    # Extract y
    if "intensity" in cols_map:
        y = df[cols_map["intensity"]].to_numpy()
    elif "fluorescence" in cols_map:
        y = df[cols_map["fluorescence"]].to_numpy()
    elif len(df.columns) >= 2:
        y = df.iloc[:, 1].to_numpy()
    else:
        y = df.iloc[:, 0].to_numpy()

    return np.asarray(t, dtype=float), np.asarray(y, dtype=float)

def plot_multi_mpl(
    samples_to_df: Dict[str, pd.DataFrame],
    title: str,
    *,
    xlab: str = "time (min)",
    ylab: str = "fluorescence (raw)",
    offset: float = 0.0,
    asinh: bool = False,
    line_width: float = 1.2,
    x_range: Tuple[float, float] | None = None,
):
    """Fast Matplotlib multi-trace electropherogram plot for >10 samples, preserving Bokeh styling conventions."""
    from matplotlib.figure import Figure

    n_samples = len(samples_to_df)
    colors = _palette(max(1, n_samples))
    show_legend = (n_samples <= 36)
    ncols = 6
    legend_rows = math.ceil(n_samples / ncols) if (show_legend and n_samples > 0) else 0
    fig_h = 4.6 + legend_rows * 0.28

    fig = Figure(figsize=(10.5, fig_h), dpi=115)
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")

    lw = float(line_width) * 0.7  # 30% thinner lines for crisp overlapping traces
    for i, (sample, df) in enumerate(samples_to_df.items()):
        t, y = _extract_t_y(df)
        if asinh:
            y = np.arcsinh(y)
        y = y - i * offset
        lbl = str(sample)[:12] if show_legend else None
        ax.plot(t, y, color=colors[i % len(colors)], linewidth=lw, alpha=0.85, label=lbl)

    if x_range is not None:
        ax.set_xlim(x_range[0], x_range[1])

    ax.set_title(title, fontsize=11, fontweight="bold", fontfamily="Helvetica", color="#333333")
    ax.set_xlabel(xlab, fontsize=10, fontstyle="italic", fontfamily="Helvetica", color="#333333")
    ax.set_ylabel(ylab, fontsize=10, fontstyle="italic", fontfamily="Helvetica", color="#333333")
    ax.grid(False)
    ax.tick_params(labelsize=9, colors="#333333")
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily("Helvetica")
    for spine in ax.spines.values():
        spine.set_color("#cccccc")
        spine.set_linewidth(0.8)

    if show_legend and n_samples > 0:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=ncols,
            frameon=False,
            prop={"family": "Helvetica", "size": 8},
        )
    elif n_samples > 36:
        ax.text(
            0.99, 0.98, f"Showing {n_samples} traces (legend omitted for clarity)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, fontfamily="Helvetica", color="#64748b", style="italic",
        )
    return fig


def make_preview_plot(samples_to_df: Dict[str, pd.DataFrame], *, minutes: bool, offset: float, title: str, asinh: bool = False, force_bokeh: bool = False):
    n_samples = len(samples_to_df)
    xlab = "time (min)" if minutes else "time (s)"
    ylab = "fluorescence (asinh)" if asinh else "fluorescence (raw)"
    if n_samples > 10 and not force_bokeh:
        return plot_multi_mpl(samples_to_df, title=title, xlab=xlab, ylab=ylab, offset=offset, asinh=asinh, line_width=1.4)

    ncols = 6
    # 500px for the chart + 30px per legend row below it
    legend_rows = math.ceil(n_samples / ncols) if n_samples > 0 else 1
    total_height = 500 + legend_rows * 30
    
    colors = _palette(n_samples)
    p = bokeh.plotting.figure(
        title=title,
        height=total_height,
        sizing_mode="stretch_width",
        x_axis_label=xlab,
        y_axis_label=ylab,
        tools="pan,wheel_zoom,box_zoom,reset,save,hover",
    )
    
    for i, (sample, df) in enumerate(samples_to_df.items()):
        t, y = _extract_t_y(df)
        if asinh:
            y = np.arcsinh(y)
        y = y - i * offset
        p.line(x=t, y=y, color=colors[i % len(colors)], line_width=2, legend_label=str(sample)[:12])
    
    if p.legend:
        leg = p.legend[0]
        p.add_layout(leg, "below")
        leg.orientation = "horizontal"
        leg.location = "top_left"
        leg.click_policy = "hide"
        leg.label_text_font_size = "9pt"
        leg.ncols = ncols

    p.xgrid.grid_line_color = None
    p.ygrid.grid_line_color = None
    return p

def plot_multi(samples_to_df: Dict[str, pd.DataFrame], title: str, *, xlab="time", ylab=None, offset=0.0, asinh=False, line_width=1, minutes=True, force_bokeh: bool = False):
    n_samples = len(samples_to_df)
    if ylab is None:
        ylab = "fluorescence (asinh)" if asinh else "fluorescence (raw)"
    
    if xlab == "time":
        xlab = "time (min)" if minutes else "time (s)"

    if n_samples > 10 and not force_bokeh:
        return plot_multi_mpl(samples_to_df, title=title, xlab=xlab, ylab=ylab, offset=offset, asinh=asinh, line_width=max(1.0, float(line_width)))

    ncols = 6
    # 500px for the chart + 30px per legend row below it
    legend_rows = math.ceil(n_samples / ncols) if n_samples > 0 else 1
    total_height = 500 + legend_rows * 30

    colors = _palette(n_samples)
    p = bokeh.plotting.figure(
        title=title,
        height=total_height,
        sizing_mode="stretch_width",
        x_axis_label=xlab, y_axis_label=ylab,
        tools="pan,wheel_zoom,box_zoom,reset,save,hover",
    )
    for i, (sample, df) in enumerate(samples_to_df.items()):
        t, y = _extract_t_y(df)
        if asinh:
            y = np.arcsinh(y)
        y = y - i * offset
        p.line(t, y, color=colors[i % len(colors)], line_width=line_width, legend_label=str(sample)[:12])
    
    if p.legend:
        leg = p.legend[0]
        p.add_layout(leg, "below")
        leg.orientation = "horizontal"
        leg.location = "top_left"
        leg.click_policy = "hide"
        leg.label_text_font_size = "9pt"
        leg.ncols = ncols

    p.xgrid.grid_line_color = None
    p.ygrid.grid_line_color = None
    return p
