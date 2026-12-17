# ============================
# FILE: app/diversity_utils.py
# ============================
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import io
import math
import numpy as np
import pandas as pd
import panel as pn

OK = "OK:"; WARN = "Warning:"
def ok(m): return f"{OK} {m}"
def warn(m): return f"{WARN} {m}"

# UI needs Tabulator
pn.extension('tabulator')
from common_plot import TitledPlotPane


# ============================== Data structures ==================================

@dataclass(frozen=True)
class Peak:
    index: int
    x: float
    height: float
    prominence: float
    left_base: int
    right_base: int
    area: float
    left_base_t: float = 0.0
    right_base_t: float = 0.0


# ============================== Utilities ========================================

def _validate_xy(x: np.ndarray, y: np.ndarray, *, require_unit_interval: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D arrays.")
    if x.size != y.size:
        raise ValueError("x and y must be the same length.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must be finite.")
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing.")
    return x.astype(float, copy=False), y.astype(float, copy=False)

def _skim_area(x: np.ndarray, y: np.ndarray, i0: int, i1: int) -> float:
    if i1 <= i0:
        return 0.0
    total_area = float(np.trapz(y[i0:i1 + 1], x[i0:i1 + 1]))
    base_area = 0.5 * (y[i0] + y[i1]) * (x[i1] - x[i0])
    return max(0.0, total_area - base_area)

def compute_total_auc(
    x: np.ndarray,
    y: np.ndarray,
    roi: Tuple[float, float] = (0.0, 1.0),
) -> float:
    """
    Total area under the curve over the ROI (pseudotime).
    """
    x, y = _validate_xy(x, y, require_unit_interval=True)
    lo, hi = max(0.0, float(roi[0])), min(1.0, float(roi[1]))
    if hi <= lo:
        return 0.0
    m = (x >= lo) & (x <= hi)
    if not np.any(m):
        return 0.0
    return float(np.trapz(y[m], x[m]))


# ============================== Peak finding =====================================

def find_electropherogram_peaks(
    x: np.ndarray,
    y: np.ndarray,
    prominence: float,
    *,
    prominence_mode: Literal["absolute", "relative"] = "absolute",
    distance: Optional[int] = None,
    width: Optional[int] = None,
    rel_height: float = 0.5,
    roi: Tuple[float, float] = (0.0, 1.0),
    edge_smooth_window: int = 11,
) -> List[Peak]:
    x, y = _validate_xy(x, y, require_unit_interval=True)

    lo, hi = max(0.0, float(roi[0])), min(1.0, float(roi[1]))
    if hi <= lo:
        return []
        
    if y.size < 3:
        return []

    prom_thresh = float(prominence)
    if prominence_mode == "relative":
        scale = float(np.ptp(y)) or 1.0
        prom_thresh = max(0.0, prom_thresh * scale)
    elif prominence_mode == "snr_adaptive":
        import CEtools as cet
        sigma_n = cet.estimate_noise_sigma(y)
        prom_thresh = max(1e-9, prom_thresh * sigma_n)
    else:
        prom_thresh = max(0.0, prom_thresh)

    try:
        from scipy.signal import find_peaks as sp_find_peaks, peak_prominences, savgol_filter  # type: ignore

        if edge_smooth_window is not None and edge_smooth_window >= 3:
            w = max(3, int(edge_smooth_window))
            if w % 2 == 0:
                w += 1
            if y.size >= w:
                y_edges = savgol_filter(y, window_length=w, polyorder=2)
            else:
                y_edges = y
        else:
            y_edges = y

        peak_idx, props = sp_find_peaks(
            y_edges,
            distance=distance,
            prominence=prom_thresh if prom_thresh > 0 else None,
            width=width,
        )
        if peak_idx.size == 0:
            return []

        if "prominences" not in props:
            prominences, left_bases, right_bases = peak_prominences(y_edges, peak_idx)
        else:
            prominences = props["prominences"]
            left_bases = props["left_bases"]
            right_bases = props["right_bases"]

        def get_valley(idx1: int, idx2: int) -> int:
            if idx1 >= idx2: return idx1
            return idx1 + int(np.argmin(y_edges[idx1:idx2+1]))

        peaks: List[Peak] = []
        for i, (pk, prom) in enumerate(zip(peak_idx, prominences)):
            if not (lo <= x[pk] <= hi):
                continue
                
            lb = int(left_bases[i])
            if i > 0 and peak_idx[i-1] > lb:
                lb = get_valley(peak_idx[i-1], pk)
                
            rb = int(right_bases[i])
            if i < len(peak_idx) - 1 and peak_idx[i+1] < rb:
                rb = get_valley(pk, peak_idx[i+1])
                
            # Tangent Skimming
            if y_edges[lb] > y_edges[rb]:
                if rb > pk:
                    j_range = np.arange(pk + 1, rb + 1)
                    if len(j_range) > 0:
                        slopes = (y_edges[j_range] - y_edges[lb]) / (x[j_range] - x[lb] + 1e-12)
                        rb = int(j_range[np.argmin(slopes)])
            elif y_edges[rb] > y_edges[lb]:
                if pk > lb:
                    j_range = np.arange(lb, pk)
                    if len(j_range) > 0:
                        slopes = (y_edges[j_range] - y_edges[rb]) / (x[j_range] - x[rb] - 1e-12)
                        lb = int(j_range[np.argmax(slopes)])

            area = _skim_area(x, y, lb, rb)
            peaks.append(
                Peak(
                    index=int(pk),
                    x=float(x[pk]),
                    height=float(y[pk]),
                    prominence=float(prom),
                    left_base=lb,
                    right_base=rb,
                    area=area,
                    left_base_t=float(x[lb]),
                    right_base_t=float(x[rb]),
                )
            )
            
        return peaks

    except Exception:
        # NumPy fallback: simple local maxima + crude prominence & bases
        left = y[1:-1] > y[:-2]
        right = y[1:-1] > y[2:]
        candidate_idx = np.where(left & right)[0] + 1
        if candidate_idx.size == 0:
            return []

        def walk_left(i: int) -> int:
            j = i
            while j > 0 and y[j - 1] <= y[j]:
                j -= 1
            return j

        def walk_right(i: int) -> int:
            j = i
            n = y.size
            while j < n - 1 and y[j + 1] <= y[j]:
                j += 1
            return j

        peaks: List[Peak] = []
        for i in candidate_idx:
            if not (lo <= x[i] <= hi):
                continue
            lb, rb = walk_left(i), walk_right(i)
            left_min = float(np.min(y[lb:i])) if lb < i else float(y[i])
            right_min = float(np.min(y[i + 1:rb + 1])) if i + 1 <= rb else float(y[i])
            prom = float(y[i] - max(left_min, right_min))
            if prom < prom_thresh:
                continue
            peaks.append(
                Peak(
                    index=int(i),
                    x=float(x[i]),
                    height=float(y[i]),
                    prominence=prom,
                    left_base=int(lb),
                    right_base=int(rb),
                    area=_skim_area(x, y, lb, rb),
                    left_base_t=float(x[lb]),
                    right_base_t=float(x[rb]),
                )
            )
            
        return peaks




# ============================== Alpha diversity ==================================

def alpha_diversity(
    abundances: np.ndarray,
    *,
    small_value: float = 0.0,
) -> Dict[str, float]:
    a = np.asarray(abundances, dtype=float)
    if a.ndim != 1:
        raise ValueError("abundances must be 1D.")
    if np.any(a < 0):
        raise ValueError("abundances must be nonnegative.")
    total = float(np.sum(a))
    S = int(np.count_nonzero(a > 0))
    if total <= 0.0:
        return {
            "richness": 0.0,
            "shannon": 0.0,
            "shannon_effective": 0.0,
            "simpson_D": 0.0,
            "gini_simpson": 0.0,
            "hill_q0": 0.0,
            "hill_q1": 0.0,
            "hill_q2": 0.0,
            "pielou_evenness": 0.0,
        }
    p = (a + small_value) / (total + small_value * a.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
    D = float(np.sum(p * p))
    N0 = float(S)
    N1 = float(math.exp(H)) if H > 0 else 0.0
    N2 = float(1.0 / D) if D > 0 else 0.0
    J = float(H / math.log(S)) if S > 1 else 0.0
    return {
        "richness": float(S),
        "shannon": H,
        "shannon_effective": N1,
        "simpson_D": D,
        "gini_simpson": float(1.0 - D),
        "hill_q0": N0,
        "hill_q1": N1,
        "hill_q2": N2,
        "pielou_evenness": J,
    }


# ============================== Convenience pipeline =============================

def build_abundance_matrix(
    samples: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    value: Literal["area", "height"] = "area",
    area_transform: Literal["raw", "sqrt", "log1p"] = "raw",
    prominence: float = 0.02,
    prominence_mode: Literal["absolute", "relative", "snr_adaptive"] = "absolute",
    distance: Optional[int] = None,
    width: Optional[int] = None,
    baseline_window_t: Optional[float] = 0.0,
    roi: Tuple[float, float] = (0.0, 1.0),
    edge_smooth_window: int = 0,
) -> Tuple[List[List[Peak]], List[Dict[str, float]], List[float], List[float]]:
    """
    Peak-detect each sample and compute alpha diversity directly on peak areas/heights.
    Returns
    -------
    (peaks_all, alpha_all, total_aucs, roi_aucs)
    """
    peaks_all: List[List[Peak]] = []
    alpha_all: List[Dict[str, float]] = []
    total_aucs: List[float] = []
    roi_aucs: List[float] = []

    for (x, y) in samples:
        if baseline_window_t is not None and baseline_window_t > 0:
            import scipy.ndimage
            dt = np.mean(np.diff(x))
            if dt > 0:
                w_pts = max(1, int(baseline_window_t / dt))
                baseline = scipy.ndimage.minimum_filter1d(y, size=w_pts)
                y = y - baseline
        y = np.maximum(y, 0.0)

        total_auc = compute_total_auc(x, y, roi=(0.0, 1.0))
        roi_auc = compute_total_auc(x, y, roi=roi)
        total_aucs.append(total_auc)
        roi_aucs.append(roi_auc)

        peaks = find_electropherogram_peaks(
            x, y,
            prominence=prominence,
            prominence_mode=prominence_mode,
            distance=distance,
            width=width,
            rel_height=1.0,
            roi=roi,
            edge_smooth_window=edge_smooth_window,
        )

        abund = np.array([p.area if value == "area" else p.height for p in peaks], dtype=float)
        abund = np.maximum(abund, 0.0)
        if area_transform == "sqrt":
            abund = np.sqrt(abund)
        elif area_transform == "log1p":
            abund = np.arcsinh(abund)

        peaks_all.append(peaks)
        alpha_all.append(alpha_diversity(abund))

    return peaks_all, alpha_all, total_aucs, roi_aucs


# ============================== Panel controller =================================

class DiversityController:
    """
    Computes alpha diversity from aligned electropherograms by:
      1) detecting peaks,
      2) assigning peak areas or heights to a shared pseudotime grid,
      3) computing alpha-diversity metrics on the resulting abundance vectors.

    Public API expected by app.py:
      - set_input(pseudotimes_df, norm_df, rows_are_traces=True)
      - on_updated: Optional[Callable[[pd.DataFrame], None]] to push metrics to Viz tab
    """
    def __init__(self):
        # Working data
        self.pseudotimes_df: Optional[pd.DataFrame] = None
        self.norm_df: Optional[pd.DataFrame] = None
        self.rows_are_traces: bool = False
        self.samples: List[str] = []

        # Standalone Uploader
        self.aligned_file = pn.widgets.FileInput(accept=".csv", multiple=False)
        self.aligned_file.param.watch(self._on_load_aligned_csv, "value")

        # outputs
        self.metrics_df: Optional[pd.DataFrame] = None
        self.on_updated = None  # callback(DataFrame)

        # ---- Controls ----
        self.value_kind  = pn.widgets.Select(name="Peak value", options=["area", "height"], value="area", width=160)
        self.area_transform = pn.widgets.Select(
            name="Abundance transform",
            options={
                "Raw Area/Height (Standard)": "raw",
                "Square-Root (Hellinger — down-weights dominant peaks)": "sqrt",
                "asinh / Log-like (extreme dynamic range)": "log1p",
            },
            value="raw",
            width=300,
        )
        
        self.prominence = pn.widgets.FloatInput(name="Peak prominence (or SNR k)", value=0.05, step=0.005, width=190)
        self.prom_mode  = pn.widgets.Select(name="Prominence mode", options=["absolute", "relative", "snr_adaptive"], value="absolute", width=160)
        self.distance = pn.widgets.IntInput(name="Min peak distance (pts)", value=1, start=1, end=999, width=160)
        self.width = pn.widgets.IntInput(name="Min peak width (pts)", value=1, start=1, end=999, width=160)
        self.baseline_window = pn.widgets.FloatInput(name="Legacy sliding baseline (t, 0=off)", value=0.0, step=0.01, width=230)

        self.edge_smooth = pn.widgets.IntInput(name="Legacy edge SG window (0=off)", value=0, start=0, end=999, step=1, width=230)

        self.roi_lo = pn.widgets.FloatInput(name="ROI start (t)", value=0.0, step=0.01, width=160)
        self.roi_hi = pn.widgets.FloatInput(name="ROI end (t)", value=1.0, step=0.01, width=160)

        self.asinh_toggle = pn.widgets.Checkbox(name="Use asinh transform for plots", value=True)
        self.show_peak_plots = pn.widgets.Checkbox(name="Show peak visualization plots", value=True)
        self.svg_export = pn.widgets.Checkbox(name="SVG Export Mode (slower)", value=False)
        self.exclude_group = pn.widgets.CheckBoxGroup(name="Samples to Exclude", options=[], value=[], inline=True)
        self.compute_btn = pn.widgets.Button(name="Compute alpha diversity", button_type="primary", disabled=True)
        self.status = pn.pane.Markdown("", sizing_mode="stretch_width")

        self.table = pn.widgets.Tabulator(pd.DataFrame(), show_index=True, selectable=True, height=380, layout="fit_data_stretch")
        self.plots_column = pn.Column(sizing_mode="stretch_width")
        self.sample_peaks_all: Dict[str, Tuple[np.ndarray, np.ndarray, List[Peak]]] = {}

        self.html_plots = []
        self.on_send_to_html = None

        self.table_caption = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=250)
        self.table_send_btn = pn.widgets.Button(name="Send Table to HTML", button_type="primary", disabled=True, width=150)
        self.table_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 10))
        self.table_send_btn.on_click(self._on_send_table_to_html)

        self.csv_name = pn.widgets.TextInput(name="CSV filename", value="alpha_diversity.csv", width=260)
        self.csv_download = pn.widgets.FileDownload(
            label="Download Metrics CSV", filename=self.csv_name.value, button_type="primary",
            embed=False, auto=False, callback=lambda: io.BytesIO(b""), disabled=True
        )
        self.csv_name.param.watch(lambda e: setattr(self.csv_download, "filename", e.new or "alpha_diversity.csv"), "value")

        self.peaks_csv_name = pn.widgets.TextInput(name="Peaks CSV filename", value="peaks.csv", width=260)
        self.peaks_download = pn.widgets.FileDownload(
            label="Download Peaks CSV", filename=self.peaks_csv_name.value, button_type="primary",
            embed=False, auto=False, callback=lambda: io.BytesIO(b""), disabled=True
        )
        self.peaks_csv_name.param.watch(lambda e: setattr(self.peaks_download, "filename", e.new or "peaks.csv"), "value")

        # ---- V3 Beta Diversity (1D Wasserstein / Optimal Transport) Controls ----
        self.beta_meta_file = pn.widgets.FileInput(accept=".csv,.xlsx", multiple=False)
        self.beta_meta_file.param.watch(self._on_beta_meta_upload, "value")
        self.beta_meta_df: Optional[pd.DataFrame] = None
        self.beta_sample_col = pn.widgets.Select(name="Sample ID col", options=[], width=150)
        self.beta_group_col = pn.widgets.Select(name="Group col (PERMANOVA & Barycenters)", options=["None"], value="None", width=220)
        self.beta_strata_col = pn.widgets.Select(name="Subject Strata col (optional)", options=["None"], value="None", width=200)
        self.beta_p_order = pn.widgets.Select(name="Wasserstein Order", options={"W1 (Earth Mover)": 1, "W2 (Quadratic)": 2}, value=1, width=160)
        self.beta_run_btn = pn.widgets.Button(name="Compute 1D Wasserstein Beta Diversity", button_type="success", disabled=True)
        self.beta_run_btn.on_click(self._on_compute_beta)
        self.beta_status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.beta_pcoa_pane = TitledPlotPane(default_title="1D Wasserstein PCoA", sizing_mode="stretch_width")
        self.beta_bary_pane = TitledPlotPane(default_title="Wasserstein Barycenters", sizing_mode="stretch_width")
        self.beta_dist_df: Optional[pd.DataFrame] = None
        self.beta_summary: Optional[dict] = None
        self.last_beta_pcoa_fig = None
        self.last_beta_bary_fig = None
        self.beta_send_btn = pn.widgets.Button(name="Send Beta Diversity Plots & Stats to HTML", button_type="primary", disabled=True, width=290)
        self.beta_send_status = pn.pane.Markdown("", margin=(5, 0, 0, 8))
        self.beta_send_btn.on_click(self._on_send_beta_to_html)
        self.beta_csv_download = pn.widgets.FileDownload(
            label="Download Wasserstein Distance Matrix CSV", filename="wasserstein_beta_diversity.csv",
            button_type="primary", embed=False, auto=False, callback=self._beta_csv_bytes, disabled=True
        )

        # ---- Layout ----
        self.section = pn.Column(
            pn.pane.Markdown("## 6) Alpha & Beta Diversity (V3)"),
            pn.pane.Markdown(
                "_Computes both peak-based alpha diversity (supports SNR-adaptive prominence) and threshold-free "
                "**Continuous / Functional Diversity** (Continuous Hill numbers & Rao's Quadratic Entropy), plus "
                "**1D Wasserstein Optimal Transport** beta diversity, barycenters, and stratified PERMANOVA._",
                styles={"color": "#555"}
            ),
            pn.pane.Markdown("**Upload Pre-Aligned Data (Optional):**", styles={"color":"#555", "margin-top": "10px"}),
            pn.Row(self.aligned_file),
            pn.Card(
                pn.pane.Markdown("Check samples to **exclude** from Alpha & Beta Diversity:"),
                self.exclude_group,
                title="Sample Management — Exclude Samples",
                collapsed=True,
                sizing_mode="stretch_width",
            ),
            pn.Row(self.value_kind, pn.Spacer(width=12), self.area_transform),
            pn.Row(self.prominence, pn.Spacer(width=12), self.prom_mode, pn.Spacer(width=12), self.roi_lo, pn.Spacer(width=12), self.roi_hi),
            pn.Row(self.distance, pn.Spacer(width=12), self.width, pn.Spacer(width=12), self.edge_smooth, pn.Spacer(width=12), self.baseline_window),
            pn.Row(self.asinh_toggle, pn.Spacer(width=12), self.show_peak_plots, pn.Spacer(width=12), self.svg_export, pn.Spacer(width=12), self.compute_btn),
            self.status,
            pn.layout.Divider(),
            self.table,
            pn.Card(
                pn.pane.Markdown(
                    """
- **`richness` / `hill_q0`:** Total number of distinct peaks detected in the ROI (ignores peak size). Answers: *"How many distinct peaks are present?"*
- **`shannon` ($H'$):** Classic entropy of peak abundances; rises when you have more peaks *and* more balanced peak sizes.
- **`hill_q1` / `shannon_effective` ($\\exp(H')$):** **Effective number of peaks** — how many equal-sized peaks would produce the same Shannon score (e.g., `8.0` means the trace behaves like 8 equally abundant peaks).
- **`simpson_D`:** Probability that two random units of signal come from the **same** peak (higher = dominated by 1–2 huge peaks).
- **`gini_simpson` ($1 - D$):** Probability that two random units of signal come from **different** peaks (`0` to `1`; higher = more diverse).
- **`hill_q2` ($1 / D$):** **Effective number of dominant peaks** — heavily weights the biggest peaks and mostly ignores tiny trace peaks.
- **`pielou_evenness` ($J$):** How evenly signal is shared across detected peaks (`0` = one massive peak dominates; `1` = all peaks equal).
- **`total_auc` / `roi_auc`:** Integrated total area across the entire run (`total_auc`) vs. inside your ROI (`roi_auc`).
- **`continuous_shannon` / `continuous_hill_q1` / `continuous_hill_q2`:** Threshold-free diversity computed directly on the continuous trace inside the ROI (immune to peak-prominence cutoffs; captures broad unresolved humps).
- **`rao_q` (Rao's Quadratic Entropy):** **Distance-aware / chemical-spread diversity.** Unlike Shannon or Simpson (which treat all peaks as equally different), Rao's $Q$ weights every pair of migration positions by how far apart they migrate in pseudotime ($|t_i - t_j|$). **High `rao_q`** = signal spans wide, chemically distinct migration regions (broad range of sizes/charges); **low `rao_q`** = signal is packed into one narrow migration band or tightly clustered isomers.
                    """,
                    sizing_mode="stretch_width",
                ),
                title="How to Interpret Alpha Diversity Metrics (Plain-English Guide)",
                collapsed=True,
                sizing_mode="stretch_width",
            ),
            pn.Row(self.csv_name, pn.Spacer(width=12), self.csv_download, pn.Spacer(width=20), self.table_caption, self.table_send_btn, self.table_send_status),
            pn.Row(self.peaks_csv_name, pn.Spacer(width=12), self.peaks_download),
            pn.layout.Divider(),
            pn.pane.Markdown("### Beta Diversity (1D Wasserstein Optimal Transport, Barycenters & PERMANOVA)"),
            pn.Row(pn.pane.Markdown("Optional metadata CSV/XLSX for grouping & PERMANOVA:"), self.beta_meta_file),
            pn.Row(self.beta_sample_col, self.beta_group_col, self.beta_strata_col, self.beta_p_order, self.beta_run_btn),
            self.beta_status,
            pn.Row(self.beta_pcoa_pane, self.beta_bary_pane, sizing_mode="stretch_width"),
            pn.Card(
                pn.pane.Markdown(
                    """
- **Wasserstein Distance (`W1` Earth Mover's / `W2` Quadratic):** Minimum "work" (signal mass × migration-time distance) needed to reshape one sample's trace into another. Degrades smoothly with small alignment shifts and requires zero peak-calling.
- **PCoA (`PCo1`, `PCo2`, % variance):** 2D map of all pairwise Wasserstein distances. Closer points = more similar overall electropherograms; axis percentages show how much of total cohort dissimilarity each axis captures.
- **Wasserstein Barycenters:** Optimal-transport group average traces that preserve true peak height and sharpness instead of blurring slightly shifted peaks.
- **PERMANOVA (`pseudo-F`, `R^2`, `p-value`):** Non-parametric permutation test for group separation in Wasserstein space. **`R^2`** = fraction of total dissimilarity explained by group (e.g., `0.25` = 25%); **`pseudo-F`** = between-group vs. within-group separation ratio; **`p-value`** < `0.05` indicates statistically significant group differences.
- **Subject Strata:** Restricts permutations *within* each individual subject — essential for longitudinal/repeated-measures studies so repeated samples from the same patient do not inflate significance.
                    """,
                    sizing_mode="stretch_width",
                ),
                title="How to Interpret Beta Diversity Metrics (Plain-English Guide)",
                collapsed=True,
                sizing_mode="stretch_width",
            ),
            pn.Row(self.beta_csv_download, pn.Spacer(width=12), self.beta_send_btn, self.beta_send_status),
            pn.layout.Divider(),
            pn.pane.Markdown("### Detected Peaks"),
            self.plots_column,
            sizing_mode="stretch_width",
            visible=False,
        )

        # ---- Wiring ----
        self.compute_btn.on_click(self._on_compute)
        self.csv_download.callback = self._csv_bytes
        self.peaks_download.callback = self._peaks_csv_bytes

    # -------- External API --------
    def set_input(self, pseudotimes_df: pd.DataFrame, norm_df: pd.DataFrame, *, rows_are_traces: bool = False):
        """
        Receive aligned data from Alignment tab (or from an import step):
        pseudotimes_df: pseudotime values
        norm_df: aligned intensities (same shape)
        rows_are_traces: True if rows=samples, False if columns=samples
        """
        if not isinstance(pseudotimes_df, pd.DataFrame) or not isinstance(norm_df, pd.DataFrame):
            raise TypeError("pseudotimes_df and norm_df must be pandas DataFrames.")
        if pseudotimes_df.shape != norm_df.shape:
            raise ValueError(f"Shape mismatch: pseudotimes {pseudotimes_df.shape} vs norm_df {norm_df.shape}")

        self.pseudotimes_df = pseudotimes_df.copy()
        self.norm_df = norm_df.copy()
        self.rows_are_traces = bool(rows_are_traces)
        self.samples = list(map(str, (pseudotimes_df.index if rows_are_traces else pseudotimes_df.columns).astype(str)))
        self.exclude_group.options = list(self.samples)
        self.exclude_group.value = []
        self.compute_btn.disabled = not bool(self.samples)
        self.beta_run_btn.disabled = not bool(self.samples)

        # Make the tab usable
        self.section.visible = True
        self.status.object = ok(f"Diversity primed with {len(self.samples)} samples.")
        # clear previous results
        self.table.value = pd.DataFrame()
        self.metrics_df = None
        self.sample_peaks_all = {}
        self.csv_download.disabled = True
        self.plots_column.objects = []
        
    def _on_load_aligned_csv(self, event):
        if not self.aligned_file.value:
            return
        try:
            from nmf_utils import _parse_wide_aligned_csv
            P, Y, samples, t = _parse_wide_aligned_csv(self.aligned_file.filename or "aligned.csv", bytes(self.aligned_file.value))
            self.set_input(P, Y, rows_are_traces=False)
            self.status.object = ok(f"Loaded aligned CSV for {len(samples)} samples. Ready to compute diversity.")
        except Exception as e:
            self.status.object = warn(f"Failed to parse aligned CSV: {e}")

    # -------- Internals --------
    def _gather_samples(self) -> Tuple[List[str], List[Tuple[np.ndarray, np.ndarray]]]:
        """
        Returns (sample_names, list_of_(x,y)) using stored orientation, excluding any samples checked in exclude_group.
        """
        assert self.pseudotimes_df is not None and self.norm_df is not None
        P = self.pseudotimes_df
        Y = self.norm_df
        excluded = set(str(s) for s in (self.exclude_group.value or []))

        if self.rows_are_traces:
            # rows=samples, columns=timepoints
            names = [str(i) for i in P.index if str(i) not in excluded]
            out: List[Tuple[np.ndarray, np.ndarray]] = []
            for s in P.index:
                if str(s) in excluded:
                    continue
                x = P.loc[s].to_numpy(dtype=float)
                y = Y.loc[s].to_numpy(dtype=float)
                order = np.argsort(x)
                x = x[order]; y = y[order]
                out.append((x, y))
        else:
            # columns=samples, rows=timepoints
            names = [str(c) for c in P.columns if str(c) not in excluded]
            out = []
            for s in P.columns:
                if str(s) in excluded:
                    continue
                x = P[s].to_numpy(dtype=float)
                y = Y[s].to_numpy(dtype=float)
                order = np.argsort(x)
                x = x[order]; y = y[order]
                out.append((x, y))

        return names, out

    def _on_compute(self, _=None):
        try:
            if self.pseudotimes_df is None or self.norm_df is None:
                self.status.object = warn("Aligned data not set.")
                return

            value = "area" if str(self.value_kind.value) == "area" else "height"

            prom = float(self.prominence.value)
            prom_mode = str(self.prom_mode.value)
            if prom_mode not in ("absolute", "relative", "snr_adaptive"):
                prom_mode = "absolute"
            dist = int(self.distance.value) if int(self.distance.value) > 0 else None
            wid  = int(self.width.value) if int(self.width.value) > 0 else None

            base_w = float(self.baseline_window.value)

            lo = float(self.roi_lo.value); hi = float(self.roi_hi.value)
            if not (0.0 <= lo < hi <= 1.0):
                self.status.object = warn("ROI must satisfy 0.0 ≤ start < end ≤ 1.0.")
                return
            roi = (lo, hi)
            
            e_smooth = int(self.edge_smooth.value)

            use_asinh = self.asinh_toggle.value

            # Prepare samples
            names, raw_XY = self._gather_samples()
            if not names:
                self.status.object = warn("All samples are excluded! Uncheck at least one sample to compute diversity.")
                return
            
            # Zero out negative values before peak finding
            XY = []
            for x, y in raw_XY:
                y = np.maximum(y, 0.0)
                XY.append((x, y))

            # Run pipeline
            peaks_all, alpha_all, total_aucs, roi_aucs = build_abundance_matrix(
                XY,
                value=value,
                area_transform=str(self.area_transform.value or "raw"),
                prominence=prom,
                prominence_mode=prom_mode,
                distance=dist,
                width=wid,
                baseline_window_t=base_w,
                roi=roi,
                edge_smooth_window=e_smooth,
            )

            # Compose metrics table (peak-based + V3 continuous & functional diversity)
            import CEtools as cet
            key_union = set()
            for (x, y), d, t_auc, r_auc in zip(XY, alpha_all, total_aucs, roi_aucs):
                d["total_auc"] = t_auc
                d["roi_auc"] = r_auc
                try:
                    c_metrics = cet.continuous_diversity_metrics(x, y, roi=roi)
                    d.update(c_metrics)
                except Exception:
                    pass
                key_union.update(d.keys())
            cols = sorted(key_union)
            rows = [{k: float(d.get(k, np.nan)) for k in cols} for d in alpha_all]
            df = pd.DataFrame(rows, index=names, columns=cols)
            df.index.name = "sample"
            self.metric_df = df

            self.metrics_df = df
            self.table.value = df.reset_index()
            self.csv_download.disabled = False
            self.sample_peaks_all = {name: (x, y, peaks) for name, (x, y), peaks in zip(names, XY, peaks_all)}
            self.status.object = ok(f"Computed alpha diversity for {df.shape[0]} samples across {df.shape[1]} metrics.")

            # Build peaks DataFrame
            peak_rows = []
            for name, peaks in zip(names, peaks_all):
                total_area = sum(p.area for p in peaks)
                for p in peaks:
                    peak_rows.append({
                        "Sample": name,
                        "Peak_Index": p.index,
                        "Pseudotime": p.x,
                        "Height": p.height,
                        "Prominence": p.prominence,
                        "Left_Base_t": p.left_base_t,
                        "Right_Base_t": p.right_base_t,
                        "Area": p.area,
                        "Relative_Area": p.area / total_area if total_area > 0 else 0.0
                    })
            self.peaks_df = pd.DataFrame(peak_rows)
            self.peaks_download.disabled = False

            # Build stacked Matplotlib peak plots (unless disabled by user)
            if not self.show_peak_plots.value:
                self.plots_column.objects = [
                    pn.pane.Markdown(
                        "_Peak visualization is disabled. Check **Show peak visualization plots** and recompute to render individual sample peak plots._",
                        styles={"color": "#64748b"},
                    )
                ]
            else:
                from matplotlib.figure import Figure
                from bokeh.palettes import Category10

                def _get_palette(n: int) -> List[str]:
                    base = list(Category10[10])
                    return [base[i % 10] for i in range(n)]

                sample_cards = []
                for name, (x, y), peaks in zip(names, XY, peaks_all):
                    y_plot = np.arcsinh(y) if use_asinh else y.copy()
                    fig = Figure(figsize=(10.5, 2.3), dpi=110)
                    ax = fig.add_subplot(111)
                    ax.set_facecolor("white")
                    ax.plot(x, y_plot, color="black", linewidth=1.0)

                    n_peaks = len(peaks)
                    palette = _get_palette(n_peaks) if n_peaks > 0 else []
                    for pk_idx, pk in enumerate(peaks):
                        lb, rb = pk.left_base, pk.right_base
                        if lb >= rb:
                            continue
                        color = palette[pk_idx]
                        ax.plot([x[lb], x[rb]], [0.0, 0.0], color=color, linewidth=1.5)
                        ax.scatter([pk.x], [0.0], color=color, s=18, zorder=4)

                    ax.set_xlim(0.0, 1.0)
                    ax.set_xlabel("pseudotime", fontsize=10, fontstyle="italic", fontfamily="Helvetica", color="#333333")
                    ax.set_ylabel(
                        f"{name} (asinh)" if use_asinh else f"{name} (raw)",
                        fontsize=10, fontstyle="italic", fontfamily="Helvetica", color="#333333",
                    )
                    ax.grid(False)
                    ax.tick_params(labelsize=9, colors="#333333")
                    for tlbl in ax.get_xticklabels() + ax.get_yticklabels():
                        tlbl.set_fontfamily("Helvetica")
                    for spine in ax.spines.values():
                        spine.set_color("#cccccc")
                        spine.set_linewidth(0.8)

                    s_cap = pn.widgets.TextInput(placeholder="Optional caption...", value="", width=220)
                    s_btn = pn.widgets.Button(name="Send to HTML", button_type="primary", width=115)
                    s_fmt = pn.widgets.RadioButtonGroup(options=["png", "svg"], value="svg" if self.svg_export.value else "png", width=95)
                    def _make_dl(m_fig=fig, fmt_w=s_fmt):
                        def _cb():
                            bio = io.BytesIO()
                            f = str(fmt_w.value or "png").lower()
                            if f == "svg":
                                m_fig.savefig(bio, format="svg", bbox_inches="tight", facecolor="white")
                            else:
                                m_fig.savefig(bio, format="png", dpi=300, bbox_inches="tight", facecolor="white")
                            bio.seek(0)
                            return bio
                        return _cb
                    s_dl = pn.widgets.FileDownload(
                        label="Download",
                        filename=f"{name}_peaks.{'svg' if self.svg_export.value else 'png'}",
                        button_type="default", embed=False, auto=False, callback=_make_dl(), width=105,
                    )
                    s_fmt.param.watch(lambda e, dl=s_dl, sn=name: setattr(dl, "filename", f"{sn}_peaks.{e.new}"), "value")
                    s_st = pn.pane.Markdown("", margin=(5, 0, 0, 10))
                    def _make_handler(s_name=name, s_c=s_cap, s_s=s_st):
                        def _h(_=None):
                            b_fig = self.get_sample_peak_plot(s_name)
                            if b_fig is not None:
                                self._send_sample_peak_to_html(s_name, b_fig, s_c.value.strip(), s_s)
                        return _h
                    s_btn.on_click(_make_handler())
                    ctrl_row = pn.Row(
                        pn.pane.Markdown(f"**Sample:** `{name}`", margin=(5, 10, 0, 0)),
                        s_cap,
                        s_btn,
                        s_fmt,
                        s_dl,
                        s_st,
                        sizing_mode="stretch_width",
                    )
                    mpl_pane = pn.pane.Matplotlib(fig, tight=True, dpi=110, sizing_mode="stretch_width")
                    sample_cards.append(pn.Column(ctrl_row, mpl_pane, margin=(0, 0, 12, 0)))

                self.plots_column.objects = sample_cards
            self.table_send_btn.disabled = False

            # Notify Viz tab to add these metrics for coloring
            if callable(self.on_updated):
                try:
                    self.on_updated(df.copy())
                except Exception:
                    pass

        except Exception as e:
            self.metrics_df = None
            self.table.value = pd.DataFrame()
            self.plots_column.objects = []
            self.sample_peaks_all = {}
            self.csv_download.disabled = True
            self.table_send_btn.disabled = True
            self.status.object = warn(f"Computation failed: {e}")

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
                print(f"[DiversityController] Failed to send plot to HTML report controller: {e}")

    def _send_sample_peak_to_html(self, sample_name: str, fig, caption: str, status_pane: pn.pane.Markdown):
        import re
        safe_s = re.sub(r'[^a-zA-Z0-9_]', '_', sample_name)
        entry = {
            "id": f"alpha_peak_{safe_s}",
            "type": "alpha_peak_detection",
            "category": "Alpha Diversity",
            "title": f"Peak Detection: {sample_name}",
            "figure": fig,
            "caption": caption
        }
        self._send_plot_to_html(entry, status_pane)

    def _on_send_table_to_html(self, _=None):
        if self.metrics_df is None or self.metrics_df.empty:
            return
        entry = {
            "id": "alpha_div_table_custom",
            "type": "alpha_table",
            "category": "Alpha Diversity",
            "title": "Alpha Diversity Metrics Table",
            "figure": None,
            "alpha_table_data": self.metrics_df.copy(),
            "caption": self.table_caption.value.strip() if self.table_caption.value else ""
        }
        self._send_plot_to_html(entry, self.table_send_status)

    def get_sample_peak_plot(self, sample_name: str, use_asinh: Optional[bool] = None):
        """
        Generate and return a standalone Bokeh figure showing the detected peaks for a specified sample.
        """
        if not hasattr(self, "sample_peaks_all") or sample_name not in self.sample_peaks_all:
            return None
        from bokeh.plotting import figure
        from bokeh.palettes import Category10

        def _get_palette(n: int) -> List[str]:
            base = list(Category10[10])
            return [base[i % 10] for i in range(n)]

        x, y, peaks = self.sample_peaks_all[sample_name]
        asinh_mode = getattr(self.asinh_toggle, "value", True) if use_asinh is None else bool(use_asinh)
        y_plot = np.arcsinh(y) if asinh_mode else y.copy()

        p = figure(
            height=250, sizing_mode="stretch_width",
            x_range=(0.0, 1.0),
            x_axis_label="pseudotime",
            y_axis_label=f"{sample_name} (asinh)" if asinh_mode else f"{sample_name} (raw)",
            tools="pan,wheel_zoom,box_zoom,reset,save",
            output_backend="svg" if getattr(self.svg_export, "value", False) else "canvas"
        )
        p.line(x, y_plot, color="black", line_width=1.5)

        n_peaks = len(peaks)
        palette = _get_palette(n_peaks) if n_peaks > 0 else []

        for pk_idx, pk in enumerate(peaks):
            lb, rb = pk.left_base, pk.right_base
            if lb >= rb:
                continue
            pk_left_x = x[lb]
            pk_right_x = x[rb]
            pk_center_x = pk.x
            color = palette[pk_idx]

            # Draw whisker at y=0
            p.segment(x0=pk_left_x, y0=0, x1=pk_right_x, y1=0, color=color, line_width=2)
            # Highlight peak center at y=0
            p.scatter([pk_center_x], [0], color=color, size=6, marker="circle")

        p.xgrid.grid_line_color = None
        p.ygrid.grid_line_color = None
        return p

    def _on_beta_meta_upload(self, event):
        if not event.new:
            return
        try:
            fname = (self.beta_meta_file.filename or "").lower()
            if fname.endswith(".xlsx") or fname.endswith(".xls"):
                df = pd.read_excel(io.BytesIO(event.new))
            else:
                df = pd.read_csv(io.BytesIO(event.new))
            self.beta_meta_df = df
            cols = list(df.columns.astype(str))
            self.beta_sample_col.options = cols
            if cols:
                self.beta_sample_col.value = cols[0]
            self.beta_group_col.options = ["None"] + cols
            self.beta_strata_col.options = ["None"] + cols
            self.beta_status.object = ok(f"Loaded metadata ({len(df)} rows) for Wasserstein PERMANOVA & Barycenters.")
        except Exception as e:
            self.beta_status.object = warn(f"Failed to load metadata: {e}")

    def _on_compute_beta(self, _=None):
        if self.pseudotimes_df is None or self.norm_df is None:
            self.beta_status.object = warn("Aligned data not set.")
            return
        try:
            import CEtools as cet
            import common_plot
            from matplotlib.figure import Figure

            roi = (float(self.roi_lo.value), float(self.roi_hi.value))
            excluded = set(str(s) for s in (self.exclude_group.value or []))
            if self.rows_are_traces:
                keep = [i for i in self.pseudotimes_df.index if str(i) not in excluded]
                P_sub, Y_sub = self.pseudotimes_df.loc[keep], self.norm_df.loc[keep]
            else:
                keep = [c for c in self.pseudotimes_df.columns if str(c) not in excluded]
                P_sub, Y_sub = self.pseudotimes_df[keep], self.norm_df[keep]
            if len(keep) < 2:
                self.beta_status.object = warn("Need at least 2 non-excluded samples to compute beta diversity.")
                return
            grid, X, names = cet.traces_to_common_grid(
                P_sub, Y_sub, mask_range=roi, grid_size=400, rows_are_traces=self.rows_are_traces
            )
            p_ord = int(self.beta_p_order.value)
            D = cet.pairwise_wasserstein_1d(grid, X, p=p_ord)
            self.beta_dist_df = pd.DataFrame(D, index=names, columns=names)
            self.beta_csv_download.disabled = False

            coords, var_exp = cet.pcoa_from_distance_matrix(D, n_components=2)
            v1 = var_exp[0] * 100.0 if len(var_exp) > 0 else 0.0
            v2 = var_exp[1] * 100.0 if len(var_exp) > 1 else 0.0

            # Optional grouping + PERMANOVA + Barycenters
            group_labels = None
            strata_labels = None
            perm_summary = ""
            perm_res_dict = None
            if self.beta_meta_df is not None and self.beta_group_col.value != "None" and self.beta_sample_col.value:
                scol = self.beta_sample_col.value
                gcol = self.beta_group_col.value
                stcol = self.beta_strata_col.value
                mdf = self.beta_meta_df.copy()
                mdf["_sid"] = mdf[scol].astype(str).str.strip()
                gmap = dict(zip(mdf["_sid"], mdf[gcol].astype(str)))
                group_labels = [gmap.get(s, "NA") for s in names]
                if stcol != "None" and stcol in mdf.columns:
                    smap = dict(zip(mdf["_sid"], mdf[stcol].astype(str)))
                    strata_labels = [smap.get(s, s) for s in names]

                valid_idx = [i for i, g in enumerate(group_labels) if g != "NA"]
                if len(valid_idx) >= 4:
                    D_sub = D[np.ix_(valid_idx, valid_idx)]
                    g_sub = [group_labels[i] for i in valid_idx]
                    st_sub = [strata_labels[i] for i in valid_idx] if strata_labels is not None else None
                    res = cet.permanova(D_sub, g_sub, n_perm=499, strata=st_sub)
                    perm_res_dict = dict(res)
                    st_txt = f" (stratified by {stcol})" if st_sub is not None else ""
                    perm_summary = (
                        f" | **PERMANOVA{st_txt}:** pseudo-F = `{res['pseudo_F']:.3f}`, "
                        f"R^2 = `{res['R2']:.3f}`, p = `{res['p_value']:.4f}`"
                    )

            # Interactive Bokeh PCoA figure
            from bokeh.plotting import figure
            from bokeh.models import ColumnDataSource, HoverTool

            backend = "svg" if self.svg_export.value else "canvas"
            p_pcoa = figure(
                width=580, height=400,
                title=f"1D Wasserstein (W{p_ord}) PCoA",
                x_axis_label=f"PCo1 ({v1:.1f}%)",
                y_axis_label=f"PCo2 ({v2:.1f}%)",
                tools="pan,wheel_zoom,box_zoom,reset,save",
                active_scroll=None,
                output_backend=backend,
            )
            pcoa_renderers = []
            if group_labels is not None:
                uniq = sorted(set(group_labels))
                pal = common_plot._palette(len(uniq))
                for idx_g, g in enumerate(uniq):
                    mask = [i for i, v in enumerate(group_labels) if v == g]
                    src_g = ColumnDataSource(data=dict(
                        x=coords[mask, 0],
                        y=coords[mask, 1],
                        sample=[names[i] for i in mask],
                        group=[str(g)] * len(mask),
                    ))
                    r = p_pcoa.circle(
                        "x", "y", source=src_g, size=9,
                        fill_color=pal[idx_g % len(pal)], fill_alpha=0.85,
                        line_color="#1e293b", line_width=0.6,
                        legend_label=str(g)[:20],
                    )
                    pcoa_renderers.append(r)
                if p_pcoa.legend:
                    p_pcoa.legend.click_policy = "hide"
                    p_pcoa.add_layout(p_pcoa.legend[0], "right")
            else:
                src_all = ColumnDataSource(data=dict(
                    x=coords[:, 0], y=coords[:, 1], sample=names, group=["All"] * len(names),
                ))
                r = p_pcoa.circle(
                    "x", "y", source=src_all, size=9,
                    fill_color="#2563eb", fill_alpha=0.85,
                    line_color="#1e293b", line_width=0.6,
                )
                pcoa_renderers.append(r)

            p_pcoa.add_tools(HoverTool(
                renderers=pcoa_renderers,
                tooltips=[("Sample", "@sample"), ("Group", "@group"), ("PCo1", "@x{0.000}"), ("PCo2", "@y{0.000}")],
            ))
            p_pcoa.xgrid.grid_line_color = None
            p_pcoa.ygrid.grid_line_color = None
            self.beta_pcoa_pane.object = p_pcoa

            # Interactive Bokeh Wasserstein Barycenters figure
            p_bary = figure(
                width=580, height=400,
                title="Wasserstein Barycenters (Group Averages)",
                x_axis_label="Pseudotime",
                y_axis_label="Intensity",
                tools="pan,wheel_zoom,box_zoom,reset,save",
                active_scroll=None,
                output_backend=backend,
            )
            bary_renderers = []
            if group_labels is not None:
                uniq = [g for g in sorted(set(group_labels)) if g != "NA"]
                pal = common_plot._palette(max(1, len(uniq)))
                for idx_g, g in enumerate(uniq):
                    mask = [i for i, v in enumerate(group_labels) if v == g]
                    bary = cet.wasserstein_barycenter_1d(grid, X[mask])
                    src_b = ColumnDataSource(data=dict(
                        x=grid, y=bary, group=[f"{g} (n={len(mask)})"] * len(grid),
                    ))
                    rb = p_bary.line(
                        "x", "y", source=src_b,
                        line_width=2.0, line_color=pal[idx_g % len(pal)], line_alpha=0.9,
                        legend_label=f"{g} (n={len(mask)})",
                    )
                    bary_renderers.append(rb)
            else:
                bary_all = cet.wasserstein_barycenter_1d(grid, X)
                src_b = ColumnDataSource(data=dict(
                    x=grid, y=bary_all, group=[f"All samples (n={len(names)})"] * len(grid),
                ))
                rb = p_bary.line(
                    "x", "y", source=src_b,
                    line_width=2.0, line_color="#1e293b", line_alpha=0.9,
                    legend_label=f"All samples (n={len(names)})",
                )
                bary_renderers.append(rb)

            p_bary.add_tools(HoverTool(
                renderers=bary_renderers,
                tooltips=[("Group", "@group"), ("Pseudotime", "@x{0.000}"), ("Intensity", "@y{0.000}")],
            ))
            if p_bary.legend:
                p_bary.legend.click_policy = "hide"
                p_bary.add_layout(p_bary.legend[0], "right")
            p_bary.xgrid.grid_line_color = None
            p_bary.ygrid.grid_line_color = None
            self.beta_bary_pane.object = p_bary
            self.last_beta_pcoa_fig = p_pcoa
            self.last_beta_bary_fig = p_bary
            self.beta_summary = {
                "p_order": p_ord,
                "n_samples": len(names),
                "roi": roi,
                "group_col": self.beta_group_col.value if self.beta_group_col.value != "None" else None,
                "strata_col": self.beta_strata_col.value if self.beta_strata_col.value != "None" else None,
                "permanova": perm_res_dict,
                "pcoa_var_exp": (v1, v2),
            }
            self.beta_send_btn.disabled = False

            self.beta_status.object = ok(f"Computed {len(names)}x{len(names)} W{p_ord} distance matrix & barycenters.{perm_summary}")
        except Exception as e:
            self.beta_status.object = warn(f"Wasserstein beta diversity failed: {e}")

    def _on_send_beta_to_html(self, _=None):
        if self.last_beta_pcoa_fig is None and self.last_beta_bary_fig is None:
            return
        gcol = (self.beta_summary or {}).get("group_col") or "all"
        import re
        safe_g = re.sub(r"[^a-zA-Z0-9_]", "_", str(gcol))
        p_ord = (self.beta_summary or {}).get("p_order", 1)
        if self.last_beta_pcoa_fig is not None:
            self._send_plot_to_html({
                "id": f"beta_w{p_ord}_pcoa_{safe_g}",
                "type": "beta_pcoa",
                "category": "Alpha & Beta Diversity",
                "title": f"1D Wasserstein (W{p_ord}) Beta Diversity PCoA ({gcol})",
                "figure": self.last_beta_pcoa_fig,
                "caption": "",
            }, self.beta_send_status)
        if self.last_beta_bary_fig is not None:
            self._send_plot_to_html({
                "id": f"beta_w{p_ord}_barycenters_{safe_g}",
                "type": "beta_barycenters",
                "category": "Alpha & Beta Diversity",
                "title": f"Wasserstein Barycenters ({gcol})",
                "figure": self.last_beta_bary_fig,
                "caption": "",
            }, self.beta_send_status)

    def _beta_csv_bytes(self):
        if self.beta_dist_df is None or self.beta_dist_df.empty:
            return io.BytesIO(b"")
        bio = io.BytesIO()
        self.beta_dist_df.to_csv(bio)
        bio.seek(0)
        return bio

    def _csv_bytes(self):
        df = self.metrics_df
        if df is None or df.empty:
            return io.BytesIO(b"")
        bio = io.BytesIO()
        df.to_csv(bio)
        bio.seek(0)
        return bio

    def _peaks_csv_bytes(self):
        df = getattr(self, "peaks_df", None)
        if df is None or df.empty:
            return io.BytesIO(b"")
        bio = io.BytesIO()
        df.to_csv(bio, index=False)
        bio.seek(0)
        return bio


# Public factory
def build_diversity_section():
    ctrl = DiversityController()
    return ctrl.section, ctrl


