# file: src/CEtools/v3_analytics.py
"""
CEtools V3 analytical core:
  - AsLS / arPLS sparse-banded baseline estimation
  - CE velocity correction (I / t_m) and Jacobian-preserving warping
  - Mobility-space (1 / t_m) transformation and Correlation Optimized Warping (COW)
  - Probabilistic Quotient Normalization (PQN) and Total-Area normalization
  - True low-rank NMF / MCR-ALS and Adaptive Consensus Peak (heteroscedastic) dictionary
  - 1D Optimal Transport (Wasserstein W1/W2 distances, barycenters, PCoA, stratified PERMANOVA)
  - Continuous & Functional Diversity (Rao's Quadratic Entropy, continuous Hill numbers, SNR noise floor)
  - Compositional/Pareto/CLR/Hellinger feature scaling and cross-validated PLS-DA with VIP scores
  - Subject-clustered GEE transition modeling and Controls QC drift summary
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import find_peaks, peak_widths
from scipy.optimize import nnls


# ==============================================================================
# 1. Baseline Estimation (AsLS & arPLS)
# ==============================================================================

def _second_diff_penalty(n: int) -> sparse.csc_matrix:
    """Construct D^T D for second-order finite differences."""
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    return (D.T @ D).tocsc()


def baseline_asls(
    y: np.ndarray,
    lam: float = 1e6,
    p: float = 0.01,
    n_iter: int = 12,
) -> np.ndarray:
    """
    Asymmetric Least Squares (Eilers & Boelens, 2005) baseline estimation.
    Fits a smooth baseline underneath positive peaks in O(N) per iteration.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 5:
        return np.zeros_like(y)
    DTD = _second_diff_penalty(n)
    w = np.ones(n, dtype=float)
    z = y.copy()
    for _ in range(int(max(1, n_iter))):
        W = sparse.diags(w, 0, shape=(n, n), format="csc")
        Z = W + lam * DTD
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1.0 - p) * (y <= z)
    return z


def baseline_arpls(
    y: np.ndarray,
    lam: float = 1e6,
    ratio: float = 1e-3,
    n_iter: int = 20,
) -> np.ndarray:
    """
    Asymmetrically Reweighted Penalized Least Squares (Baek et al., 2015).
    Automatically adapts weights from the negative residual distribution (noise floor).
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 5:
        return np.zeros_like(y)
    DTD = _second_diff_penalty(n)
    w = np.ones(n, dtype=float)
    z = y.copy()
    for _ in range(int(max(1, n_iter))):
        W = sparse.diags(w, 0, shape=(n, n), format="csc")
        z = spsolve(W + lam * DTD, w * y)
        d = y - z
        dn = d[d < 0]
        if dn.size < 3:
            break
        m = float(np.mean(dn))
        s = float(np.std(dn)) + 1e-12
        # Logistic weight: ~1 for baseline/noise, ~0 for positive peaks
        arg = np.clip(2.0 * (d - (2.0 * s - m)) / s, -50.0, 50.0)
        w_new = 1.0 / (1.0 + np.exp(arg))
        if np.linalg.norm(w_new - w) / (np.linalg.norm(w) + 1e-12) < ratio:
            break
        w = w_new
    return z


# ==============================================================================
# 2. CE Physics Corrections & Normalization (Velocity, Jacobian, PQN, L1)
# ==============================================================================

def ce_velocity_correction(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Correct CE fluorescence intensity for migration-time velocity bias:
    slower-migrating analytes spend longer in the detection window, inflating
    raw time-domain peak area by a factor proportional to t_m.
    Divides by t / median(t) so intensity scale remains comparable.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    pos = t[t > 0]
    if pos.size == 0:
        return y.copy()
    t_ref = float(np.median(pos))
    t_safe = np.where(t > 1e-6, t, t_ref)
    return y * (t_ref / t_safe)


def time_to_mobility_axis(t: np.ndarray, t_floor: Optional[float] = None) -> np.ndarray:
    """
    Map migration time t_m > 0 to a strictly increasing effective-mobility-linear
    coordinate u = (1/t_min - 1/t) / (1/t_min - 1/t_max) in [0, 1].
    EOF drift (additive in mobility 1/t) becomes a linear translation in u.

    IMPORTANT: Guards against the t -> 0 singularity! If t starts near 0 (e.g. 0.008 min),
    1/t_min blows up and crushes the entire electropherogram into [0.99, 1.0].
    We enforce t_min >= t_floor (default max(min_positive_t, 0.5 min)).
    """
    t = np.asarray(t, dtype=float)
    pos = t[t > 1e-6]
    if pos.size < 2:
        return t.copy()
    t_max = float(np.max(pos))
    min_guard = float(t_floor) if (t_floor is not None and t_floor > 0) else max(float(np.min(pos)), min(0.5, 0.05 * t_max))
    t_min = max(float(np.min(pos)), min_guard)
    if t_max <= t_min:
        return (t - float(np.min(t))) / max(1e-12, float(np.max(t) - np.min(t)))
    t_safe = np.clip(t, t_min, None)
    u = (1.0 / t_min - 1.0 / t_safe) / (1.0 / t_min - 1.0 / t_max)
    return u


def jacobian_area_preserve(
    t: np.ndarray,
    y: np.ndarray,
    tau: np.ndarray,
    normalize_scale: bool = True,
) -> np.ndarray:
    """
    Preserve peak area under time warping t -> tau(t):
      I_new(tau) * d(tau) = I(t) * dt  =>  I_new(tau) = I(t) * |dt / d(tau)|
    When normalize_scale=True, divides Jacobian by its median so overall amplitude
    stays in the same visual range while relative peak areas across the trace are exact.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if t.size < 3:
        return y.copy()
    dt = np.gradient(t)
    dtau = np.gradient(tau)
    eps = max(1e-12, float(np.nanmedian(np.abs(dtau))) * 1e-4)
    jac = np.abs(dt) / np.maximum(np.abs(dtau), eps)
    # Clip extreme edge artifacts
    med_j = float(np.nanmedian(jac)) if np.isfinite(jac).any() else 1.0
    if med_j <= 0:
        med_j = 1.0
    jac = np.clip(jac, 0.1 * med_j, 10.0 * med_j)
    if normalize_scale:
        jac = jac / med_j
    return y * jac


def normalize_pqn(by_sample: Dict[str, pd.DataFrame], eps: float = 1e-9) -> Tuple[Dict[str, pd.DataFrame], Dict[str, float]]:
    """
    Probabilistic Quotient Normalization (Dieterle et al., 2006).
    1. L1-normalize each trace to a common scale.
    2. Compute median reference spectrum across samples.
    3. For each sample, compute the median quotient over active signal points
       (above 5% of reference max) and divide the original trace by that quotient.
    """
    names = list(by_sample.keys())
    if not names:
        return {}, {}
    base_t = by_sample[names[0]]["time"].to_numpy(dtype=float)
    Y = np.vstack([
        np.interp(base_t, df["time"].to_numpy(dtype=float), df["intensity"].to_numpy(dtype=float))
        for df in by_sample.values()
    ])
    Y_pos = np.clip(Y, 0.0, None)
    areas = np.trapz(Y_pos, base_t, axis=1)
    areas = np.where(areas > eps, areas, 1.0)
    Y_l1 = Y_pos / areas[:, None]
    ref = np.median(Y_l1, axis=0)
    active = ref > (0.05 * float(np.max(ref)) + eps)
    if np.sum(active) < 5:
        active = ref > eps

    out: Dict[str, pd.DataFrame] = {}
    factors: Dict[str, float] = {}
    for i, nm in enumerate(names):
        if np.any(active):
            q = np.median(Y_l1[i, active] / np.maximum(ref[active], eps))
        else:
            q = 1.0
        scale = float(areas[i] * max(q, eps))
        factors[nm] = scale
        df = by_sample[nm]
        out[nm] = pd.DataFrame({
            "time": df["time"].to_numpy(dtype=float),
            "intensity": df["intensity"].to_numpy(dtype=float) / scale,
        })
    return out, factors


def normalize_total_area(by_sample: Dict[str, pd.DataFrame], eps: float = 1e-9) -> Tuple[Dict[str, pd.DataFrame], Dict[str, float]]:
    """Normalize each electropherogram by its total non-negative trapezoidal AUC."""
    out: Dict[str, pd.DataFrame] = {}
    factors: Dict[str, float] = {}
    for nm, df in by_sample.items():
        t = df["time"].to_numpy(dtype=float)
        y = df["intensity"].to_numpy(dtype=float)
        auc = float(np.trapz(np.clip(y, 0.0, None), t))
        scale = auc if auc > eps else 1.0
        factors[nm] = scale
        out[nm] = pd.DataFrame({"time": t, "intensity": y / scale})
    return out, factors


# ==============================================================================
# 3. Automatic Elastic Alignment (Correlation Optimized Warping - COW)
# ==============================================================================

def _cow_align_single(
    ref_y: np.ndarray,
    sig_y: np.ndarray,
    n_segments: int = 20,
    max_slack: int = 4,
) -> Tuple[np.ndarray, float]:
    """
    1D Correlation Optimized Warping (Nielsen et al., 1998) on a uniform grid.
    Returns (warped_indices_in_0_to_1, distortion_score).
    """
    n = ref_y.size
    n_seg = max(3, min(int(n_segments), n // 10))
    seg_len = n // n_seg
    slack = max(1, min(int(max_slack), seg_len // 2))

    # Segment boundaries on reference
    ref_bounds = np.linspace(0, n - 1, n_seg + 1, dtype=int)
    # Candidate node positions on sample for each boundary k
    # Dynamic programming: F[k, idx] = best cumulative correlation up to boundary k
    # Keep candidate window around ref_bounds[k] bounded by cumulative slack
    max_cum = min(n // 4, slack * n_seg // 2 + slack)
    cand_lists = []
    for k in range(n_seg + 1):
        if k == 0:
            cand_lists.append(np.array([0], dtype=int))
        elif k == n_seg:
            cand_lists.append(np.array([n - 1], dtype=int))
        else:
            lo = max(1, ref_bounds[k] - max_cum)
            hi = min(n - 2, ref_bounds[k] + max_cum)
            # Subsample candidates if huge so DP stays instantaneous
            step = max(1, (hi - lo) // 24)
            cand_lists.append(np.arange(lo, hi + 1, step, dtype=int))

    F = [np.full(len(c), -1e18, dtype=float) for c in cand_lists]
    back = [np.zeros(len(c), dtype=int) for c in cand_lists]
    F[0][0] = 0.0

    # Pre-normalize reference segments
    ref_segs = []
    for k in range(n_seg):
        r = ref_y[ref_bounds[k]:ref_bounds[k + 1] + 1]
        r_c = r - np.mean(r)
        r_norm = np.linalg.norm(r_c) + 1e-12
        ref_segs.append((r_c / r_norm, r.size))

    for k in range(1, n_seg + 1):
        prev_cands = cand_lists[k - 1]
        curr_cands = cand_lists[k]
        r_unit, r_len = ref_segs[k - 1]
        min_len = max(2, int((ref_bounds[k] - ref_bounds[k - 1]) * 0.6))
        max_len = int((ref_bounds[k] - ref_bounds[k - 1]) * 1.4) + slack + 2

        for j, c_pos in enumerate(curr_cands):
            best_val = -1e18
            best_i = 0
            for i, p_pos in enumerate(prev_cands):
                seg_w = c_pos - p_pos
                if seg_w < min_len or seg_w > max_len:
                    continue
                if F[k - 1][i] < -1e17:
                    continue
                # Linearly resample sample segment [p_pos, c_pos] to r_len
                s_idx = np.linspace(p_pos, c_pos, r_len)
                s_seg = np.interp(s_idx, np.arange(n), sig_y)
                s_c = s_seg - np.mean(s_seg)
                s_norm = np.linalg.norm(s_c) + 1e-12
                corr = float(np.dot(r_unit, s_c / s_norm))
                # Mild smoothness penalty against extreme local stretching
                ratio = seg_w / max(1.0, float(ref_bounds[k] - ref_bounds[k - 1]))
                pen = 0.05 * (ratio - 1.0) ** 2
                val = F[k - 1][i] + corr - pen
                if val > best_val:
                    best_val = val
                    best_i = i
            F[k][j] = best_val
            back[k][j] = best_i

    # Backtrack optimal sample boundary positions
    opt_sample_bounds = np.zeros(n_seg + 1, dtype=int)
    idx = 0
    opt_sample_bounds[n_seg] = cand_lists[n_seg][idx]
    for k in range(n_seg, 0, -1):
        idx = back[k][idx]
        opt_sample_bounds[k - 1] = cand_lists[k - 1][idx]

    # Map sample index -> reference pseudotime in [0, 1]
    ref_pt = ref_bounds / float(n - 1)
    samp_pt = opt_sample_bounds / float(n - 1)
    # Ensure strictly increasing
    for k in range(1, len(samp_pt)):
        if samp_pt[k] <= samp_pt[k - 1]:
            samp_pt[k] = samp_pt[k - 1] + 1e-6
    samp_pt = (samp_pt - samp_pt[0]) / max(1e-12, samp_pt[-1] - samp_pt[0])

    u_grid = np.linspace(0.0, 1.0, n)
    warped_tau = np.interp(u_grid, samp_pt, ref_pt)
    # Warping distortion: mean absolute deviation of local stretch from 1.0
    d_ref = np.diff(ref_pt)
    d_samp = np.diff(samp_pt)
    distortion = float(np.mean(np.abs(d_samp / np.maximum(d_ref, 1e-9) - 1.0)))
    return warped_tau, distortion


def auto_cow_align(
    by_sample: Dict[str, pd.DataFrame],
    ref_sample: Optional[str] = None,
    n_segments: int = 20,
    max_slack: int = 2,
    use_mobility: bool = True,
    exclude_early_min: float = 4.0,
    grid_size: int = 600,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Automatic elastic alignment via COW (optionally in 1/t mobility space).
    Excludes early instrument-jump region (t < exclude_early_min) from warping
    so COW segments and 1/t_m mobility coordinates operate strictly on real signal.
    Returns:
      - pseudotimes_df: DataFrame (rows=original timepoints, cols=samples) in [0, 1]
      - distortion_by_sample: dict of warping distortion QC scores per sample
    """
    names = list(by_sample.keys())
    if not names:
        return pd.DataFrame(), {}
    base_df = by_sample[names[0]]
    t_orig = base_df["time"].to_numpy(dtype=float)

    t_cut = float(max(0.0, exclude_early_min))
    if t_cut >= float(np.max(t_orig)):
        t_cut = 0.0

    def _to_u(t_arr: np.ndarray) -> np.ndarray:
        mask = t_arr >= t_cut
        t_valid = t_arr[mask] if np.sum(mask) >= 5 else t_arr
        t_lo = float(np.min(t_valid))
        t_hi = float(np.max(t_valid))
        if use_mobility and t_lo > 0:
            t_floor = max(t_lo, 0.5)
            t_safe = np.clip(t_arr, t_floor, None)
            u = (1.0 / t_floor - 1.0 / t_safe) / max(1e-12, (1.0 / t_floor - 1.0 / max(t_hi, t_floor + 1e-6)))
            # Points before t_cut get mapped smoothly < 0 so they fall outside [0, 1]
            if np.any(t_arr < t_cut):
                slope = 1.0 / max(1e-12, t_hi - t_lo)
                u = np.where(t_arr < t_cut, (t_arr - t_cut) * slope, u)
            return u
        else:
            return (t_arr - t_lo) / max(1e-12, t_hi - t_lo)

    u_grid = np.linspace(0.0, 1.0, int(grid_size))

    # Resample all traces on [t_cut, t_max] (asinh-compressed for peak-shape correlation robustness)
    Y_grid = {}
    for nm in names:
        df = by_sample[nm]
        t_s = df["time"].to_numpy(dtype=float)
        y_s = df["intensity"].to_numpy(dtype=float)
        u_s = _to_u(t_s)
        valid = u_s >= 0.0
        if np.sum(valid) >= 5:
            y_resamp = np.interp(u_grid, u_s[valid], y_s[valid])
        else:
            y_resamp = np.interp(u_grid, u_s, y_s)
        Y_grid[nm] = np.arcsinh(np.clip(y_resamp, 0.0, None))

    if ref_sample and ref_sample in Y_grid:
        ref_y = Y_grid[ref_sample]
    else:
        # Consensus median template
        ref_y = np.median(np.vstack(list(Y_grid.values())), axis=0)

    P_cols: Dict[str, np.ndarray] = {}
    distortions: Dict[str, float] = {}
    for nm in names:
        if ref_sample and nm == ref_sample:
            tau_grid = u_grid.copy()
            dist = 0.0
        else:
            tau_grid, dist = _cow_align_single(ref_y, Y_grid[nm], n_segments=n_segments, max_slack=max_slack)
        t_s = by_sample[nm]["time"].to_numpy(dtype=float)
        u_s = _to_u(t_s)
        # Preserve negative pseudotime for excluded early-run points (< t_cut) so they stay outside [0, 1]
        tau_s = np.interp(u_s, u_grid, tau_grid)
        tau_s = np.where(u_s < 0.0, u_s, tau_s)
        P_cols[nm] = tau_s
        distortions[nm] = dist

    P = pd.DataFrame(P_cols, index=base_df.index)
    return P, distortions


# ==============================================================================
# 4. Shared Grid Helper, True NMF / MCR-ALS, and Adaptive Consensus Peak Dict
# ==============================================================================

def traces_to_common_grid(
    pseudotimes_df: pd.DataFrame,
    norm_df: pd.DataFrame,
    *,
    mask_range: Tuple[float, float] = (0.0, 1.0),
    grid_size: int = 500,
    rows_are_traces: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Resample aligned traces onto a uniform pseudotime grid in mask_range."""
    P = pseudotimes_df.values if rows_are_traces else pseudotimes_df.values.T
    Y = norm_df.values if rows_are_traces else norm_df.values.T
    names = list(map(str, (pseudotimes_df.index if rows_are_traces else pseudotimes_df.columns).astype(str)))
    lo, hi = float(mask_range[0]), float(mask_range[1])
    if lo >= hi:
        lo, hi = 0.0, 1.0
    grid = np.linspace(lo, hi, int(grid_size))
    X = np.zeros((len(names), grid.size), dtype=float)
    for i in range(len(names)):
        t = P[i].astype(float)
        y = Y[i].astype(float)
        m = np.isfinite(t) & np.isfinite(y)
        if np.sum(m) < 2:
            continue
        t_m, y_m = t[m], y[m]
        order = np.argsort(t_m)
        t_m, y_m = t_m[order], y_m[order]
        uniq_t, uniq_idx = np.unique(t_m, return_index=True)
        X[i] = np.interp(grid, uniq_t, y_m[uniq_idx], left=0.0, right=0.0)
    X = np.clip(X, 0.0, None)
    return grid, X, names


def fit_true_nmf_mcr_als(
    pseudotimes_df: pd.DataFrame,
    norm_df: pd.DataFrame,
    *,
    n_components: int = 8,
    grid_size: int = 500,
    mask_range: Tuple[float, float] = (0.0, 1.0),
    l1_ratio: float = 0.1,
    alpha_W: float = 0.0,
    rows_are_traces: bool = False,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """
    True Low-Rank Non-Negative Matrix Factorization / Curve Resolution (MCR-style).
    Decomposes aligned matrix X (N_samples x T_grid) ~ W (N x R) @ H (R x T):
      - W_df: sample motif loadings (N x R)
      - H_motifs: learned non-negative spectral motif waveforms (R x T)
      - grid: pseudotime grid (T,)
      - r2: fraction of variance / Frobenius energy explained
    """
    from sklearn.decomposition import NMF

    grid, X, names = traces_to_common_grid(
        pseudotimes_df, norm_df, mask_range=mask_range, grid_size=grid_size, rows_are_traces=rows_are_traces
    )
    r_eff = max(2, min(int(n_components), X.shape[0], X.shape[1]))
    init_method = "nndsvda" if r_eff <= min(X.shape) else "random"
    model = NMF(
        n_components=r_eff,
        init=init_method,
        solver="cd",
        max_iter=1500,
        alpha_W=float(alpha_W),
        l1_ratio=float(l1_ratio),
        random_state=random_state,
    )
    W = model.fit_transform(X)
    H = model.components_

    # Normalize each motif waveform to unit L2 norm so W carries comparable scale
    h_norms = np.linalg.norm(H, axis=1, keepdims=True)
    h_norms = np.where(h_norms > 1e-12, h_norms, 1.0)
    H = H / h_norms
    W = W * h_norms.T

    # Order motifs by their peak pseudotime center for interpretability
    peak_centers = grid[np.argmax(H, axis=1)]
    order = np.argsort(peak_centers)
    H = H[order]
    W = W[:, order]
    peak_centers = peak_centers[order]

    X_hat = W @ H
    denom = float(np.sum(X ** 2)) + 1e-12
    r2 = float(1.0 - np.sum((X - X_hat) ** 2) / denom)

    cols = [f"motif_{k+1:02d}_pt{peak_centers[k]:.2f}" for k in range(r_eff)]
    W_df = pd.DataFrame(W, index=names, columns=cols)
    return W_df, H, grid, r2


def fit_consensus_emg_dictionary(
    pseudotimes_df: pd.DataFrame,
    norm_df: pd.DataFrame,
    *,
    max_peaks: int = 80,
    prominence_snr: float = 3.0,
    detection_mode: str = "asinh_snr",
    mask_range: Tuple[float, float] = (0.0, 1.0),
    grid_size: int = 600,
    l2: float = 1e-4,
    rows_are_traces: bool = False,
) -> Tuple[pd.DataFrame, callable, np.ndarray, np.ndarray]:
    """
    Adaptive Consensus Peak Dictionary with heteroscedastic peak widths:
      - detection_mode='asinh_snr' (recommended): 98th-percentile + max envelope
        compressed via arcsinh so minor peaks (50-100x smaller than giant peaks)
        and subgroup-specific peaks are detected cleanly using local SNR.
      - detection_mode='second_deriv': negative Savitzky-Golay 2nd derivative
        on the arcsinh envelope to capture minor peaks and unresolved shoulders.
      - detection_mode='linear_snr': linear envelope SNR detection.
    """
    from scipy.signal import savgol_filter

    grid, X, names = traces_to_common_grid(
        pseudotimes_df, norm_df, mask_range=mask_range, grid_size=grid_size, rows_are_traces=rows_are_traces
    )
    # High-percentile envelope preserves rare subgroup-specific peaks
    envelope = 0.5 * np.percentile(X, 98, axis=0) + 0.5 * np.max(X, axis=0)
    # Remove any flat floor (e.g. legacy +1.0 offset) before peak detection
    env_floor = float(np.percentile(envelope, 5))
    env_pos = np.clip(envelope - env_floor, 0.0, None)

    if detection_mode == "asinh_snr":
        # Scale by median positive signal so asinh gives balanced compression of small vs large peaks
        med_scale = float(np.median(env_pos[env_pos > 0])) if np.any(env_pos > 0) else 1.0
        med_scale = max(med_scale, 1e-9)
        sig_det = np.arcsinh(env_pos / med_scale)
        sigma_n = estimate_noise_sigma(sig_det)
        prom = max(prominence_snr * sigma_n, 0.015)
        peaks, props = find_peaks(sig_det, prominence=prom, distance=3)
    elif detection_mode == "second_deriv":
        med_scale = float(np.median(env_pos[env_pos > 0])) if np.any(env_pos > 0) else 1.0
        sig_asinh = np.arcsinh(env_pos / max(med_scale, 1e-9))
        # Negative 2nd derivative peaks correspond to both isolated peaks and shoulders
        neg_d2 = -savgol_filter(sig_asinh, window_length=11, polyorder=3, deriv=2)
        neg_d2 = np.clip(neg_d2, 0.0, None)
        sigma_n = estimate_noise_sigma(neg_d2)
        prom = max(prominence_snr * sigma_n, 0.005 * float(np.ptp(neg_d2)))
        peaks, props = find_peaks(neg_d2, prominence=prom, distance=3)
        sig_det = sig_asinh
    else:
        sigma_n = estimate_noise_sigma(env_pos)
        prom = max(prominence_snr * sigma_n, 0.0005 * float(np.ptp(env_pos)))
        peaks, props = find_peaks(env_pos, prominence=prom, distance=3)
        sig_det = env_pos

    if peaks.size == 0:
        centers = np.linspace(grid[0], grid[-1], 20)
        sigmas = np.full_like(centers, (grid[-1] - grid[0]) / 40.0)
    else:
        if peaks.size > max_peaks:
            top = np.argsort(props["prominences"])[::-1][:max_peaks]
            peaks = np.sort(peaks[top])
        widths_pts, _, _, _ = peak_widths(sig_det, peaks, rel_height=0.5)
        dt = float(grid[1] - grid[0])
        centers = grid[peaks]
        sigmas = np.clip((widths_pts * dt) / 2.355, 1.5 * dt, 0.05 * (grid[-1] - grid[0]))

    def Phi(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float).ravel()
        return np.exp(-0.5 * ((t[:, None] - centers[None, :]) / sigmas[None, :]) ** 2)

    A_grid = Phi(grid)
    K = centers.size
    if l2 > 0:
        A_aug = np.vstack([A_grid, np.sqrt(float(l2)) * np.eye(K)])
        z_pad = np.zeros(K, dtype=float)
    else:
        A_aug = A_grid
        z_pad = None

    H = np.zeros((len(names), K), dtype=float)
    for i in range(len(names)):
        b = np.concatenate([X[i], z_pad]) if z_pad is not None else X[i]
        H[i], _ = nnls(A_aug, b)

    cols = [f"peak_{k+1:02d}_pt{centers[k]:.3f}" for k in range(K)]
    H_df = pd.DataFrame(H, index=names, columns=cols)
    return H_df, Phi, centers, sigmas


# ==============================================================================
# 5. 1D Optimal Transport (Wasserstein), Barycenters, PCoA, & PERMANOVA
# ==============================================================================

def pairwise_wasserstein_1d(
    grid: np.ndarray,
    Y_mat: np.ndarray,
    p: int = 1,
    n_quantiles: int = 250,
) -> np.ndarray:
    """
    Exact pairwise 1D Wasserstein-p (Earth Mover's) distance matrix between
    non-negative electropherograms on a common grid.
    For 1D distributions, W_p(mu, nu) = (integral_0^1 |F_mu^{-1}(q) - F_nu^{-1}(q)|^p dq)^{1/p}.
    """
    n = Y_mat.shape[0]
    q_grid = np.linspace(0.0, 1.0, int(n_quantiles))
    Q = np.zeros((n, q_grid.size), dtype=float)
    eps = 1e-12
    for i in range(n):
        w = np.clip(Y_mat[i], 0.0, None)
        s = float(np.sum(w))
        if s <= eps:
            Q[i] = np.linspace(grid[0], grid[-1], q_grid.size)
            continue
        cdf = np.cumsum(w) / s
        cdf = np.clip(cdf, 0.0, 1.0)
        cdf[0] = 0.0
        cdf[-1] = 1.0
        Q[i] = np.interp(q_grid, cdf, grid)

    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        diff = np.abs(Q[i + 1:] - Q[i])
        if p == 1:
            d = np.mean(diff, axis=1)
        else:
            d = (np.mean(diff ** p, axis=1)) ** (1.0 / p)
        D[i, i + 1:] = d
        D[i + 1:, i] = d
    return D


def wasserstein_barycenter_1d(
    grid: np.ndarray,
    Y_mat: np.ndarray,
    n_quantiles: int = 400,
) -> np.ndarray:
    """
    Compute the exact 1D Wasserstein-2 barycenter (sharp group-average trace
    that preserves peak sharpness instead of smearing shifted peaks).
    """
    if Y_mat.shape[0] == 0:
        return np.zeros_like(grid)
    if Y_mat.shape[0] == 1:
        return Y_mat[0].copy()

    q_grid = np.linspace(0.0, 1.0, int(n_quantiles))
    Q = []
    areas = []
    eps = 1e-12
    for i in range(Y_mat.shape[0]):
        w = np.clip(Y_mat[i], 0.0, None)
        area = float(np.trapz(w, grid))
        s = float(np.sum(w))
        if s <= eps:
            continue
        areas.append(area)
        cdf = np.cumsum(w) / s
        cdf[0] = 0.0
        cdf[-1] = 1.0
        Q.append(np.interp(q_grid, cdf, grid))

    if not Q:
        return np.zeros_like(grid)

    mean_Q = np.mean(np.vstack(Q), axis=0)
    # Invert mean quantile function to CDF on grid, then differentiate to density
    bary_cdf = np.interp(grid, mean_Q, q_grid, left=0.0, right=1.0)
    density = np.gradient(bary_cdf, grid)
    density = np.clip(density, 0.0, None)
    # Rescale to median group AUC so visual scale matches raw traces
    d_area = float(np.trapz(density, grid))
    if d_area > eps:
        density = density * (float(np.median(areas)) / d_area)
    return density


def pcoa_from_distance_matrix(D: np.ndarray, n_components: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Classical Multidimensional Scaling (PCoA) from a symmetric distance matrix."""
    n = D.shape[0]
    if n < 2:
        return np.zeros((n, n_components)), np.zeros(n_components)
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    pos_vals = np.maximum(eigvals, 0.0)
    total_pos = float(np.sum(pos_vals)) + 1e-12
    k = min(int(n_components), n)
    coords = eigvecs[:, :k] * np.sqrt(pos_vals[:k])[None, :]
    var_exp = pos_vals[:k] / total_pos
    return coords, var_exp


def permanova(
    D: np.ndarray,
    groups: Sequence[str],
    *,
    n_perm: int = 999,
    strata: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> Dict[str, float]:
    """
    PERMANOVA (Anderson, 2001) on a distance matrix D.
    Supports optional `strata` (e.g., Patient ID) to restrict permutations within subjects.
    """
    g = np.asarray(groups)
    n = g.size
    unique_g = np.unique(g)
    a = unique_g.size
    if a < 2 or n <= a:
        return {"pseudo_F": np.nan, "R2": np.nan, "p_value": np.nan, "n_perm": 0}

    D2 = D ** 2
    ss_t = float(np.sum(D2)) / (2.0 * n)
    if ss_t <= 1e-15:
        return {"pseudo_F": 0.0, "R2": 0.0, "p_value": 1.0, "n_perm": 0}

    def _calc_f_r2(labels: np.ndarray) -> Tuple[float, float]:
        ss_w = 0.0
        for grp in unique_g:
            idx = np.where(labels == grp)[0]
            if idx.size > 0:
                ss_w += float(np.sum(D2[np.ix_(idx, idx)])) / (2.0 * idx.size)
        ss_a = max(0.0, ss_t - ss_w)
        r2 = ss_a / ss_t
        denom = ss_w / max(1, (n - a))
        f_stat = (ss_a / max(1, (a - 1))) / denom if denom > 1e-15 else 0.0
        return f_stat, r2

    f_obs, r2_obs = _calc_f_r2(g)
    rng = np.random.default_rng(seed)

    if strata is not None:
        st = np.asarray(strata)
        strata_indices = [np.where(st == s)[0] for s in np.unique(st)]
    else:
        strata_indices = None

    ge_count = 0
    for _ in range(int(n_perm)):
        if strata_indices is None:
            g_perm = rng.permutation(g)
        else:
            g_perm = g.copy()
            for idxs in strata_indices:
                if idxs.size > 1:
                    g_perm[idxs] = rng.permutation(g_perm[idxs])
        f_p, _ = _calc_f_r2(g_perm)
        if f_p >= f_obs - 1e-12:
            ge_count += 1

    p_val = float((ge_count + 1) / (int(n_perm) + 1))
    return {"pseudo_F": float(f_obs), "R2": float(r2_obs), "p_value": p_val, "n_perm": int(n_perm)}


# ==============================================================================
# 6. Continuous & Functional Diversity + SNR Noise Floor
# ==============================================================================

def estimate_noise_sigma(y: np.ndarray) -> float:
    """
    Robust high-frequency noise standard deviation via MAD of first differences
    (equivalent to Haar wavelet level-1 detail coefficient estimator).
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size < 4:
        return 0.0
    dy = np.diff(y)
    mad = float(np.median(np.abs(dy - np.median(dy))))
    return mad / (np.sqrt(2.0) * 0.67448975)


def continuous_diversity_metrics(
    x: np.ndarray,
    y: np.ndarray,
    roi: Tuple[float, float] = (0.0, 1.0),
    n_bins: int = 200,
) -> Dict[str, float]:
    """
    Threshold-free continuous & functional diversity metrics directly on a trace:
      - continuous_shannon: Shannon entropy on normalized binned density p(tau)
      - continuous_hill_q1: exp(H) / n_bins * 100 (% effective support)
      - continuous_hill_q2: (1 / sum(p^2)) / n_bins * 100
      - rao_quadratic_entropy: sum_{i,j} p_i p_j |tau_i - tau_j| (migration-distance-aware!)
      - noise_sigma: estimated high-frequency noise floor
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    lo, hi = float(roi[0]), float(roi[1])
    if hi <= lo:
        lo, hi = 0.0, 1.0
    m = (x >= lo) & (x <= hi) & np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 4:
        return {
            "continuous_shannon": 0.0,
            "continuous_hill_q1_pct": 0.0,
            "continuous_hill_q2_pct": 0.0,
            "rao_quadratic_entropy": 0.0,
            "noise_sigma": 0.0,
        }

    xm, ym = x[m], np.clip(y[m], 0.0, None)
    sigma_n = estimate_noise_sigma(ym)

    grid = np.linspace(lo, hi, int(n_bins))
    yg = np.interp(grid, xm, ym)
    total = float(np.sum(yg))
    if total <= 1e-12:
        return {
            "continuous_shannon": 0.0,
            "continuous_hill_q1_pct": 0.0,
            "continuous_hill_q2_pct": 0.0,
            "rao_quadratic_entropy": 0.0,
            "noise_sigma": float(sigma_n),
        }

    p = yg / total
    p_pos = p[p > 0]
    H = float(-np.sum(p_pos * np.log(p_pos)))
    q1_pct = float(np.exp(H) / n_bins * 100.0)
    q2_pct = float((1.0 / np.sum(p * p)) / n_bins * 100.0)

    # Rao's quadratic entropy with distance d(i, j) = |tau_i - tau_j|
    dist_mat = np.abs(grid[:, None] - grid[None, :])
    rao_q = float(p @ dist_mat @ p)

    return {
        "continuous_shannon": H,
        "continuous_hill_q1_pct": q1_pct,
        "continuous_hill_q2_pct": q2_pct,
        "rao_quadratic_entropy": rao_q,
        "noise_sigma": float(sigma_n),
    }


# ==============================================================================
# 7. Compositional Feature Scaling & Cross-Validated PLS-DA + VIP
# ==============================================================================

def prepare_features_v3(
    H_df: pd.DataFrame,
    *,
    row_norm: str = "l1",
    scaling: str = "pareto",
) -> np.ndarray:
    """
    Prepare (samples x features) matrix with CE/compositional-appropriate scaling:
      - scaling='pareto': mean-center, divide by sqrt(std) (prevents amplifying noise bases)
      - scaling='clr': Centered Log-Ratio transform on L1 compositions (Aitchison geometry)
      - scaling='hellinger': square-root of L1 compositions (mean-centered)
      - scaling='zscore': legacy StandardScaler
      - scaling='none': mean-centered only
    """
    from sklearn.preprocessing import StandardScaler, normalize as _normalize

    X = np.clip(H_df.values.astype(float), 0.0, None)
    if row_norm == "l1":
        X = _normalize(X, norm="l1")
    elif row_norm == "l2":
        X = _normalize(X, norm="l2")

    if scaling == "clr":
        # Multiplicative pseudocount based on smallest positive entry
        pos = X[X > 0]
        pseudo = (0.5 * float(np.min(pos))) if pos.size > 0 else 1e-6
        X_pos = np.where(X > 0, X, pseudo)
        log_X = np.log(X_pos)
        X_clr = log_X - np.mean(log_X, axis=1, keepdims=True)
        return X_clr - np.mean(X_clr, axis=0, keepdims=True)
    elif scaling == "hellinger":
        X_h = np.sqrt(np.clip(X, 0.0, None))
        return X_h - np.mean(X_h, axis=0, keepdims=True)
    elif scaling == "pareto":
        mean = np.mean(X, axis=0, keepdims=True)
        std = np.std(X, axis=0, keepdims=True)
        denom = np.sqrt(std)
        denom = np.where(denom > 1e-12, denom, 1.0)
        return (X - mean) / denom
    elif scaling == "zscore":
        return StandardScaler(with_mean=True, with_std=True).fit_transform(X)
    else:
        return X - np.mean(X, axis=0, keepdims=True)


def compute_plsda_vip(pls_model) -> np.ndarray:
    """
    Compute Variable Importance in Projection (VIP) scores for a fitted
    sklearn PLSRegression model. Features with VIP > 1.0 are above-average drivers.
    """
    T = pls_model.x_scores_          # (n, A)
    W = pls_model.x_weights_         # (p, A)
    Q = pls_model.y_loadings_        # (m, A)
    p, A = W.shape
    s = np.diag(T.T @ T @ Q.T @ Q).reshape(A,)
    total_s = float(np.sum(s)) + 1e-12
    w_norm = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    vip = np.sqrt(p * (w_norm ** 2 @ s) / total_s)
    return vip


def validated_plsda(
    X: np.ndarray,
    y_labels: Sequence[str],
    *,
    n_components: int = 2,
    n_splits: int = 5,
    groups: Optional[Sequence[str]] = None,
    n_perm: int = 40,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Fit and cross-validate PLS-DA (with optional Subject GroupKFold), returning:
      - scores, vip, r2y, q2, cv_accuracy, perm_p_value, model
    """
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import StratifiedKFold, GroupKFold

    y_arr = np.asarray(y_labels)
    unique_cls = sorted(np.unique(y_arr).tolist())
    n_cls = len(unique_cls)
    n_samples = X.shape[0]
    if n_cls < 2 or n_samples < 4:
        return {"error": "Need at least 2 classes and 4 samples."}

    cls_to_idx = {c: i for i, c in enumerate(unique_cls)}
    y_int = np.array([cls_to_idx[c] for c in y_arr], dtype=int)
    Y_oh = np.zeros((n_samples, n_cls), dtype=float)
    Y_oh[np.arange(n_samples), y_int] = 1.0

    n_comp_eff = max(1, min(int(n_components), X.shape[1], n_samples - 2))
    pls_full = PLSRegression(n_components=n_comp_eff)
    pls_full.fit(X, Y_oh)
    scores_full = pls_full.transform(X)
    Y_hat_full = pls_full.predict(X)
    ss_tot = float(np.sum((Y_oh - np.mean(Y_oh, axis=0, keepdims=True)) ** 2)) + 1e-12
    r2y = float(1.0 - np.sum((Y_oh - Y_hat_full) ** 2) / ss_tot)
    vip = compute_plsda_vip(pls_full)

    def _run_cv(y_int_cur: np.ndarray, Y_oh_cur: np.ndarray) -> Tuple[float, float]:
        if groups is not None:
            g_arr = np.asarray(groups)
            n_g = len(np.unique(g_arr))
            k_eff = max(2, min(int(n_splits), n_g))
            splitter = GroupKFold(n_splits=k_eff).split(X, y_int_cur, g_arr)
        else:
            min_cls_n = int(np.min(np.bincount(y_int_cur)))
            k_eff = max(2, min(int(n_splits), min_cls_n))
            splitter = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=seed).split(X, y_int_cur)

        Y_pred_cv = np.zeros_like(Y_oh_cur)
        for tr, te in splitter:
            nc = min(n_comp_eff, len(tr) - 1, X.shape[1])
            if nc < 1:
                continue
            m = PLSRegression(n_components=nc)
            m.fit(X[tr], Y_oh_cur[tr])
            Y_pred_cv[te] = m.predict(X[te])
        press = float(np.sum((Y_oh_cur - Y_pred_cv) ** 2))
        q2_val = float(1.0 - press / ss_tot)
        acc = float(np.mean(np.argmax(Y_pred_cv, axis=1) == y_int_cur))
        return q2_val, acc

    q2, cv_acc = _run_cv(y_int, Y_oh)

    # Permutation test on Q2
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(int(n_perm)):
        perm = rng.permutation(n_samples)
        q2_p, _ = _run_cv(y_int[perm], Y_oh[perm])
        if q2_p >= q2 - 1e-12:
            ge += 1
    perm_p = float((ge + 1) / (int(n_perm) + 1))

    return {
        "scores": scores_full,
        "vip": vip,
        "r2y": r2y,
        "q2": q2,
        "cv_accuracy": cv_acc,
        "perm_p_value": perm_p,
        "model": pls_full,
        "classes": unique_cls,
    }


# ==============================================================================
# 8. Subject-Clustered GEE Transition Model & Controls QC Drift Tracker
# ==============================================================================

def fit_clustered_transition_logit(
    y: np.ndarray,
    X: np.ndarray,
    patient_ids: Sequence[str],
    dt: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Subject-clustered GEE Binomial logistic regression (Exchangeable correlation)
    to avoid repeated-measures pseudoreplication in Markov transitions.
    Optionally includes log(dt) to adjust for irregular visit intervals.
    """
    import statsmodels.api as sm

    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    pids = np.asarray(patient_ids)

    df_mod = pd.DataFrame({"y": y, "X": X, "pid": pids})
    exog_cols = ["X"]
    if dt is not None:
        dt_arr = np.asarray(dt, dtype=float)
        if np.all(np.isfinite(dt_arr)) and np.all(dt_arr > 0) and np.std(dt_arr) > 1e-9:
            df_mod["log_dt"] = np.log(dt_arr)
            exog_cols.append("log_dt")

    X_sm = sm.add_constant(df_mod[exog_cols], has_constant="add")
    has_repeats = len(np.unique(pids)) < len(pids)

    if has_repeats:
        try:
            gee = sm.GEE(
                df_mod["y"],
                X_sm,
                groups=df_mod["pid"],
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            )
            res = gee.fit()
            coef = float(res.params["X"])
            pval = float(res.pvalues["X"])
            ci = res.conf_int().loc["X"]
            if np.isfinite(coef) and np.isfinite(pval):
                test_name = "GEE-Logit (+dt)" if "log_dt" in exog_cols else "GEE-Logit (Clustered)"
                return {
                    "coef": coef,
                    "or": float(np.exp(np.clip(coef, -20, 20))),
                    "ci_lo": float(np.exp(np.clip(ci[0], -20, 20))),
                    "ci_hi": float(np.exp(np.clip(ci[1], -20, 20))),
                    "p_value": pval,
                    "test": test_name,
                }
        except Exception:
            pass

    # Fallback to standard Logit
    logit = sm.Logit(df_mod["y"], X_sm)
    res = logit.fit(disp=0)
    coef = float(res.params["X"])
    pval = float(res.pvalues["X"])
    ci = res.conf_int().loc["X"]
    test_name = "Logit (+dt)" if "log_dt" in exog_cols else "Logit"
    return {
        "coef": coef,
        "or": float(np.exp(np.clip(coef, -20, 20))),
        "ci_lo": float(np.exp(np.clip(ci[0], -20, 20))),
        "ci_hi": float(np.exp(np.clip(ci[1], -20, 20))),
        "p_value": pval,
        "test": test_name,
    }


def compute_controls_qc_summary(controls_by_sample: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Summarize retention-time drift, peak sharpness (FWHM), total AUC, and SNR
    across control electropherograms to detect capillary aging or batch drift.
    """
    rows = []
    for nm, df in controls_by_sample.items():
        t = df["time"].to_numpy(dtype=float)
        y = df["intensity"].to_numpy(dtype=float)
        if t.size < 5:
            continue
        dt = float(np.median(np.diff(t)))
        apex_i = int(np.argmax(y))
        apex_t = float(t[apex_i])
        apex_h = float(y[apex_i])
        auc = float(np.trapz(np.clip(y, 0.0, None), t))
        sigma_n = estimate_noise_sigma(y)
        snr = float(apex_h / sigma_n) if sigma_n > 1e-12 else np.nan
        try:
            w_pts, _, _, _ = peak_widths(y, [apex_i], rel_height=0.5)
            fwhm = float(w_pts[0] * dt)
        except Exception:
            fwhm = np.nan
        rows.append({
            "Control": str(nm),
            "Max Peak Time (min)": round(apex_t, 4),
            "Max Peak Height": round(apex_h, 3),
            "FWHM (min)": round(fwhm, 4) if np.isfinite(fwhm) else np.nan,
            "Total AUC": round(auc, 3),
            "Est. SNR": round(snr, 1) if np.isfinite(snr) else np.nan,
        })
    qc_df = pd.DataFrame(rows)
    if not qc_df.empty:
        med_t = float(qc_df["Max Peak Time (min)"].median())
        qc_df["RT Drift (min)"] = (qc_df["Max Peak Time (min)"] - med_t).round(4)
    return qc_df
