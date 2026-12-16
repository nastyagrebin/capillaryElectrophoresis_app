# file: app/help_content.py
"""
Plain-English contextual guide content for the CEtools V3 left-hand help sidebar.
Keys match the tab titles in app.py.
"""
from __future__ import annotations

TAB_ORDER = [
    "Upload",
    "SNR",
    "Preprocess",
    "Alignment",
    "NMF",
    "NMF Group Stats",
    "Alpha Diversity",
    "Visualization",
    "Miscellaneous",
    "Time Series",
    "Final Report",
    "HTML Export",
]

HELP_TEXT: dict[str, str] = {
    "Upload": """
### Upload & Controls Guide

**What this tab does:** Loads raw `.cdf` or `.csv` electropherograms, cleans sample names, extracts metadata from filenames, and tracks quality control (QC) across control runs.

#### Key Controls & Terms
- **Programmatic Sample Renamer:** Uses the exact same bracket syntax as the Metadata Extractor.
  - `[name]` captures a piece of the filename into a variable.
  - `[*]` skips any text you do not need.
  - Example: Pattern `[*]_[sample]_[*]-[YYYY]-[MM]-[DD].cdf` with Template `[sample]` renames every file to just its sample ID.
  - Leave the Template blank to automatically join all captured variables with `_`.
- **Manual Rename (Last Resort):** Expand this card only if a few odd filenames need hand-editing.
- **asinh transform:** Compresses huge peaks while keeping small peaks visible (behaves like linear near zero and logarithmic for large values). Display-only here—does not alter exported data.
- **Controls QC Drift Tracker:** Summarizes dominant peak retention time, **RT Drift** (shift vs. median control), **FWHM** (peak width/sharpness), **Total AUC**, and **Est. SNR** across control runs.

#### Best-Use Cases
- Use the **Controls QC Drift Tracker** to spot capillary aging (rising FWHM or drifting RT) or batch intensity drops before combining batches.
""",

    "SNR": """
### Signal-to-Noise Ratio (SNR) Guide

**What this tab does:** Quantifies trace quality by comparing peak signal height against baseline noise.

#### Key Terms
- **Signal Region (blue):** Region containing your main analyte or standard peak; records max height `S`.
- **Noise Region (gray):** Flat baseline region with no peaks; records mean `B` and standard deviation `sigma_B`.
- **SNR = (S - B) / sigma_B:** Higher is cleaner. Values below ~10 usually indicate weak signal or noisy runs.

#### Best-Use Cases
- Check SNR before preprocessing to identify failed injections or low-signal samples that should be excluded downstream.
""",

    "Preprocess": """
### Preprocessing Guide

**What this tab does:** Cleans raw electropherograms before alignment (despiking, smoothing, baseline removal, and normalization).

#### 1. Despiking & Smoothing
- **Despiking:** Removes isolated 1-point detector glitches using a rolling median and robust Z-score.
- **Savitzky-Golay (Savgol) Smoothing:** Fits a local polynomial over an odd window to reduce high-frequency noise while preserving peak height and shape.
- **Derivative order:** `0` = standard smoothed trace; `1` or `2` = first/second derivative (useful for resolving overlapping shoulders).

#### 2. Baseline Subtraction
- **arPLS (Recommended):** Automatically fits a smooth curve *underneath* peaks by estimating noise from negative residuals. Handles sloping or curved baselines without flattening peaks.
- **AsLS (Asymmetric Least Squares):** Similar smooth curve under peaks, with manual asymmetry weight `p` (smaller `p` = tighter under peaks).
- **Smoothness `log10(lambda)`:** Controls stiffness of the baseline (`5` = flexible, `6` = balanced default, `7` = very stiff).
- **Fixed Window Mean (Legacy):** Subtracts one constant number (mean of a flat tail window). Only use if your baseline is truly flat.

#### 3. Normalization & CE Physics
- **CE Velocity Correction (`I / t_m`):** Slower-migrating molecules spend more time in the detector window, artificially inflating late peak areas. Turning this on divides intensity by migration time (rescaled by median time) to correct that bias.
- **Normalize by Area / Height (Internal Standard):** Divides each trace by a spiked standard peak (e.g., Glc15). Best when a known constant standard was spiked into every sample.
- **Normalize by PQN (Probabilistic Quotient Normalization):** Compares every point in a sample to the median reference trace and divides by the *median* ratio. Corrects for urine/sample dilution **without** being fooled by 2-3 huge changing peaks.
- **Normalize by Total Area (L1):** Forces every trace to have total area = 1. Simple compositional scaling, but one giant peak will shrink all other peaks.
""",

    "Alignment": """
### Alignment Guide

**What this tab does:** Removes run-to-run migration-time shifts so the same molecule lines up at the same **pseudotime** (`0.0` to `1.0`) across all samples.

#### Key Terms & Modes
- **Align in Mobility Space (`1 / t_m`):** In CE, migration time is inversely proportional to electrophoretic mobility. Electroosmotic flow (EOF) drift is nonlinear in raw time `t_m`, but nearly a simple linear shift in `1 / t_m` space. Keep **ON** for CE data.
- **Preserve Peak Area (Jacobian `|dt/dtau|`):** Stretching or compressing the time axis changes peak widths (and therefore areas). Multiplying by the Jacobian keeps relative peak areas accurate after warping.
- **Manual Targets / Align to Reference:** Classic anchor-based PCHIP spline alignment using peaks you select with Box Select.
- **Auto Elastic (COW - Correlation Optimized Warping):** Automatically warps each trace to match a reference (or cohort median) by optimizing local segment correlations. No manual anchor clicking needed.
  - **COW Segments:** Number of pieces to split the trace into (default `20`).
  - **COW Max Slack:** How far each segment boundary is allowed to shift.
- **Warping Distortion QC:** Measures how aggressively each sample had to be stretched/compressed. Flagged high-distortion samples often indicate bad capillaries or mis-picked anchors.

#### Best-Use Cases
- Use **Auto Elastic (COW)** for fast, hands-off alignment of large cohorts or when anchor peaks are missing in some samples.
- Use **Align to Reference** when you have clear, universal internal standard landmarks across every run.
""",

    "NMF": """
### Spectral Decomposition (NMF) Guide

**What this tab does:** Converts continuous aligned electropherograms into a compact table of numerical features (loadings) for statistics, clustering, and time-series analysis.

#### Decomposition Modes
- **True Low-Rank NMF / MCR-ALS (Learned Motifs):** Learns `R` (e.g. 5-15) shared non-negative spectral signatures (**motifs**) directly from your cohort. Each motif represents a group of co-varying peaks (e.g., a chemical family or enzymatic signature).
  - *Best for:* Discovering biological modules and keeping statistical tests high-powered (8-15 tests instead of 250).
- **Adaptive Consensus Peak Dictionary (Heteroscedastic):** Automatically finds consensus peaks across the cohort with peak-specific widths (capturing natural CE peak broadening at late migration times) and fits regularized NNLS.
  - *Best for:* Peak-by-peak quantification when you want ~20-60 clean, non-redundant peak features instead of 250 overlapping bins.
- **Fixed Gaussian NNLS (Legacy, L2 Fixed):** Projects each trace onto `K` evenly spaced, equal-width Gaussians with L2 ridge regularization.
  - *Best for:* Reproducing legacy V2 analyses or fine-grained local profiling.

#### Key Parameters
- **ROI start / end:** Restricts decomposition to a pseudotime window (e.g. `0.22` to `0.80` to exclude unretained dye fronts or late tails).
- **L2 / Sparsity Penalty:** Stabilizes collinear features in NNLS / Adaptive Dictionary, or encourages sparser sample weights in True NMF.
""",

    "NMF Group Stats": """
### NMF Group Stats Guide

**What this tab does:** Tests which decomposed features (motifs, consensus peaks, or Gaussian bases) differ significantly across metadata groups.

#### Key Terms
- **Kruskal-Wallis Test:** Non-parametric test comparing a feature across 2 or more groups (does not assume normal distributions).
- **q-value (BH-FDR):** Benjamini-Hochberg False Discovery Rate adjusted p-value to control false positives when testing many features at once.

#### Best-Use Cases
- Pair with **True NMF (8-15 motifs)** or **Adaptive Consensus Peaks** to avoid paying a harsh multiple-testing penalty across 250 correlated bins.
""",

    "Alpha Diversity": """
### Alpha & Beta Diversity Guide

**What this tab does:** Quantifies within-sample complexity (**Alpha Diversity**) and between-sample dissimilarity (**Beta Diversity**).

#### Alpha Diversity (Peak-Based & Threshold-Free)
- **Prominence mode:**
  - `absolute`: Raw intensity cutoff.
  - `relative`: Fraction of each trace's peak-to-peak height.
  - `snr_adaptive` (**Recommended**): Sets the threshold in multiples of each sample's estimated noise floor (`k * sigma`), preventing noisy or concentrated samples from artificially inflating peak counts.
- **Richness (`q0`), Shannon (`q1`), Simpson (`q2`):** Classic ecological diversity indices computed on detected peaks.
- **Continuous Hill (`q1_pct`, `q2_pct`):** Threshold-free diversity computed directly on the continuous trace (no peak-calling bias).
- **Rao's Quadratic Entropy (`rao_quadratic_entropy`):** Distance-aware diversity—scores higher when signal is spread across chemically distant migration regions rather than clustered in a narrow band of isomers.
- **Show peak visualization plots:** Uncheck to skip rendering individual Matplotlib peak plots for instant computation on large cohorts.

#### Beta Diversity (1D Wasserstein Optimal Transport)
- **Wasserstein Distance (`W1` / `W2`):** Measures the "work" needed to reshape one electropherogram into another. Unlike Euclidean distance, it degrades smoothly with small alignment shifts and requires zero peak-calling.
- **PCoA:** Projects the Wasserstein distance matrix into 2D to visualize overall sample similarity.
- **Wasserstein Barycenters:** Sharp group-average electropherograms that preserve peak sharpness instead of smearing slightly shifted peaks.
- **PERMANOVA:** Permutation test for whether groups differ significantly in Wasserstein space (`R^2` = variance explained, `p` = significance).
- **Subject Strata (optional):** Restricts permutations within each subject—**essential for longitudinal repeated-measures data**!
""",

    "Visualization": """
### Multivariate Visualization Guide

**What this tab does:** Projects your decomposition loadings into 2D using unsupervised (PCA, MDS, t-SNE) and supervised (PLS-DA) methods.

#### Feature Scaling / Geometry
- **Pareto (Recommended):** Mean-centers and divides by `sqrt(std)`. Keeps big peaks influential without letting quiet baseline noise dominate the plot.
- **CLR (Centered Log-Ratio):** Compositional (Aitchison) geometry for relative abundances summing to 1. Removes spurious negative correlations caused by closure.
- **Hellinger (Sqrt):** Square-root of relative abundances—gentle compression that reduces outlier leverage.
- **Z-score (Legacy):** Divides every feature by `std`. Warning: gives pure-noise features the exact same weight as major biological peaks.

#### Validated PLS-DA & VIP Scores
- **R^2Y:** How well the model fits the training labels (can easily be high by overfitting).
- **Q^2 (Cross-Validated):** How well the model predicts *held-out* samples. Look for `Q^2 > 0.3` and permutation `p < 0.05` before trusting visual separation.
- **Subject ID for Grouped CV:** Ensures all samples from the same patient stay in the same fold so the model cannot cheat by memorizing patient identity.
- **VIP Profile (Variable Importance in Projection):** Identifies which motifs/peaks drive class separation (`VIP >= 1.0`, highlighted in red).
""",

    "Miscellaneous": """
### Miscellaneous Statistics Guide

**What this tab does:** Explores pairwise relationships across metadata, diversity metrics, and decomposition loadings.

#### Available Analyses
- **Continuous vs. Continuous:** Scatter plot with Pearson / Spearman correlation and linear trend.
- **Categorical vs. Continuous:** Group jitter/box comparison with pairwise Mann-Whitney / Kruskal-Wallis tests and BH-FDR correction.
- **Regression & Covariance Matrices:** Heatmaps of correlations (continuous) or Cramér's V (categorical) across many variables at once.
""",

    "Time Series": """
### Time Series & Longitudinal Guide

**What this tab does:** Tracks within-subject trajectories, compares timepoint-to-timepoint changes, and models state transitions over time.

#### Key Features
- **Trajectory Modes:** Plot `Actual Value`, `Net Change from Initial`, or `Change from Previous`.
- **`W1_to_barycenter`:** Automatically added when aligned traces are present—tracks how far each patient's full electropherogram sits from the cohort Wasserstein barycenter over time.
- **Timepoint Change Sub-Plot:** Compares `(Timepoint B - Timepoint A)` across categories, with independent selectors for **Category X-axis Timing** and **Point Color Timing**.
- **Markov Transitions & Subject-Clustered GEE:**
  - Models how a covariate predicts transitioning from State A to State B.
  - Uses **Subject-Clustered GEE Logistic Regression** (instead of naive pooled logistic regression) so multiple transitions from the same patient do not inflate false positives.
  - Automatically adjusts for **`log(Delta_t)`** when time is Continuous to account for irregular intervals between visits.
""",

    "Final Report": """
### Final Report Guide

**What this tab does:** Summarizes the session execution parameters (preprocessing settings, alignment mode, decomposition settings, and diversity settings) for reproducibility.
""",

    "HTML Export": """
### HTML Export Guide

**What this tab does:** Compiles your selected standard plots, NMF group stats, diversity tables, custom figures, and session parameters into a standalone interactive HTML report.

#### Key Features
- **PNG / SVG Export Toggle:** Located at the top of the exported HTML report.
  - **PNG (default):** Downloads crisp 2x high-DPI raster images.
  - **SVG:** Downloads true editable vector graphics (no embedded bitmap) that can be ungrouped and restyled in Adobe Illustrator or PowerPoint.
""",
}
