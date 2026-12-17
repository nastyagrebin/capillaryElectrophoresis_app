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

> **Recommended Preset for Glycogen-Enriched Samples:**
> - **Savgol window:** `15` (polynomial order `2`)
> - **Baseline:** `arPLS` with `log10(lambda) = 8` (stiff enough not to bend upward into broad glycogen envelopes)
> - **CE Velocity Correction (`I / t_m`):** **ON**
> - **NMF Peak Detection:** `Linear Envelope SNR` (captures small oligosaccharide peaks alongside massive dominant features)

#### Exploratory Mode & Performance Note
- Test parameters rapidly on **10 random samples** first.
- **Slow full-cohort steps:** Applying **Baseline Subtraction (arPLS/AsLS)**, **Normalization**, or **COW Alignment** to all samples scales with cohort size and may take noticeably longer on large datasets (100+ traces).

#### 1. Despiking & Smoothing
- **Despiking:** Removes isolated 1-point detector glitches using a rolling median and robust Z-score.
- **Savitzky-Golay (Savgol) Smoothing:** Fits a local polynomial over an odd window (default `15`) to reduce high-frequency noise while preserving peak height and shape.
- **Caveat:** Overly wide windows blur closely spaced isomers; overly narrow windows leave high-frequency ripple that triggers false peaks.
- **Order of operations:** Smoothing runs *before* baseline subtraction, and negative values are clipped to `0` after baseline subtraction so noise troughs do not create negative areas.

#### 2. Baseline Subtraction
- **arPLS (Recommended):** Automatically fits a smooth curve *underneath* peaks by estimating noise from negative residuals. Handles sloping or curved baselines without flattening broad peaks.
- **AsLS (Asymmetric Least Squares):** Similar smooth curve under peaks, with manual asymmetry weight `p` (smaller `p` = tighter under peaks).
- **Smoothness `log10(lambda)`:** Controls stiffness of the baseline (`5-6` = flexible for sharp-peak-only traces, `8` = stiff default ideal for **glycogen-enriched** samples with broad envelopes).
- **Fixed Window Mean (Legacy):** Subtracts one constant number (mean of a flat tail window). *Worst use case:* sloped or drifting baselines.

#### 3. Normalization & CE Physics
- **CE Velocity Correction (`I / t_m`, ON by default):** Slower-migrating molecules spend more time in the detector window, artificially inflating late peak areas. Dividing intensity by migration time (rescaled by median time) corrects this optical bias.
- **Normalize by Area / Height (Internal Standard):** Divides each trace by a spiked standard peak (e.g., Glc15). *Best use case:* when a constant internal standard was spiked into every run.
- **Normalize by PQN (Probabilistic Quotient Normalization):** Compares every point in a sample to the cohort median reference trace and divides by the *median* ratio. Corrects for sample dilution or injection-volume variation **without** being fooled by 2-3 huge changing peaks. *Worst use case:* if more than half of the trace changes drastically across groups.
- **Normalize by Total Area (L1):** Forces every trace to have total area = 1. *Caveat:* one giant peak (like glycogen or maltose) will artificially shrink all smaller peaks.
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

#### Recommended Preset for Amyloglucosidase-Treated Samples
- **Align in Mobility Space (`1 / t_m`):** **OFF** (uncheck)
- **Exclude Early (min):** **`5.5` min**
- **COW Segments:** **`20`** | **COW Max Slack:** **`3`**
- **What to prioritize visually:** It is **far more important** to align the small but recognizable **mucin peaks** than to force late-run internal standards/spike-ins (such as **Glc15** or **Aga15**) into perfect alignment.
- **Check multiple exploratory subsets:** Click **Resample 10** and inspect **several random sets of 10 samples** before committing to your final parameters and clicking **Apply COW Parameters to ALL Samples**.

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
  - *Visualization tip:* Use the **Stagger motifs vertically** slider to separate overlapping motif waveforms clearly.
- **Adaptive Consensus Peak Dictionary (Heteroscedastic):** Automatically finds consensus peaks across the cohort with peak-specific widths (capturing natural CE peak broadening at late migration times) and fits regularized NNLS.
  - **Linear Envelope SNR (Default — Recommended for glycogen-enriched samples):** Builds a high-sensitivity upper envelope across samples and detects peaks relative to the local noise floor so small, biologically important peaks are not drowned out by massive dominant peaks.
  - *Best for:* Peak-by-peak quantification when you want ~20-80 clean, non-redundant peak features instead of 250 overlapping bins.
- **Fixed Gaussian NNLS (Legacy, L2 Fixed):** Projects each trace onto `K` evenly spaced, equal-width Gaussians with L2 ridge regularization.
  - *Best for:* Reproducing legacy V2 analyses or fine-grained local profiling.
  - *Caveat:* High collinearity between adjacent bases and harsh multiple-testing burden.

#### Key Parameters
- **ROI start / end:** Restricts decomposition to a pseudotime window (e.g. `0.22` to `0.80` to exclude unretained dye fronts or late tails).
- **L2 / Sparsity Penalty:** Stabilizes collinear features in NNLS / Adaptive Dictionary, or encourages sparser sample weights in True NMF.

#### Recommended Preset for Amyloglucosidase-Treated Samples
- **L2 / Sparsity Penalty:** Set to **`0`**.
- **Peak-Based Decomposition:** Choose **Adaptive Consensus Peak Dictionary** with **2nd-Derivative (Peaks + Shoulders)** and a **very low SNR threshold** (e.g., `0.1–0.5`) so small, low-abundance mucin peaks are captured reliably.
- **Latent Motifs (`R`):** Up to **`50`** motifs are supported if your cohort contains many distinct co-varying features.

#### Choosing the Number of Motifs (`R`): Too Few vs. Too Many?
- **Signs you have TOO FEW motifs (underfitting):**
  - Overall **Reconstruction $R^2$** is noticeably low (e.g., `< 0.90`) or the Sample Reconstruction zoom-in consistently misses distinct peaks that visibly differ between biological groups.
  - A single motif lumps together unrelated peaks from completely different migration regions that do not actually co-vary across samples.
- **Signs you have TOO MANY motifs (overfitting / peak splitting):**
  - In the **staggered motifs plot**, two or more motifs sit at the exact same pseudotime with slightly shifted left/right halves (the model is spending extra motifs to absorb tiny alignment jitter rather than real biology).
  - Several motifs have near-zero loadings across almost all samples (or only fire in 1-2 outlier traces).
  - Statistical power in **NMF Group Stats** drops because BH-FDR has to correct for redundant, correlated motifs.
- **Practical Rule of Thumb:** Start around `R = 6-10`, look for the **Reconstruction $R^2$ elbow** (stop increasing `R` once adding 2-3 motifs improves $R^2$ by less than `~0.01`), and verify in the **staggered motifs plot** that each motif represents a visually distinct, non-redundant spectral signature.
""",

    "NMF Group Stats": """
### NMF Group Stats Guide

**What this tab does:** Tests which decomposed features (motifs, consensus peaks, or Gaussian bases) differ significantly across metadata groups and highlights which features are enriched in which biological category.

#### Key Terms & Plots
- **Kruskal-Wallis Test:** Non-parametric test comparing a feature across 2 or more groups (does not assume normal distributions).
- **q-value (BH-FDR):** Benjamini-Hochberg False Discovery Rate adjusted p-value to control false positives when testing many features at once.
- **Enriched Peaks / Motifs Plot:** Displays every identified peak or motif waveform, color-coded by the group in which it has the highest mean loading:
  - **Solid bold:** Significant after FDR (`q < 0.05`).
  - **Dashed:** Nominally significant (`p < 0.05`, `q >= 0.05`).
  - **Light gray:** Not significant (`p >= 0.05`).
  - For **True NMF motifs**, use the **Stagger motifs vertically** slider to separate overlapping waveforms.
- **Automatic Feature Labels:** Automatically labels axes and tables as **Peak #** (for Consensus Peaks), **Motif #** (for True NMF), or **Basis #** (for Fixed NNLS).

#### Best-Use Cases & Caveats
- Pair with **True NMF (8-15 motifs)** or **Adaptive Consensus Peaks** to avoid paying a harsh multiple-testing penalty across 250 correlated bins.
- If analyzing offline from a saved CSV, also upload the **Basis/Motifs JSON** exported from the NMF tab so reconstructions and motif enrichment plots use the exact waveforms and peak widths.
""",

    "Alpha Diversity": """
### Alpha & Beta Diversity Guide

**What this tab does:** Quantifies within-sample complexity (**Alpha Diversity**) and between-sample dissimilarity (**Beta Diversity**).

#### Alpha Diversity (Peak-Based & Threshold-Free)
- **Peak value (`area` vs. `height`):** `area` is preferred because late-migrating CE peaks broaden naturally; peak height under-represents broad peaks.
- **Abundance transform:**
  - `Raw Area/Height (Standard)`: Exact ecological Hill numbers (`q0`, `q1`, `q2`).
  - `Square-Root (Hellinger)`: Gentle compression that down-weights a single massive dominant peak (e.g., glycogen/maltose) so minor peaks still contribute meaningfully to Shannon and Simpson diversity.
  - `asinh / Log-like`: Stronger compression for extreme (>100x) dynamic ranges.
- **Prominence mode:**
  - `absolute`: Raw intensity cutoff.
  - `relative`: Fraction of each trace's peak-to-peak height.
  - `snr_adaptive` (**Recommended**): Sets the threshold in multiples of each sample's estimated noise floor (`k * sigma`), preventing concentrated or noisy samples from artificially inflating peak counts.
- **Legacy Peak-Calling Parameters (Caveats):**
  - **Legacy sliding baseline (`0 = off`):** Previously used `minimum_filter1d` as a bandaid when preprocessing lacked arPLS/AsLS. *Caveat:* Leaving this non-zero erodes broad peaks and glycogen humps—keep at `0.0` when arPLS/AsLS was already run.
  - **Legacy edge SG window (`0 = off`):** Re-smooths the trace solely for peak edge detection. Redundant if Savitzky-Golay smoothing was already applied in Preprocessing; keep at `0` unless traces are unsmoothed.
  - **Min peak distance / width (pts):** Measured in raw array points rather than pseudotime; keep at `1` unless specifically filtering 1-point spikes.
- **Richness (`q0`), Shannon (`q1`), Simpson (`q2`):** Classic ecological diversity indices computed on detected peaks.
- **Continuous Hill (`continuous_hill_q1`, `continuous_hill_q2`) & `continuous_shannon`:** Threshold-free diversity computed directly on the continuous trace (immune to peak-calling threshold bias).
- **Rao's Quadratic Entropy (`rao_q`):** Distance-aware diversity—scores higher when signal is spread across chemically distant migration regions rather than clustered in a narrow band.
- **Show peak visualization plots:** Uncheck to skip rendering individual Matplotlib peak plots for instant computation on large cohorts.

#### Beta Diversity (1D Wasserstein Optimal Transport — Interactive Bokeh)
- **Wasserstein Distance (`W1` / `W2`):** Measures the "work" needed to reshape one electropherogram into another. Unlike Euclidean distance, it degrades smoothly with small alignment shifts and requires zero peak-calling.
- **PCoA:** Interactive Bokeh scatter plot projecting the Wasserstein distance matrix into 2D (hover to inspect individual samples, click legend to hide groups).
- **Wasserstein Barycenters:** Interactive Bokeh group-average electropherograms that preserve peak sharpness instead of smearing slightly shifted peaks.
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
### Miscellaneous Statistics & Diagnostics Guide

**What this tab does:** Explores pairwise relationships across metadata, diversity metrics, and decomposition loadings, and runs automated **Dataset Quality & Diagnostic Plots** to catch technical flaws before publication.

#### Available Analyses
- **Continuous vs. Continuous:** Scatter plot with Pearson / Spearman correlation and linear trend.
- **Categorical vs. Continuous:** Group jitter/box comparison with pairwise Mann-Whitney / Kruskal-Wallis tests and BH-FDR correction.
- **Regression & Covariance Matrices:** Heatmaps of correlations (continuous) or Cramér's V (categorical) across many variables at once.

#### Dataset Quality & Diversity Insight Plots (Bottom of Tab)
Each plot generates an interactive Bokeh scatter, an automated plain-English biologist interpretation, and a **Send to HTML** button:
1. **Signal Depth vs. Richness (`roi_auc` vs. `richness`):** Uses in-ROI signal (ignoring unresolved dye fronts ahead of the ROI) to check whether concentrated samples artificially appear to have more peaks.
2. **ROI Capture Ratio (`roi_auc / total_auc`):** Checks consistency of in-ROI signal fraction across samples and flags drop-out outliers.
3. **Dominance Skew (`hill_q1` vs. `richness`):** Shows when 1-2 massive peaks dominate total area so effective diversity sits far below peak count.
4. **Peak vs. Continuous Diversity Concordance (`shannon` vs. `continuous_shannon`):** Checks whether discrete peak-calling agrees with threshold-free continuous entropy (divergence highlights unresolved polymeric humps).
5. **Diversity Structure — Richness vs. Shannon:** Tells you whether Shannon diversity is primarily tracking peak count (richness-driven) or peak balance (evenness-driven).
6. **Diversity Structure — Rare vs. Dominant Peaks (`hill_q1` vs. `hill_q2`):** Very high correlation ($\rho > 0.9$) means rare and dominant peaks tell the same story (report one to avoid redundant tests); divergence means minor peaks add distinct biology.
7. **Diversity Structure — Entropy vs. Chemical Spread (`continuous_shannon` vs. `rao_q`):** Separates samples with many closely clustered isomers from samples whose signal spans wide migration-time / size regions.
8. **Diversity Structure — Evenness vs. Richness (`pielou_evenness` vs. `richness`):** Distinguishes long-tail datasets (more peaks = lower evenness) from balanced-breakdown datasets (more peaks = higher evenness).
9. **Run-Order / Instrument Drift Check (`Order/Time` vs. `roi_auc`):** Tests whether in-ROI signal systematically drifts across injection order or batch.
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

**What this tab does:** Compiles your selected standard plots, Controls QC table, Alpha & Beta Diversity, automatic Diagnostic Checkpoint, separate decomposition sections (with per-method Dimensionality Reduction), and session parameters into a standalone interactive HTML report.

#### V3 Report Structure & Features
- **Raw Data & QC:** Now includes an optional **Controls QC Drift Table** (RT Drift, FWHM, Total AUC, Est. SNR).
- **Alpha & Beta Diversity:** Includes the Alpha Diversity table, Peak Detection plots, **1D Wasserstein PCoA**, **Wasserstein Barycenters**, and the **PERMANOVA** summary card.
- **Dataset Quality & Diagnostic Checkpoint:** Single one-click checkbox right after Alpha Diversity that automatically embeds the core diagnostic plots alongside their plain-English biologist interpretation cards.
- **Separate Decomposition Sections:** **True NMF Decomposition**, **Adaptive Peak Selection**, and **Fixed Gaussian NNLS** each appear as their own selectable section—complete with their own Motifs/Heatmap/Reconstructions, Group Stats/Enriched Features, and **their own Dimensionality Reduction** plots (PCA, PLS-DA, VIP, MDS, t-SNE).
- **PNG / SVG Export Toggle:** Located at the top of the exported HTML report.
  - **PNG (default):** Downloads crisp 2x high-DPI raster images.
  - **SVG:** Downloads true editable vector graphics (no embedded bitmap) that can be ungrouped and restyled in Adobe Illustrator or PowerPoint.
""",
}
