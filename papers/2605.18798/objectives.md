# Reproduction Objectives — KM-ARL & KM-ADD (arXiv:2605.18798)

- **Paper**: *Accurate Evaluation of Quickest Changepoint Detectors via Non-parametric Survival Analysis* (Taiki Miyagawa, Akinori F. Ebihara — **ICML 2026**, [arXiv:2605.18798](https://arxiv.org/abs/2605.18798))
- **Repository**: `TaikiMiyagawa/Kaplan-Meier-Average-Run-Length@665f015`
- **Hardware**: Local CPU (`bin/caja . --hilos 2`, offline after installing Python 3.11 with `numpy==1.26.4`, `lifelines==0.30.0`, `scikit-learn==1.6.1`, `torch==2.6.0+cpu`, `tqdm`; `0` Colab units).
- **Pre-registration date**: 2026-12-16 (committed and pushed prior to execution).

## Primary Numerical Claims to Verify

### O1 — Bundled WISDM Actitracker "User-labeled" Dataset Statistics (Table 2, p. 37)
Audit the bundled `dataset/WISDM_labeled_common.pkl` and verify all **9 published numbers** in the *User-labeled set* column of Table 2:
- `#Sequences`: **`83`** (exact) · `#Frames`: **`5,435`** (exact)
- `#Seqs. w/ 100% positive labels`: **`37`** · `0% positive`: **`17`** · `mixed`: **`29`** (exact)
- `Positive frame ratio`: **`0.741`** (tol. `±0.002`) · `Mean length`: **`65.5`** (tol. `±0.2`) · `Min length`: **`1`** · `Max length`: **`565`** (exact).

### O2 — `KM-ARL` vs. `LB-ARL` and `Naive ARL` on Gaussian GSR Processes (Figure 2, p. 6)
Run unmodified upstream functions (`generate_gaussian_LLRs`, `LLRs_to_CLLRs`, `calc_all_logGSRstatistics_v2`, `first_flip`, `calc_naive_ARL`, `calc_KME`) across 3 seeds (`0, 1, 2`) on `N=1,000` sequences over `ls_thresh = [0.5 .. 5.5]`, comparing against long-horizon simulated True ARL:
- **O2a — Fig. 2(b) (`T=1000`, `p=0.9` uniform)** and **O2b — Fig. 2(c) (`T ∈ [100, 1000]`, `p=0.9` uniform)**: verify `KM-ARL` achieves lower MAE/MAPE against True ARL than both `LB-ARL` and `Naive ARL` across all 3 seeds, and compare threshold `5.5` against Figure 2 visual benchmarks (`True ARL ≈ 440`, `KM-ARL ∈ [340, 440]` vs. `LB-ARL`/`Naive ARL < 250` in Fig. 2c; graded `≈` where reference values come from a plot rather than a numeric table).
- **Paper–code parameter discrepancy check (Rule 5)**: Section 5 (p. 5) states `variance equal to 0.1` (`σ = √0.1 ≈ 0.3162`), whereas `save_dataset_Gauss.py:261–262` passes `sigma1=0.1, sigma2=0.1` (`variance = 0.01`). Both `σ` values will be evaluated to document which reproduces Figure 2's scale.

### O3 — `KM-ADD` vs. `LB-ADD` on Gaussian GSR Processes (Figure 3, p. 7)
Run unmodified upstream functions on `N=10,000` sequences for **Fig. 3(b)** (`T=100, p=0.001` geometric) and **Fig. 3(c)** (`T ∈ [10, 100], p=0.001` geometric), verifying that `KM-ADD` achieves lower MAE/MAPE against simulated True ADD than `LB-ADD` across thresholds `1..20` (`≈`, visual plot reference).

## Verdict Criteria
- **R3** if O1 matches 9/9 Table 2 numbers within tolerance (`✔`) and O2/O3 confirm the `KM-ARL`/`KM-ADD` estimation accuracy advantage under unmodified upstream code.
- **R3 partial (<scope>)** if O1 gives exact `✔` on all 9 Table 2 entries while O2/O3 are qualitative (`≈`) due to plot-only references or the `σ` vs. `σ²` paper–code discrepancy.
- **R2** if only qualitative checks complete or missing data prevent exact verification.
- **R4 pending double review** if `KM-ARL` or `KM-ADD` systematically exhibit higher error than `LB`/`Naive` under the Figure 2–3 regimes.


## Execution status / deviations
- **2026-12-16 (Completed on local CPU, 0 Colab units)**: Executed `scripts/verify_kmarl.py` offline inside `bin/caja --hilos 2` with Python `3.11.18`, `torch==2.6.0+cpu`, `numpy==1.26.4`, `lifelines==0.30.0`, and `scikit-learn==1.6.1` (`3m 48s` total wall time).
- **Paper–code `sigma` vs. `variance` check**: Ran both `sigma=0.1` (`variance=0.01`, `save_dataset_Gauss.py:261–262`) across 3 seeds and literal Section 5 text `variance=0.1` (`sigma=sqrt(0.1)`). The code setting (`sigma=0.1`) reproduces the Figure 2 (`True ARL @5.5 = 419.48`) and Figure 3 (`True ADD @20 = 37.44`) scales, whereas `variance=0.1` yields `True ARL @5.5 = 288.84`.
