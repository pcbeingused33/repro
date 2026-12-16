# Reproduction Objectives — Residual Model Criticism for Fitted SDE Implementations (arXiv:2610.18271)

- **Paper**: *Residual Model Criticism for Fitted SDE Implementations* ([arXiv:2610.18271](https://arxiv.org/abs/2610.18271))
- **Repository**: `clemmentin/Residual-Model-Criticism-for-Fitted-SDE-Implementations@700638a`
- **Hardware**: Local CPU (`bin/caja . --hilos 2`, offline after installing pinned `requirements.txt` in Python 3.13; `0` Colab units).
- **Pre-registration date**: 2026-12-15 (committed and pushed prior to execution).

## Primary Numerical Claims to Verify

### O1 — Controlled SIR Repeated-Fitting Experiment from Scratch (Main Figure 5 & Table S6, pp. 68–69)
Run unmodified `experiments/sir_refit_scale/run.py` (`seed=2026100702`, `10,000` repetitions, `499` references, `training=[64, 16384]`, `horizon=20`) and `experiments/sir_refit_scale/joint_training.py` (paired on our freshly generated replicate arrays), writing outputs outside `results/`:
- **Table S6 (13 rows × 3 columns: Null, Volatility ×1.2, Susceptible noise)** within **`±0.10 pp`** under exact-seed replay (e.g., `Known Whitening`: `5.08 / 52.43 / 57.82%`; `64 infectious Whitening`: `72.64 / 89.45 / 90.27%`; `64 infectious Reduced`: `5.71 / 36.48 / 5.80%`; `16,384 infectious Whitening`: `5.78 / 53.44 / 59.13%`; `64 paired states Whitening`: `5.20 / 52.56 / 58.18%`).
- **True-null reference sensitivity rates (p. 68)** (tol. `±0.10 pp`): `64 infectious` volatility `29.32%` (Whitening) / `34.36%` (Reduced), susceptible noise `35.01%` / `4.59%`; `16,384` susceptible noise `57.06%` / `23.44%`; `64 paired states` Whitening `51.05%` / `57.11%` vs. Infectious only `34.72%` / `4.56%`.
- **Parameter and centring error summaries (pp. 68–69)**: infection-rate `β` RMSE falling from **`0.006374` to `0.000319`** (tol. `±1e-5`), and standardised centring error RMS falling from **`2.498` to `0.1245`** (tol. `±0.005`).

### O2 — Retained Manuscript Tables (`reproduce.py tables`) & Deterministic Boundary Integration (`Main Figure 4`)
- Run `reproduce.py tables --out-dir /logs/repro_tables` and verify agreement (tol. `±0.01`) with **Table S4** (`table1_nonlinear_weights.csv`, 12 rows × 64 fits, e.g. `n=1024` Level rule `0.0128`, `4.99–5.06%`, `30.10%`; Fixed `0.0003`, `5.00–5.00%`, `5.24%`) and **Table S2** (`table2_neural_matching.csv`, 5 conditions × 12 analyses).
- Run `experiments/linear_boundary/plot_score_gap.py --out-dir /logs/linear_boundary` (deterministic CDF integration for Main Figure 4).

### O3 — Upstream Test and Regression Suite (`tests/`)
- Run all 11 test modules in `tests/` (`pytest` / `unittest`) on unmodified `src/` (`100%` pass expected for tests not requiring the external Zenodo archive; any skips/failures documented explicitly).

## Verdict Criteria
- **R3** if O1 reproduces all 13 Table S6 rows and the `β` RMSE / centring-error summaries from scratch within pre-registered tolerances on unmodified `src/`, and O2 matches published tables.
- **R3 partial (<scope>)** if O2/O3 pass but O1 does not complete within the local CPU budget (< 2 h).
- **R2** if missing external archive files or protocol differences prevent exact comparison on O1.
- **R4 pending double review** if the from-scratch O1 simulation systematically disagrees with Table S6 under identical settings and seed.


## Execution status / deviations
- **2026-12-15 (Completed on local CPU, 0 Colab units)**: Executed `pytest -v tests/`, `reproduce.py tables`, `experiments/linear_boundary/plot_score_gap.py`, `experiments/sir_refit_scale/run.py`, and `experiments/sir_refit_scale/joint_training.py` offline inside `bin/caja --hilos 2` with pinned Python 3.13 (`requirements.txt`).
- **Symlink workaround for `--out-dir` isolation**: Because `joint_training.py` reads `n0_replicates.npz` and `n64_replicates.npz` from `experiments/sir_refit_scale/results/` when running with the formal parameters, our runner temporarily symlinked the freshly generated `/logs/sir_refit_scale/n{0,64}_replicates.npz` into that path during `joint_training.py` and removed the symlinks immediately afterwards, leaving `src/` unmodified (`git status` clean) and never overwriting retained CSVs.
