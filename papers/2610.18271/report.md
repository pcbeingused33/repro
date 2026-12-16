# Empirical Reproduction Report — Residual Model Criticism for Fitted SDE Implementations (arXiv:2610.18271)

- **Paper**: *Residual Model Criticism for Fitted SDE Implementations* ([arXiv:2610.18271](https://arxiv.org/abs/2610.18271))
- **Upstream repository**: [clemmentin/Residual-Model-Criticism-for-Fitted-SDE-Implementations@700638a](https://github.com/clemmentin/Residual-Model-Criticism-for-Fitted-SDE-Implementations/tree/700638abdaa5144568a6e90ab5183052a198d5c3) (unmodified)
- **Hardware & environment**: Local CPU (AMD Ryzen 5 7600, 2 threads in isolated offline sandbox, `0` Colab units), Python `3.13.18`, pinned `requirements.txt` (`numpy==2.4.2`, `scipy==1.17.0`, `pandas==3.0.1`, `jax==0.9.0.1`, `equinox==0.13.4`, `diffrax==0.7.2`, `pytest==9.2.0`).
- **Global verdict**: **R3** *(from-scratch `10,000 × 499` SIR repeated-fitting experiment matches all 39/39 Table S6 cells, 10/10 true-null rates, `β` RMSE, and centring-error RMS with `Δ = 0.00 pp`; `62/62` tests pass)*
- **Authors notified**: [Residual-Model-Criticism-for-Fitted-SDE-Implementations#1](https://github.com/clemmentin/Residual-Model-Criticism-for-Fitted-SDE-Implementations/issues/1) (2026-12-15)

## Results
Running unmodified `experiments/sir_refit_scale/run.py` and `joint_training.py` from scratch (`seed=2026100702`, `10,000` repetitions × `499` references) reproduces all **39/39 cells** of **Table S6** (`13` rows × `3` targets), all **10/10 true-null sensitivity rates** (p. 68), the infection-rate `β` RMSE (`0.006374 → 0.000319`), and the standardised centring-error RMS (`2.498 → 0.1245`) with **`max |Δ| = 0.00 pp`** (**✔**). Retained table aggregation (`reproduce.py tables`, O2a), deterministic singular-boundary CDF integration (`plot_score_gap.py`, O2b), and the full upstream test suite (`62` passed, `69` subtests passed, `0` failed, O3) all pass (**✔**).

### O1 — Controlled SIR Repeated-Fitting Experiment from Scratch (Table S6, pp. 68–69; [sir_refit_comparison.csv](logs/sir_refit_comparison.csv), [sir_joint_comparison.csv](logs/sir_joint_comparison.csv), [sir_joint_fitting.csv](logs/sir_joint_fitting.csv))
| Training Design | Method | Published (`Null / Vol.×1.2 / S-noise`) | Obtained (`Null / Vol.×1.2 / S-noise`) | Max `|Δ|` | Verdict |
| --- | --- | --- | --- | --- | --- |
| Known (`n=0`) | Fixed | `4.83 / 35.94 / 5.65%` | `4.83 / 35.94 / 5.65%` | `0.00 pp` | **✔** |
| Known (`n=0`) | Whitening | `5.08 / 52.43 / 57.82%` | `5.08 / 52.43 / 57.82%` | `0.00 pp` | **✔** |
| Known (`n=0`) | Infectious only | `4.84 / 35.51 / 4.84%` | `4.84 / 35.51 / 4.84%` | `0.00 pp` | **✔** |
| `64` infectious | Fixed | `16.97 / 49.98 / 18.52%` | `16.97 / 49.98 / 18.52%` | `0.00 pp` | **✔** |
| `64` infectious | Whitening | `72.64 / 89.45 / 90.27%` | `72.64 / 89.45 / 90.27%` | `0.00 pp` | **✔** |
| `64` infectious | Reduced | `5.71 / 36.48 / 5.80%` | `5.71 / 36.48 / 5.80%` | `0.00 pp` | **✔** |
| `64` infectious | Infectious only | `5.32 / 35.61 / 5.32%` | `5.32 / 35.61 / 5.32%` | `0.00 pp` | **✔** |
| `16,384` infectious | Fixed | `5.22 / 35.14 / 6.36%` | `5.22 / 35.14 / 6.36%` | `0.00 pp` | **✔** |
| `16,384` infectious | Whitening | `5.78 / 53.44 / 59.13%` | `5.78 / 53.44 / 59.13%` | `0.00 pp` | **✔** |
| `16,384` infectious | Reduced | `5.64 / 45.29 / 24.41%` | `5.64 / 45.29 / 24.41%` | `0.00 pp` | **✔** |
| `16,384` infectious | Infectious only | `5.30 / 34.31 / 5.30%` | `5.30 / 34.31 / 5.30%` | `0.00 pp` | **✔** |
| `64` paired states (`SI`) | Whitening | `5.20 / 52.56 / 58.18%` | `5.20 / 52.56 / 58.18%` | `0.00 pp` | **✔** |
| `64` paired states (`SI`) | Infectious only | `4.73 / 34.36 / 4.73%` | `4.73 / 34.36 / 4.73%` | `0.00 pp` | **✔** |

### O1 (Additional Summaries) & O2 / O3 ([sir_numerical_checks.csv](logs/sir_numerical_checks.csv), [o2.log](logs/o2.log), [pytest.log](logs/pytest.log))
| Obj. | Claim | Published | Obtained | Verdict |
| --- | --- | --- | --- | --- |
| **O1c** | True-null sensitivity rates (p. 68, 10 values) | `29.32 / 34.36 / 35.01 / 4.59 / 57.06 / 23.44 / 51.05 / 57.11 / 34.72 / 4.56%` (`±0.10 pp`) | `10/10` exact (`max |Δ| = 0.00 pp`) | **✔** |
| **O1d** | `β` RMSE & centring-error RMS (`I_training → SI_training`) | `0.006374 → 0.000319` (`±1e-5`); `2.498 → 0.1245` (`±0.005`) | `0.006374 → 0.000319`; `2.4983 → 0.1245` | **✔** |
| **O1e** | One-day MC variance ratios & whitened energy inversion (p. 69) | `0.9952–0.9987`; `~1e-15` | `0.9952–0.9987`; `6.57e-16–9.40e-16` | **✔** |
| **O2a** | `reproduce.py tables` (Tables S4 & S2) | `n=1024` Level `0.0128`, `4.99–5.06%`, `30.10%`; Fixed `0.0003`, `5.00–5.00%`, `5.24%` (`12` + `5` rows) | Exact match ([table1_nonlinear_weights.csv](logs/table1_nonlinear_weights.csv), [table2_neural_matching.csv](logs/table2_neural_matching.csv)) | **✔** |
| **O2b** | `linear_boundary/plot_score_gap.py` (Main Figure 4) | Deterministic CDF integration (`gap_whitening = 0.45754`) | Completed with `max_refinement_change = 9.44e-16` | **✔** |
| **O3** | `pytest -v tests/` (11 test modules) | `100%` pass | `62 passed, 69 subtests passed, 0 failed` (`33.41 s`) | **✔** |

## Differences, Notes, and Limitations
- **Upstream patches**: None (`git diff` empty).
- **Minor usability notes on Linux**:
  1. `experiments/sir_refit_scale/joint_training.py` reads `n0_replicates.npz` and `n64_replicates.npz` from the fixed path `experiments/sir_refit_scale/results/`, so running `run.py --out-dir <dir>` outside `results/` requires symlinking or copying those two `.npz` files (or adding a `--base-dir` flag).
  2. `joint_training.py` sets Chinese figure labels using `Microsoft YaHei`/`SimHei`, producing harmless `DejaVu Sans` missing-glyph warnings on Linux environments without CJK fonts.
- **Scope**: Covers all self-contained synthetic experiments (`sir_refit_scale` from scratch, `linear_boundary`), retained tables (`reproduce.py tables`), and the entire `62`-test suite; the external Zenodo OWID COVID-19 neural SIR archive (`doi:10.5281/zenodo.22212995`, Main Table 1 / `sir-fit`) was not downloaded.

## Compute Cost
- Local CPU (`2` threads, `0` Colab units): `20 s` install + `1m 57s` execution.
