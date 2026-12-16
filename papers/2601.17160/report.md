# Empirical Reproduction Report — ITBound (arXiv:2601.17160)

- **Paper**: *Information-Theoretic Causal Bounds under Unmeasured Confounding* (Yonghan Jung, Bogyeong Kang — [arXiv:2601.17160](https://arxiv.org/abs/2601.17160), v4 revision)
- **Upstream repository**: [yonghanjung/Information-Theretic-Bounds@1eb2d87](https://github.com/yonghanjung/Information-Theretic-Bounds/tree/1eb2d87914e6ec32a348a4c1d97d5c68db30af21) (`itbound==0.1.1`, unmodified)
- **Hardware & environment**: Local CPU (AMD Ryzen 5 7600, `x86_64` Linux, 2 threads in isolated offline sandbox, `0` Colab units), Python `3.12.16`, pinned `reproduction/arxiv_v4/requirements.txt` (`numpy==2.4.6`, `pandas==3.0.3`, `scipy==1.17.1`, `scikit-learn==1.9.0`, `torch==2.12.0+cu130`, `xgboost==2.1.4`, `pytest==9.2.0`).
- **Global verdict**: **R3** *(all 200/200 paper fits refitted from scratch on Linux `x86_64` reproduce O1a IHDP, O1b Student-$t_3$, and O1c Gaussian sample-size/debiasing claims within pre-registered tolerances; `77` passed, `3` skipped, `0` failed in `pytest`)*
- **Authors notified**: [Information-Theretic-Bounds#3](https://github.com/yonghanjung/Information-Theretic-Bounds/issues/3) (2026-12-16)

## Results
Refitting all **200/200** archived paper experiments from scratch (`run_paper.py oracle` + `run_paired.py --stage archive` + `run_paper.py collect`) on Linux `x86_64` reproduces every pre-registered claim in **O1a–O1c** within tolerance (**✔**): **IHDP** mean bands cover **`200/200`** units (first/last-quarter widths `4.78` vs. `4.77` and `4.04` vs. `4.02`); **Student-$t_3$** covers **`199/199`** eligible points (widths `37.80` vs. `38.46` and `10.24` vs. `10.18`); and at **Gaussian `n=3,200`**, penalized width is **`19.53`** (debiased) vs. **`20.51`** (naive) (published `19.74` vs. `20.82`) and upper-endpoint RMSE is **`4.37`** vs. **`4.58`** (published `4.24` vs. `4.43`), preserving `debiased < naive` on both metrics. The upstream test suite (**O2**) passes **`77` passed, `3` skipped, `0` failed** (`126.01 s`, **✔**).

### Primary Claims — From-Scratch 200-Fit Paper Reproduction ([manuscript-plot-points.json](logs/manuscript-plot-points.json), [o1.log](logs/o1.log), [pytest.log](logs/pytest.log))
| Obj. | Condition & Metric | Published (macOS `arm64`) | Obtained (Linux `x86_64`) | `Δ` | Verdict |
| --- | --- | --- | --- | --- | --- |
| **O1a** | IHDP (`n=500`, 25 fits) mean-band coverage | `200/200` (`≥ 198/200`) | `200/200` | `0` | **✔** |
| **O1a** | IHDP mean width (Q1 / Q4) | `4.77` / `4.02` (`±0.40`) | `4.78` (`4.776`) / `4.04` (`4.039`) | `+0.01` / `+0.02` | **✔** |
| **O1b** | Student-$t_3$ (`n=10,000`, 25 fits) coverage | `198/198` (`≥ 196/198`) | `199/199` | `+1/+1` | **✔** |
| **O1b** | Student-$t_3$ mean width (Q1 / Q4) | `38.46` (`±3.0`) / `10.18` (`±1.0`) | `37.80` (`37.802`) / `10.24` (`10.237`) | `-0.66` / `+0.06` | **✔** |
| **O1c** | Gaussian `n=3,200` penalized width (debiased / naive) | `19.74` / `20.82` (`±1.5`, `deb < naive`) | `19.53` / `20.51` (`deb < naive`) | `-0.21` / `-0.31` | **✔** |
| **O1c** | Gaussian `n=3,200` upper-endpoint RMSE (debiased / naive) | `4.24` / `4.43` (`±0.40`, `deb < naive`) | `4.37` / `4.58` (`deb < naive`) | `+0.13` / `+0.15` | **✔** |
| **O2** | `pytest -q tests/` (32 modules) | `100%` pass | `77 passed, 3 skipped, 0 failed` (`126.01 s`) | — | **✔** |

### Full Gaussian Sample-Size Curve (`n ∈ {100..3200}`, 25 paired fits each)
| `n` | Debiased `p-width` (pub.) | Naive `p-width` (pub.) | Debiased RMSE (pub.) | Naive RMSE (pub.) | Debiased cov. (pub.) |
| --- | --- | --- | --- | --- | --- |
| `100` | `17.15` (`17.15`) | `16.70` (`16.73`) | `8.18` (`8.03`) | `8.23` (`8.13`) | `0.1592` (`0.1588`) |
| `200` | `23.19` (`22.96`) | `22.42` (`22.36`) | `7.16` (`7.00`) | `7.22` (`7.08`) | `0.3030` (`0.3082`) |
| `400` | `24.81` (`24.95`) | `24.72` (`24.63`) | `6.19` (`6.05`) | `6.32` (`6.21`) | `0.4490` (`0.4472`) |
| `800` | `23.72` (`23.96`) | `24.75` (`24.77`) | `5.52` (`5.42`) | `5.72` (`5.64`) | `0.5858` (`0.5820`) |
| `1,600` | `21.64` (`21.57`) | `22.70` (`22.94`) | `5.06` (`5.01`) | `5.46` (`5.38`) | `0.6866` (`0.6844`) |
| `3,200` | `19.53` (`19.74`) | `20.51` (`20.82`) | `4.37` (`4.24`) | `4.58` (`4.43`) | `0.7690` (`0.7642`) |

## Differences, Notes, and Limitations
- **Upstream patches**: None (`git diff` empty).
- **Platform variation**: Small numeric deltas (`≤ 0.31` penalized width, `≤ 0.16` RMSE, `199` vs. `198` eligible queries on Student-$t_3$) match the repository's documented expectation when moving from `arm64` macOS to `x86_64` Linux.
- **Minor deprecation warnings**: `scikit-learn 1.9.0` emits `FutureWarning` messages for `penalty` and `n_jobs=1` in `LogisticRegression` during `pytest`.
- **Scope**: Refits all 200 paper figure experiments (`--stage archive` + oracle) and runs the full test suite; 50-bootstrap `v4_adjusted` and two-arm CATE benchmark suites (`>30` CPU hours) were not refitted.

## Compute Cost
- Local CPU (`2` threads, `0` Colab units): `3m 33s` install + `2m 06s` `pytest` + `~5h 00m` wall time for oracle + 200 archive fits (`5.3 GB` peak disk from `torch` `.venv`, cleaned after completion).
