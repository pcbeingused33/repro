# Reproduction Objectives — ITBound: Information-Theoretic Causal Bounds under Unmeasured Confounding (arXiv:2601.17160)

- **Paper**: *Information-Theoretic Causal Bounds under Unmeasured Confounding* (Yonghan Jung, Bogyeong Kang — [arXiv:2601.17160](https://arxiv.org/abs/2601.17160), v4 revision)
- **Repository**: `yonghanjung/Information-Theretic-Bounds@1eb2d87` (`itbound v0.1.1`)
- **Hardware**: Local CPU (`bin/caja . --hilos 2`, offline after installing pinned `reproduction/arxiv_v4/requirements.txt` in Python 3.12; `0` Colab units).
- **Pre-registration date**: 2026-12-15 (committed and pushed prior to execution).

## Primary Numerical Claims to Verify (arXiv v4 Figures & README Summary)

### O1 — From-Scratch Refit of All 200 Paper Experiments (`run_paired.py --stage archive` + `run_paper.py oracle` + `run_paper.py collect`)
Refit all 200 archived cases from scratch (25 replicates per condition, 5 divergences `KL/TV/Hellinger/Chi2/JS`, two-fold cross-fitting), writing all outputs to `/logs/`:
- **O1a — IHDP treated-arm ribbon (`n=500`, 25 fits, bundled official IHDP CSV)**:
  - Mean fitted intervals cover **`200/200`** displayed units (tol. `≥ 198/200`).
  - Mean width: first quarter **`4.77`** (tol. `±0.40`), last quarter **`4.02`** (tol. `±0.40`).
- **O1b — Student-$t_3$ synthetic ribbon (`n=10,000`, 25 fits)**:
  - Mean fitted intervals cover **`198/198`** eligible query points (tol. `≥ 196/198`).
  - Mean width: first quarter **`38.46`** (tol. `±3.0`), last quarter **`10.18`** (tol. `±1.0`).
- **O1c — Debiasing vs. Naive Gaussian sample-size study (`n ∈ {100, 200, 400, 800, 1600, 3200}`, 25 paired fits each)**:
  - At `n = 3,200`: mean penalized width **`19.74`** (debiased) vs. **`20.82`** (naive) (tol. `±1.5`, with `debiased < naive`).
  - At `n = 3,200`: upper-endpoint RMSE against 20,000-observation oracle **`4.24`** (debiased) vs. **`4.43`** (naive) (tol. `±0.40`, with `debiased < naive`).

### O2 — Upstream Test Suite (`pytest tests/`, 32 test modules)
- Run `pytest -q tests/` on unmodified `src/` (`100%` pass expected; any skips/failures documented explicitly).

## Verdict Criteria
- **R3** if O1a, O1b, and O1c reproduce from scratch within pre-registered tolerances on unmodified `src/`.
- **R3 partial (<scope>)** if only a subset of O1a–O1c finishes within the 2-hour CPU budget and meets tolerances.
- **R2** if platform (`x86_64` Linux vs. `arm64` macOS) or protocol differences prevent exact comparison on O1.
- **R4 pending double review** if O1a–O1c systematically diverge from published values under the same code and seeds.


## Execution status / deviations
- **2026-12-16 (Completed on local `x86_64` Linux CPU, 0 Colab units)**: Executed `pytest -q tests/`, `run_paper.py oracle`, all `200/200` `run_paired.py --stage archive` fits (across 2 parallel 1-thread shards in `bin/caja --hilos 2`), and `run_paper.py collect` offline with pinned `reproduction/arxiv_v4/requirements.txt` (`Python 3.12.16`).
- **Two-pass resume**: Initial `pytest` completed prior to a host local pause (`Modo juego`); the 200 archive fits completed across two consecutive sandbox passes (`3h` + `2h`) using the repository's native per-case checkpoints in `logs/fit-banks/` with zero lost work.
