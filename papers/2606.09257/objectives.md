# Reproduction Objectives — BSTabDiff (arXiv:2606.09257)

- **Paper**: [arXiv:2606.09257](https://arxiv.org/abs/2606.09257) *(NeurIPS 2026 Main Conference)*
- **Upstream Repo**: [zadid6pretam/BSTabDiff@8bfe78b](https://github.com/zadid6pretam/BSTabDiff/tree/8bfe78b1515aa54cbead0362798f3a42a4b8c4d3)

## Target Claims & Tolerances

### O1 — Table 2 (p. 8): `BSTabDiff¶` (Optuna-tuned, no permutation) across 8 HDLSS datasets
- **Claim**: Strict TSTR Logistic Regression (5×5 repeated stratified CV) achieves `86.33%` mean accuracy across `COL`, `LNG`, `GLI`, `SMK`, `AML`, `PRS`, `ARC`, and `TOX`, outperforming all 10 baselines (`W/T/L = 8/0/0`, SMOTE `81.80%`, TabDiff `81.89%`).
- **Control**: Deterministic `Real (TRTR)` baseline must match Table 2 and Table A3.1 within `±0.5 pp`.
- **Tolerance**: `±3.0 pp` per dataset (stochastic generative CV) and preserving the headline superiority over SMOTE/TabDiff.

### O2 — Table 2 (p. 8): `BSTabDiff§` (default 10,000 diffusion epochs)
- **Claim**: Comparable or higher accuracy; at least `COL` `83.26 ± 12.40%`, `LNG` `95.96 ± 2.85%`, `GLI` `82.35 ± 8.96%` (remaining datasets if time allows).
- **Tolerance**: `±3.0 pp` (subject to CPU time budget).

### O3 — Table A3.1 (p. 30): `GO-BS` / `GO-BS-FC` feature ordering on the low-cost datasets (`COL`, `LNG`, `AML`, `TOX`, `PRS`)
- **Claim** (Acc % / AUC %):
  - `COL`: GO-BS `82.87 ± 9.94` / `88.78 ± 9.61`; GO-BS-FC `83.21 ± 10.09` / `89.35 ± 9.17`
  - `LNG`: GO-BS `94.20 ± 4.26` / `99.57 ± 0.40`; GO-BS-FC `94.58 ± 4.28` / `99.55 ± 0.42`
  - `AML`: GO-BS `85.33 ± 7.82` / `89.88 ± 9.77`; GO-BS-FC `88.38 ± 7.68` / `94.69 ± 6.89`
  - `TOX`: GO-BS `89.35 ± 6.61` / `89.76 ± 3.39`; GO-BS-FC `89.11 ± 7.32` / `90.01 ± 3.30`
  - `PRS`: GO-BS `84.57 ± 9.78` / `81.57 ± 9.50`; GO-BS-FC `83.94 ± 8.46` / `81.70 ± 8.41`
- **Tolerance**: `±3.0 pp` in Acc and AUC, plus the qualitative check that `GO-BS-FC` keeps or slightly improves AUC over `GO-BS`.

## Out of Scope
The 10 external baselines of Table 2 and the 2000-trial Optuna search; evaluators with downloadable/proprietary weights (TabPFN-2.5, TANDEM); absolute energy/CO2e of Table 1.

## What Was Actually Executed (added after the runs, 2026-12-14)
These objectives are an English rendering of the ones fixed before running. Of them, O1 was run in full; O2 was not completed; of O3 only `COL GO-BS` was completed (`COL GO-BS-FC` partial; `LNG`, `AML`, `TOX`, `PRS` not run). See `report.md`.
