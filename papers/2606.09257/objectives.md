# Reproduction Objectives — BSTabDiff (arXiv:2606.09257)

- **Paper**: [arXiv:2606.09257](https://arxiv.org/abs/2606.09257) *(NeurIPS 2026 Main Conference)*
- **Upstream Repo**: [zadid6pretam/BSTabDiff@8bfe78b](https://github.com/zadid6pretam/BSTabDiff/tree/8bfe78b1515aa54cbead0362798f3a42a4b8c4d3)

## Target Claims & Tolerances

### O1 — Table 2 (p. 8): `BSTabDiff¶` (Optuna-tuned, no permutation) across 8 HDLSS datasets
- **Claim**: Strict TSTR Logistic Regression (5×5 repeated stratified CV) achieves `86.33%` mean accuracy across `COL`, `LNG`, `GLI`, `SMK`, `AML`, `PRS`, `ARC`, and `TOX`, outperforming all 10 baselines (`W/T/L = 8/0/0`, SMOTE `81.80%`, TabDiff `81.89%`).
- **Control**: Deterministic `Real (TRTR)` baseline must match Table 2 and Table A3.1 within `±0.10 pp`.
- **Tolerance**: `±3.0 pp` per dataset (stochastic generative CV) and preserving the headline superiority over SMOTE/TabDiff.

### O2 — Table 2 (p. 8): `BSTabDiff§` (default 10,000 diffusion epochs)
- **Claim**: Comparable or higher accuracy (`COL` `83.26%`, `LNG` `95.96%`, `GLI` `82.35%`).
- **Tolerance**: `±3.0 pp` (subject to CPU time budget).

### O3 — Table A3.1 (p. 30): `GO-BS` / `GO-BS-FC` feature ordering on `COL`
- **Claim**: `COL GO-BS` `82.87 ± 9.94%` Acc / `88.78 ± 9.61%` AUC; `COL GO-BS-FC` `83.21 ± 10.09%` Acc / `89.35 ± 9.17%` AUC.
- **Tolerance**: `±3.0 pp` in Acc and AUC.
