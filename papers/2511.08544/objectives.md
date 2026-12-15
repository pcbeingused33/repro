# Reproduction Objectives — LeJEPA (arXiv:2511.08544)

- **Paper**: *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* (Randall Balestriero, Yann LeCun)
- **Repository**: `rbalestr-lab/lejepa` @ `c293d291ca87cd4fddee9d3fffe4e914c7272052`
- **Original local fixation date**: 2026-12-14 (git-registered on 2026-12-15 before resuming/relaunching full 800-epoch GPU run).

## Primary Numerical Claims to Verify (`MINIMAL.md`, Sections 4–6)

### O1 — Unit & statistical test suite (`pytest tests/ -k "not ddp"`)
- Install `lejepa` in an isolated local CPU environment and run `pytest tests/ -k "not ddp"`, verifying `100%` pass on `EppsPulley`, `SlicingUnivariateTest`, and normality tests.

### O2 — Heuristic-free SSL on ImageNette (`MINIMAL.md`: `ViT/s-8`, `128×128`, 800 epochs, `SIGReg`)
- Run the exact `MINIMAL.md` training loop (`lamb=0.02`, `V=4`, `proj_dim=16`, `lr=2e-3`, `bs=256`, `epochs=800`, `seed=0`, BF16, no stop-grad, no EMA, no gradient clipping, replacing `wandb.log` with local JSONL/CSV) on `frgfm/imagenette` (`160px`, `9,469` train / `3,925` val).
- Published reference (`MINIMAL.md`): **`90.7%`** online linear probe top-1 accuracy · Tolerance: **`±2.5 pp`** (`[88.2%, 93.2%]`), with `0` NaNs/Infs.

### O3 — Collapse prevention (`lamb=0.0` ablation, 50 epochs) and loss–accuracy correlation
- Run a 50-epoch control with `lamb=0.0` (no SIGReg) under identical hyperparameters and verify representation collapse (probe accuracy and embedding effective rank drop sharply vs. `lamb=0.02` at epoch 50).
- Compute Spearman rank correlation between `train/lejepa` epoch loss and `test/acc` over O2 training.

## Verdict Criteria
- **R3** if O1 passes 100%, O2 completes 800 epochs within `±2.5 pp` of `90.7%` with `0` NaNs, and O3 confirms collapse at `lamb=0.0` and strong loss–accuracy correlation.
- **R2** if O2 must be shortened in epochs/resolution due to runtime or dependency limits.
- **R4 pending double review** if under identical `MINIMAL.md` hyperparameters training diverges/collapses or finishes `>5 pp` below `90.7%`.

## Execution status / deviations
- **2026-12-14 (interrupted A100 run)**: An earlier Colab A100 run completed `ablation_no_sigreg_50ep` (`acc=9.38%, rank=1.03`) and reached `ep 250/800` on `lejepa_minimal_800ep` (`acc=84.31%`, `rank=17.13` at ep 200) before Colab reclaimed the VM at `02:24 UTC`. Will relaunch cleanly with periodic checkpoint/JSON sync once an A100/G4/L4 slot is free.
