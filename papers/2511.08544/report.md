# Empirical Reproduction Report — LeJEPA (arXiv:2511.08544)

- **Paper**: *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544))
- **Upstream repository**: [rbalestr-lab/lejepa@c293d29](https://github.com/rbalestr-lab/lejepa/tree/c293d291ca87cd4fddee9d3fffe4e914c7272052)
- **Hardware & environment**:
  - **O1**: Local CPU (isolated offline sandbox, `2` threads, `0` Colab units).
  - **O2 + O3**: Google Colab **NVIDIA RTX PRO 6000 Blackwell Server Edition (`G4`, `94.97 GB` VRAM, peak `9.53 GB`)**, `torch==2.14.1+cu130`, `timm==1.0.31`, BF16, `3h 40m` (`~45` Colab units at `12.35/hr`).
- **Global verdict**: **R2** *(O1 `pytest` failed `27` tests + `6` errors in `tests/test_epps_pulley.py`; O2 reached `90.32%` best at epoch `591` and `89.48%` at epoch `600` with `0 NaNs`, but Colab reclaimed the G4 VM before completing `800` epochs)*
- **Authors notified**: [galilai-group/lejepa#53](https://github.com/galilai-group/lejepa/issues/53) (2026-12-15)

## Results
The exact `MINIMAL.md` training loop (`ViT/s-8`, `128×128`, `SIGReg(knots=17, slices=256)`, `lamb=0.02`, `V=4`, `proj_dim=16`, `lr=2e-3`, `bs=256`, `seed=0`, BF16, no stop-gradient, no EMA, no gradient clipping) trained stably on `frgfm/imagenette` (`9,469` train / `3,925` val) with **`0` NaN/Inf steps** through **epoch `600/800`**, reaching **`90.32%`** online linear-probe top-1 accuracy at epoch `591` (`89.48%` at epoch `600`, `effective_rank = 28.03`, vs. published `90.7%` at `800` epochs, `Δ = −0.38 pp` at peak). Because Colab reclaimed the G4 VM at `~3h 40m` before reaching `800` epochs (graded `≈` per our pre-registered rule) and O1 `pytest` recorded `27` failures and `6` errors in `tests/test_epps_pulley.py` (`✘`), the global verdict is **R2**.

| Objective | Check / Experiment | Published Reference | Obtained | Verdict | Log |
| --- | --- | --- | --- | --- | --- |
| **O1** | `pytest tests/ -k "not ddp"` (Local CPU) | `100%` pass | `483` passed, **`27` failed, `6` errors** (`10.37 s`; all in `tests/test_epps_pulley.py`, e.g. `EppsPulley.__init__() got an unexpected keyword argument 't_range'`) | **✘** | [o1_cpu.log](logs/o1_cpu.log) |
| **O2** | `MINIMAL.md` `ViT/s-8 + SIGReg` (`lamb=0.02`, BF16, ImageNette `160px`, target `800` epochs) | **`90.7%`** top-1 online linear probe (`±2.5 pp`, `800` epochs, `0 NaNs`) | Preempted after **`ep 600/800`** (`10,966.5 s`, `0 NaNs`): **`best = 90.32%` (`@591`)**, **`ep 600 = 89.48%`**, `rank = 28.03` | **≈** | [lejepa_summary.json](logs/lejepa_summary.json), [training_milestones.log](logs/training_milestones.log) |
| **O3a** | Collapse control `lamb=0.0` (`50` epochs, no SIGReg) | Representation collapse vs. `lamb=0.02` (no published exact figure) | Completed `50/50` (`917.6 s`): **`21.43%`** (`best 25.96%@38`), **`effective_rank = 1.36`**, `train_inv = 9e-6`, `train_sigreg = 103.0` vs. `lamb=0.02` at ep 50: **`53.63%`**, **`rank = 10.07`**, `train_sigreg = 3.14` | **—** | [lejepa_summary.json](logs/lejepa_summary.json), [training_milestones.log](logs/training_milestones.log) |

## Additional Checks (Not Counted Toward Global Verdict)
- **Loss–accuracy trajectory (`ep 1 → 600`, 16 logged milestones in [training_milestones.log](logs/training_milestones.log))**: `train_lejepa` decreased monotonically from `0.7770` (`ep 1`, `acc = 22.11%`) to `0.0876` (`ep 600`, `acc = 89.48%`), while `effective_rank` grew `3.87` (`ep 1`) → `10.07` (`ep 50`) → `13.71` (`ep 100`) → `17.69` (`ep 200`) → `23.19` (`ep 400`) → `28.03` (`ep 600`).

## Observed Issues and Deviations
1. **Stale unit tests in `tests/test_epps_pulley.py` (`c293d29`)**: `EppsPulley.__init__()` no longer accepts `t_range` and other legacy arguments referenced by `tests/test_epps_pulley.py`, causing all `27` failures and `6` errors in O1 (`483` other tests pass).
2. **Colab G4 VM preemption after `3h 40m`**: Periodic JSON sync preserved `ablation_no_sigreg_50ep` (`50/50`) and `lejepa_minimal_800ep` through `ep 600/800`. We did not restart from epoch 0 to stay below our 80 compute-unit per-paper cap (`~45` units spent).

## Compute Cost
- Google Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell`): `3h 40m` (`~45` Colab units at `12.35/hr`) + Local CPU `<1 min` (`0` units).
