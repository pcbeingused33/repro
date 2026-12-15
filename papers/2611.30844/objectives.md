# Reproduction Objectives — DyLoMo-DiT (arXiv:2611.30844)

- **Paper**: *DyLoMo-DiT: Dynamic Looped Mixture-of-Experts Diffusion Transformers* (Lernie Li, Yuanliu Liu, Pengfei Xiong, Wei Zhang)
- **Repository**: `OneBoxCream/DyLoMo-DiT` @ `4cecebb9e147a08139247a359461988c448e63ee`
- **Public checkpoints**: `OneCreamBox/DyLoMo-DiT-ImageNet256` (`B`, `L`, `XL` 400k & `XL` 1.6M, seed 42)
- **Original local fixation date**: 2026-12-14 (git-registered on 2026-12-15 prior to GPU execution).

## Primary Numerical Claims to Verify

### O1 — Exact parameter/GMAC accounting (`Table 2`, `tools/count_gmac.py`) & `pytest` (Local CPU)
- Run `pytest -q` over `tests/` and `python tools/count_gmac.py --paper --skip-t2i`, verifying:
  - `DyLoMo-DiT-B`: `128.5M` total / `75.8M` active, **`23.1` GMAC**
  - `DyLoMo-DiT-L`: `451.3M` total / `278.3M` active, **`80.1` GMAC**
  - `DyLoMo-DiT-XL`: `686.6M` total / `411.3M` active, **`117.8` GMAC**

### O2 — ImageNet 256×256 generative quality (`Table 2`, `DyLoMo-DiT-B` 400k, seed 42, ADM evaluator)
- Run unmodified `sample_ddp.py` (`--steps 250 --cfg-scale 1.5 --precision fp32 --seed 0 --label-seed 42`) and the official ADM evaluator (`openai/guided-diffusion/evaluations/evaluator.py` against `VIRTUAL_imagenet256_labeled.npz`).
- Full target: **50,000 samples** compared against Table 2:
  - **FID = `19.16`** (tol. `±1.0`), **sFID = `5.56`** (tol. `±0.5`), **IS = `70.2`** (tol. `±3.0`), **Precision = `0.68`** (tol. `±0.03`), **Recall = `0.55`** (tol. `±0.03`).
- If initial throughput exceeds budget (`>15` Colab units), document the deviation and evaluate `10,000` samples (capping O2 to `≈` / R2).

### O3 — Emergent noise-level routing mechanism (`Section 4`, `Figure 3`, `Appendix F`, `DyLoMo-DiT-XL` 400k)
- Measure (a) JS divergence of expert routing distributions across the transition $t \in [550, 650]$ (`~0.30` nats) vs. adjacent within-regime steps (`~0.005` nats), and (b) rate at which pre-loop layers follow the conditioned timestep $t_c$ under noise/timestep swap ($t_x \neq t_c$): published **`95.5%`** (tolerance `>90%` / `±5.5 pp`).

## Verdict Criteria
- **R3** if O1 passes 100%, O2 completes 50,000 samples within tolerance on all 5 ADM metrics, and O3 confirms the routing transition and `>90%` $t_c$-following rate.
- **R3 partial (<scope>)** if O1 GMACs and/or O3 pass within tolerance while O2 is reduced to `<50,000` samples or O1 `pytest` has documented environment failures.
- **R2** if O2 must be reduced to `<50,000` samples and no primary claim meets exact `✔`.
- **R4 pending double review** if under full 50,000-sample official settings metrics diverge substantially from Table 2 or O1/O3 fail.

## Execution status / deviations
- **2026-12-14 (O1 local CPU)**: `o1_cpu.log` completed (`pytest` had `25` passed, `15` skipped, `6` failed due to `torch._grouped_mm` 16-byte alignment error on CPU `bf16` and shard-record tests). Launching O2 + O3 on Colab `Tesla T4` (15 GB, FP32) on 2026-12-15.
