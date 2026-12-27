# Reproduction Report — Recurloop Transformer (`arXiv:2612.03907`)

- **Paper**: *Recurloop Transformer: Superposition Across Depth and Tokens* — Wenjun Feng, Yifei Shen, Hao Liu, Jinbo Sun, Haoxiang Guan, Guang Liang, Xiaoqian Cheng, Zhouchen Lin, Bin Shao, Jiyan He ([arXiv:2612.03907](https://arxiv.org/abs/2612.03907), 2026)
- **Official repository**: [zgcagi/Recurloop@7eeb4d8](https://github.com/zgcagi/Recurloop/tree/7eeb4d84aa5f359cdac17a3511446d0c3871f0d0) (unmodified upstream source)
- **Evaluated official checkpoints** (SHA-256 verified against each Hugging Face repo's `provenance.json`):
  - `zgcagi/Recurloop-113M` (`model_sha256`: `be7baf670edd43033a05c9bc270dd5f6e9c71c6111ac2dc35dc0520097cb3077`)
  - `zgcagi/Recurloop-400M` (`model_sha256`: `375f12b8b2f561753db7a71be0b0a93c32586c9410e0b4047a756a375dbeeb45`)
  - `zgcagi/Recurloop-1.3B` (`model_sha256`: `e2ee2a58d4c0450fb83323c686f47eaa7be4de231ea7bcb4f81cca78f44d40cb`)
- **Verdict**: **R2** (corrected on 2026-12-27; first published as R3)
- **Date**: 2026-12-16
- **Compute**: Local `NVIDIA GeForce RTX 5060 Ti` (`8 GB` VRAM, Blackwell `sm_120`, `PyTorch 2.15.0+cu132`, offline inside `bin/caja --gpu`) + Colab `NVIDIA L4` (`22 GB` VRAM, `PyTorch 2.14.1+cu130`, `transformers 4.57.6`, `8h 54m`, **`24.68` Colab units**: `2244.82 → 2220.14`)
- **Author notification**: [zgcagi/Recurloop#4](https://github.com/zgcagi/Recurloop/issues/4) (`OPEN`)

## Correction (2026-12-27)

This report was first published with verdict R3. The criteria fixed in `objectives.md` give R2 when only a subset runs, and `1.3B math500` never produced a result, because our setup script left out a dependency. That run is the largest model in the `math500` scaling claim (41.20% published), so the claim was checked only at 113M and 400M. The first version said that the run was missing, but called it secondary and still gave R3. The measured numbers have not changed, and nothing was run again for this correction.

## Summary

We ran the unmodified official evaluator `python -m evaluation.public_eval` (`ParallelKV`, `K=2, T=8`, `BF16`, `reference` backend) on the SHA-256-verified official checkpoints (`113M`, `400M`, `1.3B`). All **6/6 executed benchmarks** (**3/3** O1 multiple-choice benchmarks on `1.3B` and **3/4** O2 math reasoning benchmarks across `113M`, `400M`, and `1.3B`) reproduce the published Table 2 / `evaluation/paper_results.json` scores within pre-registered tolerances (`±2.5 pp` for O1, `±3.0 pp` for O2), including an exact **`0.00 pp`** match on `Recurloop-1.3B` `gsm8k` (`966/1,319 = 73.24%` vs. `73.24%`).

Two planned items were not executed (`—`): `1.3B math500` (local `8 GB` RTX 5060 Ti hit a WSL2 CUDA mapping OOM, and our Colab `L4` setup script omitted `antlr4-python3-runtime==4.11.*` required by `_minerva_math_utils.py`) and `benchmarks.latency` (`113M`), which requires `flash_attn` (`recurloop/fast_engine.py:15`).

## Numerical Comparison (Table 2 / `evaluation/paper_results.json`)

| Objective | Model | Benchmark | N | Published | Reproduced | Δ (pp) | Tol. | Status | Hardware | Time (s) | Log |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- | ---: | --- |
| O1 | `Recurloop-1.3B` | `openbookqa` (0-shot) | 500 | 39.20% (`196/500`) | **38.80%** (`194/500`) | −0.40 | ±2.5 | ✔ | RTX 5060 Ti | 1,104.8 | [`eval_1.3B_openbookqa.json`](logs/eval_1.3B_openbookqa.json) |
| O1 | `Recurloop-1.3B` | `arc_challenge` (25-shot) | 1,172 | 52.30% (`613/1,172`) | **50.51%** (`592/1,172`) | −1.79 | ±2.5 | ✔ | Colab L4 | 10,093.8 | [`recurloop_colab_summary.json`](logs/recurloop_colab_summary.json) |
| O1 | `Recurloop-1.3B` | `winogrande` (5-shot) | 1,267 | 63.93% (`810/1,267`) | **64.56%** (`818/1,267`) | +0.63 | ±2.5 | ✔ | RTX 5060 Ti | 2,236.2 | [`eval_1.3B_winogrande.json`](logs/eval_1.3B_winogrande.json) |
| O2 | `Recurloop-113M` | `math500` (4-shot) | 500 | 5.00% (`25/500`) | **4.00%** (`20/500`) | −1.00 | ±3.0 | ✔ | RTX 5060 Ti | 9,283.2 | [`eval_113M_math500.json`](logs/eval_113M_math500.json) |
| O2 | `Recurloop-400M` | `math500` (4-shot) | 500 | 17.60% (`88/500`) | **15.80%** (`79/500`) | −1.80 | ±3.0 | ✔ | RTX 5060 Ti | 15,336.5 | [`eval_400M_math500.json`](logs/eval_400M_math500.json) |
| O2 | `Recurloop-1.3B` | `gsm8k` (8-shot) | 1,319 | 73.24% (`966/1,319`) | **73.24%** (`966/1,319`) | **0.00** | ±3.0 | ✔ | Colab L4 | 22,475.2 | [`recurloop_colab_summary.json`](logs/recurloop_colab_summary.json) |
| O2 | `Recurloop-1.3B` | `math500` (4-shot) | 500 | 41.20% (`206/500`) | — | — | ±3.0 | — | — | — | [`recurloop_colab_summary.json`](logs/recurloop_colab_summary.json) |
| O3 | `113M/400M/1.3B` | SHA-256 integrity (`provenance.json`) | 3 | 3/3 hashes | **3/3 exact** | 0 | exact | ✔ | Local + L4 | — | [`recurloop_summary.json`](logs/recurloop_summary.json), [`recurloop_colab_summary.json`](logs/recurloop_colab_summary.json) |
| O3 | `Recurloop-113M` | `benchmarks.latency` | — | 87–93% speed | — | — | — | — | Local | 3.2 | [`recurloop_summary.json`](logs/recurloop_summary.json) |

Additionally, `python -m evaluation.paper` (`paper_check_1.3B` in [`recurloop_summary.json`](logs/recurloop_summary.json)) confirmed offline that the 10-task mean computed from `evaluation/paper_results.json` is `55.647%`, matching `55.65%` in Figure 1a.

## Technical Notes & Deviations

1. **Hardware split (`RTX 5060 Ti 8 GB` → `Colab L4 22 GB`)**: Long-context few-shot `1.3B` benchmarks (`arc_challenge` 25-shot, `math500` 4-shot, `gsm8k` 8-shot) failed on the local `8 GB` WSL2 GPU with `RuntimeError: CUDA driver error: device not ready / Failed to create GPU mapping`. Moving them to a `22 GB` Colab `NVIDIA L4` resolved the OOM and completed `1.3B arc_challenge` (`50.51%`, ✔) and `1.3B gsm8k` (`73.24%`, ✔).
2. **Small accuracy deltas (`−1.79 pp` on `arc_challenge`, `−1.00 / −1.80 pp` on `math500`)**: The repository README explicitly notes that `BF16` GPU/cuBLAS differences can shift greedy tokens and borderline log-likelihoods. Possible cause (not verified): `BF16`/cuBLAS numerical differences between the authors' `H100` hardware and our `RTX 5060 Ti` (`sm_120`) / `NVIDIA L4` (`sm_89`) GPUs, or minor Hugging Face dataset version differences relative to frozen evaluation inputs.
3. **Uninstalled optional dependencies**:
   - `1.3B math500` exited on Colab `L4` (`rc=1`, `30.4 s`) with `ModuleNotFoundError: sympy and antlr4-python3-runtime==4.11.* are required for MATH grading` because our Colab setup script (`scripts/run_on_colab.sh`) omitted `antlr4-python3-runtime==4.11.*` (specified in the `.[grading]` extra). Locally, `antlr4-python3-runtime==4.11.1` was installed and `113M`/`400M math500` completed without errors.
   - `benchmarks.latency` (`O3`) imports `flash_attn_with_kvcache` from `flash_attn` (`recurloop/fast_engine.py:15`), which was not available as a prebuilt wheel for local `PyTorch 2.15.0+cu132` (`sm_120`).
4. **Pre-registration note**: As documented in [`objectives.md`](objectives.md), `openbookqa` and `winogrande` on `1.3B` ran locally on 2026-12-14 before `objectives.md` was committed to git on 2026-12-15; `113M math500`, `400M math500`, `1.3B arc_challenge`, and `1.3B gsm8k` all ran after git pre-registration.

## Artifacts

- **Objectives**: [`objectives.md`](objectives.md)
- **Scripts**: [`scripts/prefetch_local.py`](scripts/prefetch_local.py), [`scripts/run_recurloop_local.py`](scripts/run_recurloop_local.py), [`scripts/run_recurloop_colab.py`](scripts/run_recurloop_colab.py), [`scripts/run_on_colab.sh`](scripts/run_on_colab.sh)
- **Logs**: [`logs/recurloop_summary.json`](logs/recurloop_summary.json), [`logs/recurloop_colab_summary.json`](logs/recurloop_colab_summary.json), [`logs/eval_1.3B_openbookqa.json`](logs/eval_1.3B_openbookqa.json), [`logs/eval_1.3B_winogrande.json`](logs/eval_1.3B_winogrande.json), [`logs/eval_113M_math500.json`](logs/eval_113M_math500.json), [`logs/eval_400M_math500.json`](logs/eval_400M_math500.json), [`logs/colab_usage_before.txt`](logs/colab_usage_before.txt), [`logs/colab_usage_after.txt`](logs/colab_usage_after.txt)
