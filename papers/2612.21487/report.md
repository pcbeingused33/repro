# Empirical Reproduction Report — `2612.21487` (FLEx)

- **Paper**: *Thanks for Failing: Better Test-Time Search from Wrong Attempts* (Zirui Wang, Shishir G. Patil et al., Meta FAIR & UC Berkeley, [arXiv:2612.21487](https://arxiv.org/abs/2612.21487))
- **Upstream repository**: [facebookresearch/flex@a00ac13](https://github.com/facebookresearch/flex/tree/a00ac13105e5945203ca5d71eb748c8746376f80) (unmodified; `git diff` empty)
- **Pre-registered objectives**: [objectives.md](objectives.md)
- **Verdict**: **R3**
- **Compute**: Google Colab NVIDIA L4 22 GB (`~10.6` Colab units; `3h 47m` main run + `0.30` u. for a first run that stopped because `ninja` was not on `PATH`)
- **Authors notified**: [facebookresearch/FLEx#4](https://github.com/facebookresearch/FLEx/issues/4)

## Results

**Correction (2026-12-30):** this report said that `requirements.txt` omits `ninja`. That was wrong. `vllm==0.23.0` and `flashinfer-python==0.6.12` both declare it, and resolving the unmodified `requirements.txt` gives `ninja==1.13.2`. The likely cause of the first failure is on our side: our launcher called the virtualenv's `python` by its full path without activating the environment, so `venv/bin` was not on `PATH`. The line about `ninja` in the execution notes of [objectives.md](objectives.md) has the same mistake and is kept as written. The measured numbers and the R3 verdict do not change.

Unmodified `facebookresearch/flex@a00ac13` (`Qwen/Qwen3-4B`, `vllm==0.23.0`, `torch==2.11.0+cu130`, `transformers==5.12.0`, Colab L4 22 GB) reproduces all **3/3 engine-matched IFBench (`300/300`)** Table 1 arms within pre-registered `±4.0 pp` tolerances and preserves `FLEx > pass@8 > rev@8` (✔): **`flex8` = `48.67%`** (`146/300`, vs. `46.00%`, `Δ = +2.67 pp`), **`pass8 --force_flex_engine` = `43.00%`** (`129/300`, vs. `44.00%`, `Δ = −1.00 pp`), and **`rev8 --force_flex_engine` = `36.67%`** (`110/300`, vs. `36.83%`, `Δ = −0.16 pp`). The `O2` AIME 2025 probe (`max_model_len=163840`) requires `22.5 GiB` KV cache vs. `10.82 GiB` available on 22 GB L4 (`—`).

### Table 1 Comparison — `Qwen/Qwen3-4B` on IFBench (`300/300` tasks, `seed=42`, `k=8`, `temp=0.7`)

| Objective | Mode (`scripts/core/run_eval.py`) | Solved / N | Measured (`solve@8`) | Paper (Table 1) | Δ (pp) | Tol. | Runtime (L4) | Status |
| --- | --- | :---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **O1a** | `flex8` (`λ=0.8, α=1e-5`) | `146 / 300` | `48.67%` | `46.00%` | `+2.67` | `±4.0` | `5,153.0 s` | ✔ |
| **O1b** | `pass8 --force_flex_engine` | `129 / 300` | `43.00%` | `44.00%` | `−1.00` | `±4.0` | `1,552.9 s` | ✔ |
| **O1c** | `rev8 --force_flex_engine` | `110 / 300` | `36.67%` | `36.83%` | `−0.16` | `±4.0` | `8,063.9 s` | ✔ |
| **O1 ordering** | `FLEx > pass@8 > rev@8` | — | `+5.67 pp` / `+12.00 pp` | `+2.00 pp` / `+9.17 pp` | — | strict order | — | ✔ |
| **O2** | `aime25` (`max_model_len=163840`) | probe `rc=1` | not run (`22.5 GiB` KV > `10.82 GiB`) | `44.00% / 38.00% / 24.67%` | — | `±5.0` | `73.2 s` | — |
| **A1** | Data prep (`setup_benchmarks.sh` + `prep_ifbench.py`) | `793` rows | `ifbench_test` `300`, `aime25` `30` | `300` / `30` | `0` | exact | — | ✔ |

All measured numbers come directly from [logs/flex_summary.json](logs/flex_summary.json), [logs/colab_setup.log](logs/colab_setup.log), and [logs/o2_probe_error.txt](logs/o2_probe_error.txt).

### Per-Turn Conditional Solve Rate Dynamics (IFBench `300/300`)

The per-turn pass rates in [logs/flex_summary.json](logs/flex_summary.json) confirm the mechanism described in the paper: all three arms start at virtually identical turn-0 accuracy (`flex8`: `29.00%`, `pass8`: `29.67%`, `rev8`: `28.67%`). On subsequent turns among remaining unsolved problems:
- **Sequential Revision (`rev8`)** collapses quickly after turn 1 (`7.48% → 2.02% → 0.52% → 1.04% → 0.00% → 0.52% → 0.00%`), solving only 24 additional tasks across turns 1–7 (`86 → 110`).
- **FLEx (`flex8`)** maintains positive solve probability across every turn (`10.80% → 4.21% → 4.95% → 4.62% → 1.21% → 3.68% → 1.91%`), solving 59 additional tasks across turns 1–7 (`87 → 146`).

### Setup & Packaging Notes
1. **`ninja` must be on `PATH`** *(corrected 2026-12-30)*: `requirements.txt` already installs `ninja` through `vllm` and `flashinfer-python`, but `flashinfer` calls it as a program. Our first run used `venv/bin/python` without activating the environment and failed with `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'`. The run that worked both added `venv/bin` to `PATH` and installed `ninja` explicitly, so our logs do not separate the two. Activating the environment, as `REPRODUCE.md` says, should be enough.
2. **CUDA 13 wheel variance (`REPRODUCE.md`)**: As noted in the repository's `REPRODUCE.md`, PyPI `torch==2.11.0` ships `+cu130` rather than `+cu128`, drawing different sampling trajectories while remaining within `±2.67 pp` of all three published Table 1 numbers.
3. **AIME 2025 VRAM requirement**: Serving `Qwen/Qwen3-4B` with `--max_model_len 163840` requires `22.5 GiB` of KV cache alone (vLLM reports `10.82 GiB` available on a 22 GB L4, maximum sequence length `78,784`), so `O2` requires an A100-40GB / H100 / multi-GPU host.

## Environment & Reproduction Scripts
- **Hardware**: Google Colab NVIDIA L4 (22 GB VRAM), x86_64 Linux
- **Software**: Python `3.11.18`, `torch==2.11.0+cu130`, `vllm==0.23.0`, `transformers==5.12.0`, `math-verify==0.9.0`, `ninja`, IFBench pinned at `1091c4c3`
- **Scripts**: [scripts/run_flex_colab.py](scripts/run_flex_colab.py), [scripts/run_on_colab.sh](scripts/run_on_colab.sh)
- **Logs**: [logs/flex_summary.json](logs/flex_summary.json), [logs/colab_setup.log](logs/colab_setup.log), [logs/o2_probe_error.txt](logs/o2_probe_error.txt)
