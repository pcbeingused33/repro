# Reproduction Objectives — DFlash: Block Diffusion for Flash Speculative Decoding (arXiv:2602.06036)

- **Paper**: *DFlash: Block Diffusion for Flash Speculative Decoding* (Jian Chen, Yesheng Liang, Zhijian Liu — UC San Diego / Z-Lab, **ICML 2026**)
- **Repository**: `z-lab/dflash` · **Official checkpoints**:
  - `Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16`
  - `Qwen/Qwen3-4B` + `z-lab/Qwen3-4B-DFlash-b16`
- **Hardware**: Google Colab **NVIDIA G4 (RTX PRO 6000) / A100 / L4** (never H100), official `transformers` backend (`bfloat16`, `sdpa`), non-thinking mode (`--reasoning off`), `temperature=0` (greedy), `block_size=16`, `max_new_tokens=2048`. *(Note: Table 1 p. 6 was measured on an NVIDIA H200 GPU; mean acceptance length `τ` is hardware-independent up to minor `bfloat16` tie-breaking, whereas `Speedup` is hardware-dependent.)*
- **Pre-registration date**: 2026-12-15 (committed and pushed prior to execution).

## Primary Numerical Claims to Verify (Table 1, p. 6)

### O1 — Average acceptance length (`τ`) on **Qwen3-8B** (`T=0`, `reasoning=off`, `block_size=16`)
Follow `dflash/benchmark.py` (`_select_dataset` with `seed=42`, per-request mean `τ`, `max_new_tokens=2048`) across all 5 built-in benchmarks:
- **Full datasets** (exact comparison `✔/✘` against Table 1 p. 6; tolerance `±0.50` on `τ`):
  - **O1a — `mt-bench`** (full 80/80 prompts, 160 turns): published **`τ = 4.24`** (tol. `±0.50`)
  - **O1b — `humaneval`** (full 164/164 prompts): published **`τ = 6.50`** (tol. `±0.50`)
  - **O1c — `mbpp`** (full 257/257 prompts, `sanitized/test`): published **`τ = 5.95`** (tol. `±0.50`)
- **128-sample subsets** (`--max-samples 128`, `seed=42`, matching the official README example; graded `≈` because of subset evaluation):
  - **O1d — `math500`** (128/500): published **`τ = 7.87`** (ref. `±0.80`)
  - **O1e — `gsm8k`** (128/1,319): published **`τ = 6.54`** (ref. `±0.80`)

### O2 — Generalization of `τ` on **Qwen3-4B** (`z-lab/Qwen3-4B-DFlash-b16`, `T=0`, `reasoning=off`, `block_size=16`)
- **Full datasets** (Table 1 p. 6; tolerance `±0.50` on `τ`):
  - **O2a — `mt-bench`** (full 80/80): published **`τ = 4.35`**
  - **O2b — `humaneval`** (full 164/164): published **`τ = 6.64`**
  - **O2c — `mbpp`** (full 257/257): published **`τ = 6.09`**
- **128-sample subsets** (`≈`):
  - **O2d — `math500`** (128/500): published **`τ = 7.84`**
  - **O2e — `gsm8k`** (128/1,319): published **`τ = 6.53`**

## Additional Checks (Not Counted Toward Global Verdict)
- **A1 — End-to-end decoding speedup on non-H200 GPU**: report `baseline_tpot / dflash_tpot` alongside Table 1 H200 references (`Q3-8B`: `GSM8K 5.15×`, `MATH-500 6.08×`, `HumanEval 5.14×`, `MBPP 4.65×`, `MT-Bench 2.75×`; `Q3-4B`: `5.15× / 6.09× / 5.21× / 4.78× / 2.85×`). Graded `≈` because GPU differs from H200.
- **A2 — Greedy lossless token equivalence (`temperature=0`)**: report fraction of turns where `block_size=16` token IDs match `block_size=1` identically (no published numeric rate in paper → `—`).

## Verdict Criteria
- **R3** if O1a, O1b, and O1c (full Qwen3-8B benchmarks) achieve `✔` within `±0.50` on `τ` using unmodified `z-lab/dflash` code.
- **R3 partial (<scope>)** if only a subset of full O1 benchmarks achieve `✔` within session time.
- **R2** if only subsets execute or protocol deviations prevent exact `✔` on O1.
- **R4 pending double review** if `τ` on full datasets falls outside `±0.50` vs. Table 1.


## Execution status / deviations
- **2026-12-15 (Hardware split across two Colab sessions)**: `O1a` (`Qwen3-8B` `mt-bench`, 80/80) completed on Google Colab `NVIDIA A100-SXM4-40GB` (`5,739.3 s`); after an orchestration `SIGPIPE` exit on the local polling loop and peak-hour `A100` unavailability, the remaining runs resumed on Google Colab `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4`, `95.0 GB VRAM`) using the same unmodified `z-lab/dflash@1a3834c` code and `transformers==5.25.0`.
- **2026-12-15 (Power outage during `O2e`)**: All 6/6 full-dataset claims (`O1a–O1c`, `O2a–O2c`) and 3/4 128-sample subsets (`O1d`, `O1e`, `O2d`) completed and synced to `logs/dflash_summary.json`. `O2e` (`Qwen3-4B` `gsm8k`, 128-sample subset) was interrupted at `80/128` (`τ=6.175`, `4.41×`, recorded in `logs/colab_live.log`) by a local power outage and is graded `—` (not completed).
- **2026-12-15 (`transformers` version requirement)**: Initial run with the default Colab `transformers` raised `TypeError: Cache.activate_past_recording() got an unexpected keyword argument 'recurrent_states_to_keep'` (`logs/colab_run.log`); pinning `transformers==5.25.0` from `pyproject.toml [local]` resolved it with zero patches to `z-lab/dflash`.
