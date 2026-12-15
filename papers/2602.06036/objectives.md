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
