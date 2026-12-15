# Reproduction Objectives — JustGRPO (arXiv:2601.15165)

- **Paper**: *The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models* (Zanlin Ni et al., LeapLab Tsinghua University & Alibaba Group — **ICML 2026 Outstanding Paper Award**)
- **Repository**: `LeapLabTHU/JustGRPO`
- **Official checkpoints evaluated**:
  - `nzl-thu/LLaDA-Instruct-JustGRPO-Code` (HumanEval and MBPP)
  - `nzl-thu/LLaDA-Instruct-JustGRPO-Math500` (MATH-500)
  - `nzl-thu/LLaDA-Instruct-JustGRPO-GSM8K` (GSM8K)
  - Tokenizer: `GSAI-ML/LLaDA-8B-Instruct`
- **Hardware**: Google Colab **NVIDIA A100 (40 GB VRAM)**, unmodified `torchrun --nproc-per-node=1 eval.py` (`bfloat16`, `gen_length=256`, `steps=256`, `block_length=32`, `temperature=0`, `seed=113`, `batch_size=1`).
- **Pre-registration date**: 2026-12-15 (committed and pushed prior to execution).

## Primary Numerical Claims to Verify (Table 1, p. 8 & Table 2, p. 9)

### O1 — Benchmark accuracy at `gen_length=256, steps=256, block_length=32`
Run unmodified `eval.py` over the complete official evaluation datasets (`datasets/HumanEval.jsonl.gz`, `datasets/mbpp.jsonl`, `ankner/math-500`, `gsm8k`):

- **O1a — HumanEval (`pass@1`, 164 problems)** with `nzl-thu/LLaDA-Instruct-JustGRPO-Code`:
  - Published (Table 1 p. 8 / Table 2 p. 9): **`49.4%`** · Tolerance: **`±2.5 pp`** (`[46.9%, 51.9%]`)
- **O1b — MATH-500 (exact match, 500 problems)** with `nzl-thu/LLaDA-Instruct-JustGRPO-Math500`:
  - Published (Table 1 p. 8 / Table 2 p. 9): **`45.1%`** · Tolerance: **`±2.0 pp`** (`[43.1%, 47.1%]`)
- **O1c — MBPP (`pass@1`, 500 problems)** with `nzl-thu/LLaDA-Instruct-JustGRPO-Code`:
  - Published (Table 1 p. 8 / Table 2 p. 9): **`52.4%`** · Tolerance: **`±2.0 pp`** (`[50.4%, 54.4%]`)
- **O1d — GSM8K (exact match, 1,319 problems)** with `nzl-thu/LLaDA-Instruct-JustGRPO-GSM8K`:
  - Published (Table 1 p. 8 / Table 2 p. 9): **`89.1%`** · Tolerance: **`±1.5 pp`** (`[87.6%, 90.6%]`)

## Additional Checks (Not Counted Toward Global Verdict)
- **A1 — Base checkpoint sanity check on HumanEval** (`GSAI-ML/LLaDA-8B-Instruct`, Table 4 p. 19 reports `40.5%` confidence-based Pass@1; run if session budget permits).

## Verdict Criteria
- Per row: `✔` = same checkpoint, full dataset, unmodified `eval.py`, and `|obtained − published| ≤ tolerance`; `✘` = same conditions, outside tolerance (either direction); `≈` = subset or protocol difference; `—` = not executed or no published number.
- Global: **R3** if O1a–O1d all achieve `✔`; **R3 partial (<scope>)** if a subset of full O1 benchmarks achieve `✔` while others do not finish within session limits; **R2** if none meet exact-protocol `✔`; **R4 pending double review** if official checkpoints fall systematically outside tolerance.
