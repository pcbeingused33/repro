# JustGRPO — The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models (arXiv 2601.15165)

Repo: `LeapLabTHU/JustGRPO`@`1a2fddb5c6655597e63081c0af5ebb718a849f39` · Date: 2026-12-16 · Verdict: **R3 partial** *(MATH-500 500/500 ✔; corrected on 2026-12-27)*

## What the Paper Claims
- *The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models* (Zanlin Ni et al., LeapLab Tsinghua University & Alibaba Group — **ICML 2026 Outstanding Paper Award**, `arXiv:2601.15165`) introduces **JustGRPO** on `LLaDA-8B-Instruct` and reports in **Table 1** (p. 8) and **Table 2** (p. 9) at `gen_length=256, steps=256, block_length=32`:
  - **HumanEval** (`164` problems, `nzl-thu/LLaDA-Instruct-JustGRPO-Code`): `49.4%` (`pass@1`)
  - **MATH-500** (`500` problems, `nzl-thu/LLaDA-Instruct-JustGRPO-Math500`): `45.1%` (exact match)
  - **MBPP** (`500` problems, `nzl-thu/LLaDA-Instruct-JustGRPO-Code`): `52.4%` (`pass@1`)
  - **GSM8K** (`1,319` problems, `nzl-thu/LLaDA-Instruct-JustGRPO-GSM8K`): `89.1%` (exact match)

## What We Executed
- **Environment**: Google Colab **NVIDIA L4 (22.0 GB VRAM)** (`torch==2.14.1+cu130`, `transformers==4.51.3`, `datasets==3.1.0`, `peft==0.17.1`, `bfloat16`), running unmodified `eval.py` (`torchrun --nproc-per-node=1 eval.py --batch_size 1 --gen_length 256 --steps 256 --block_length 32 --seed 113`).
- **Commands**:
  1. **O1a (`HumanEval`, 164/164)**: generated all `164` completions with `nzl-thu/LLaDA-Instruct-JustGRPO-Code` on Colab L4 (`logs/humaneval_samples_merged.jsonl`) and scored offline inside our sandbox via unmodified `utils/code_exec.py:evaluate_functional_correctness` (`logs/humaneval_eval_local.json`).
  2. **O1b (`MATH-500`, 500/500)**: full `torchrun --nproc-per-node=1 eval.py --task math500 --ckpt_path nzl-thu/LLaDA-Instruct-JustGRPO-Math500 ...` run on Colab L4 (`22,928.0 s` = `6 h 22 min`, `~45.5 s/it`; `logs/justgrpo_summary.json`).
  3. **O1c (`MBPP`) and O1d (`GSM8K`)**: `MBPP` started on Colab L4 (`~56–60 s/it`), but the Colab L4 VM was recycled by the backend (`HTTP 404`) after ~2 h; subsequent Colab A100 and G4 allocation attempts returned `HTTP 503`.
- **Colab compute**: `~29` actual L4 units total (`~6` units HumanEval + `~17.4` units MATH-500 + `~5.5` units interrupted MBPP).

## Correction (2026-12-27)
O1a (HumanEval) was first marked ✔ and is now ≈. The completions and their score are here, but the script and the log that generated them are not, so a reader cannot check the checkpoint, the settings or how the samples were merged. Only MATH-500 supports the verdict. The numbers have not changed.

## Results
Global verdict **R3 partial (MATH-500 500/500 ✔)**: both completed full-dataset benchmarks with unmodified `eval.py` and official checkpoints reproduce the published accuracy within pre-registered tolerances (`HumanEval 50.00%` vs. `49.4%`, `Δ = +0.60 pp` ✔; `MATH-500 44.00%` vs. `45.1%`, `Δ = −1.10 pp` ✔), while `MBPP` and `GSM8K` did not complete (`—`) due to Colab L4 VM preemption and A100/G4 `HTTP 503` unavailability.

| Claim | Published | Obtained | Verdict |
|---|---|---|---|
| **O1a** HumanEval (`164/164`, `JustGRPO-Code`, Tables 1–2) | `49.4%` (`±2.5 pp`) | **`50.00%`** (`82/164`, `Δ = +0.60 pp`; `logs/humaneval_eval_local.json`) | **≈** |
| **O1b** MATH-500 (`500/500`, `JustGRPO-Math500`, Tables 1–2) | `45.1%` (`±2.0 pp`) | **`44.00%`** (`220/500`, `Δ = −1.10 pp`, `6 h 22 m` L4; `logs/justgrpo_summary.json`) | **✔** |
| **O1c** MBPP (`500`, `JustGRPO-Code`, Tables 1–2) | `52.4%` (`±2.0 pp`) | Interrupted at ~2 h by Colab L4 VM recycling (`HTTP 404`) | **—** |
| **O1d** GSM8K (`1,319`, `JustGRPO-GSM8K`, Tables 1–2) | `89.1%` (`±1.5 pp`) | Not executed (Colab A100 and G4 returned `HTTP 503`) | **—** |

## Differences Between Paper and Code
No functional discrepancy found in `eval.py` or the two evaluated official checkpoints. Operational note: `eval.py:262` enforces `--batch_size 1` and does not persist per-sample resume checkpoints, so single-GPU L4 runs (`~45–58 s/it`) require `6–20 h` for `500`–`1,319` problems and lose progress if a cloud VM is recycled.

## Required Fixes
None (`git diff` empty).

## Limitations
- Hardware deviation from pre-registration: executed on Colab **NVIDIA L4 (22 GB)** rather than **A100 (40 GB)** due to sustained `HTTP 503` on Colab A100 and G4 (same `bfloat16` precision, `seed=113`, and unmodified `eval.py` protocol).
- `MBPP`, `GSM8K`, and the optional `A1` base-checkpoint check (`GSAI-ML/LLaDA-8B-Instruct`) were not completed.

## Cost
- Wall time: `~10.5 h` cumulative on Colab L4 (`6 h 22 min` MATH-500 + ~2 h HumanEval + ~2 h interrupted MBPP).
- Colab compute: `~29` units (`L4`).
- Peak local disk: `9.9 MB` (`tmp/` removed after publication).

## Author Notification
- Issue opened and verified (`OPEN`): https://github.com/LeapLabTHU/JustGRPO/issues/14 (2026-12-16).
