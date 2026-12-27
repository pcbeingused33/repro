# Empirical Reproduction Report — LLMs Get Lost In Multi-Turn Conversation (arXiv:2505.06120)

- **Paper**: *LLMs Get Lost In Multi-Turn Conversation* ([arXiv:2505.06120](https://arxiv.org/abs/2505.06120), **ICLR 2026 Outstanding Paper Award**)
- **Upstream repository**: [microsoft/lost_in_conversation@c865793](https://github.com/microsoft/lost_in_conversation/tree/c865793fe34a929d316119b0451d01bd9183bcfd)
- **Hardware & environment**: Google Colab **NVIDIA Tesla T4 (15 GB VRAM, peak `6.46 GB`)**, `torch==2.14.1+cu130`, `transformers==5.24.1`, `bitsandbytes` NF4 4-bit quantization, `2h 36m` session (`~3.4` Colab units at `1.32/hr`).
- **Model & protocol**: `NousResearch/Meta-Llama-3.1-8B-Instruct` (4-bit NF4) used as assistant, `user_model`, and `system_model` (`temperature=0.0` for `system_model`), replacing the paper's paid `gpt-4o-mini` simulator; `25` samples × `2` repeats (`50` runs/regime per task) across `math` (GSM8K) and `actions` (BFCL) from `data/sharded_instructions_600.json`.
- **Global verdict**: **R2** *(open local simulator and 4-bit quantization; not comparable to Table 1; `SHARDED` results not valid, see the correction)*
- **Authors notified**: [microsoft/lost_in_conversation#10](https://github.com/microsoft/lost_in_conversation/issues/10) (2026-12-15)

## Correction (2026-12-27)
The first version said that the official simulators ran unmodified. That is true of the files in the repository, but not of the run. Our script replaced the user simulator's reply function at runtime, only for `SHARDED`, to avoid endless loops (`run_bounded_sharded` in `scripts/run_lost_in_conv_colab.py`), and the report did not say so.

That wrapper also has a bug. When the simulator returned the number of a shard that was not pending, the wrapper marked the next shard as revealed but sent the original text. The model could then miss part of the task. `FULL` and `CONCAT` do not go through this code. We did not save the conversations or count how often this happened, so we cannot tell how much of the drop to `0-2%` in `SHARDED` is the effect described in the paper and how much is our error.

The `SHARDED` rows and O3 are now marked `—`, and this report no longer supports the claim that the paper's `FULL ≈ CONCAT ≫ SHARDED` ordering was reproduced. The verdict stays at R2. Nothing was run again for this correction.

## Results
The official simulators (`ConversationSimulatorFull`, and `ConversationSimulatorSharded` with our runtime wrapper) completed all `2,536` LLM calls across `math` and `actions` with `0` runtime errors (`139.73 min`). The measured numbers were (`SHARDED` is not valid as a check, see the correction): on **`actions`**, `FULL = 84.0%` (Table 1: `82.9%`), `CONCAT = 78.0%` (`92.86%` of `FULL`, Table 1: `83.0%`), and `SHARDED = 0.0%` (`−100.0%` relative drop, Table 1: `45.5%`); on **`math`**, `FULL = 42.0%` (Table 1: `63.9%`), `CONCAT = 54.0%` (`128.57%` of `FULL`, Table 1: `62.6%`), and `SHARDED = 2.0%` (`−95.24%` relative drop, Table 1: `37.4%`). Because `SHARDED` collapsed to the `0–2%` floor, O3 unreliability `U` was lower in `SHARDED` (`4.0%` / `0.0%`) than in `FULL` (`28.0%` / `16.0%`). The valid rows are graded `≈` and the global verdict is **R2** due to substituting `gpt-4o-mini` with local 4-bit `Llama-3.1-8B-Instruct`, 4-bit NF4 quantization, `25` samples, and `N=2` repeats.

| Objective | Task / Regime | Table 1 (`gpt-4o-mini`, FP16, `N=10`) | Obtained (`Llama-3.1-8B` NF4, `25×2`) | Verdict | Log |
| --- | --- | --- | --- | --- | --- |
| **O1a** | `math` — `FULL` | `63.9%` | `42.0%` (`best-of-2: 56.0%`) | **≈** | [lost_in_conv_summary.json](logs/lost_in_conv_summary.json) |
| **O1b** | `math` — `SHARDED` (`avg 7.52` turns) | `37.4%` (`−41.5%` rel.) | `2.0%` (`−95.24%` rel.) | **—** | [lost_in_conv_summary.json](logs/lost_in_conv_summary.json) |
| **O1c** | `actions` — `FULL` | `82.9%` | `84.0%` (`best-of-2: 92.0%`) | **≈** | [lost_in_conv_summary.json](logs/lost_in_conv_summary.json) |
| **O1d** | `actions` — `SHARDED` (`avg 7.16` turns) | `45.5%` (`−45.1%` rel.) | `0.0%` (`−100.0%` rel.) | **—** | [lost_in_conv_summary.json](logs/lost_in_conv_summary.json) |
| **O2a** | `math` — `CONCAT` control (`CONCAT/FULL`) | `62.6%` (`98.0%` of `FULL`) | `54.0%` (`128.57%` of `FULL`) | **≈** | [lost_in_conv_summary.json](logs/lost_in_conv_summary.json) |
| **O2b** | `actions` — `CONCAT` control (`CONCAT/FULL`) | `83.0%` (`100.1%` of `FULL`) | `78.0%` (`92.86%` of `FULL`) | **≈** | [lost_in_conv_summary.json](logs/lost_in_conv_summary.json) |
| **O3** | Unreliability gap `U` (`SHARDED` vs. `FULL`, `N=2`) | Higher `U` in `SHARDED` (Sec. 6.2) | `math`: `4.0%` vs. `28.0%`; `actions`: `0.0%` vs. `16.0%` (floor effect at `0–2%`) | **—** | [lost_in_conv_summary.json](logs/lost_in_conv_summary.json) |

## Protocol Deviations and Notes
1. **Local open simulator substitution**: Replacing paid `gpt-4o-mini` with local 4-bit NF4 `NousResearch/Meta-Llama-3.1-8B-Instruct` as `user_model` and `system_model` enables zero-API reproduction but alters multi-turn dynamics. *Possible cause (not verified):* the steeper `SHARDED` collapse (`0–2%` vs. `37.4–45.5%` in Table 1) may be amplified by local 8B simulator JSON extraction and AST parsing errors observed in [colab_run.log](logs/colab_run.log) (`Failed to extract answer after 3 attempts`, `Error decoding AST`), as well as 4-bit NF4 quantization.
2. **Sample count and repeats**: Ran `25` samples × `2` repeats per task (adjusted from `40×2` after an earlier Colab VM preemption, and below the paper's `10` repeats across 6 tasks).
3. **Floor effect on O3**: Because `SHARDED` solved `1/50` runs in `math` and `0/50` in `actions`, `best-of-2 − mean` (`U`) cannot reflect multi-turn variance in this configuration.

## Compute Cost
- Google Colab `Tesla T4`: `2h 36m` (`~3.4` Colab units at `1.32/hr`), `6.46 GB` peak VRAM.
