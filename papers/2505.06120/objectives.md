# Reproduction Objectives — LLMs Get Lost In Multi-Turn Conversation (arXiv:2505.06120)

- **Paper**: *LLMs Get Lost In Multi-Turn Conversation* (Philippe Laban, Hiroaki Hayashi, Yingbo Zhou, Jennifer Neville — Microsoft Research & Salesforce Research, **ICLR 2026 Outstanding Paper Award**)
- **Repository**: `microsoft/lost_in_conversation` (`data/sharded_instructions_600.json` included)
- **Hardware**: Google Colab **NVIDIA Tesla T4 (15 GB VRAM)**, open-weights Table 1 model (`NousResearch/Meta-Llama-3.1-8B-Instruct`, NF4 4-bit).
- **Original local fixation date**: 2026-12-14 (git-registered on 2026-12-15 before relaunch after an interrupted Colab T4 session).

## Primary Numerical Claims to Verify (Table 1 & Section 6)

### O1 — Severe performance degradation in `SHARDED` vs. `FULL` on `Llama-3.1-8B-Instruct`
- Using the official simulators (`ConversationSimulatorFull` and `ConversationSimulatorSharded`) on real samples from `data/sharded_instructions_600.json` in two deterministic Table 1 tasks (**`math`** — GSM8K and **`actions`** — BFCL function calling), evaluate **40 samples per task** with **`N=2` repeats** across all 3 regimes (`FULL`, `CONCAT`, `SHARDED`):
  - **Published reference (Table 1, `Llama3.1-8B-Instruct`, 10 repeats with `gpt-4o-mini` simulator)**:
    - `Math`: `FULL = 63.9%`, `CONCAT = 62.6%` (`98.0%` of FULL), `SHARDED = 37.4%` (`58.5%` of FULL; drop of **−26.5 pp / −41.5% relative**).
    - `Actions`: `FULL = 82.9%`, `CONCAT = 83.0%` (`100.1%` of FULL), `SHARDED = 45.5%` (`54.9%` of FULL; drop of **−37.4 pp / −45.1% relative**).
    - Overall (6 tasks): `CONCAT/FULL = 91.6%`, `SHARDED/FULL = 62.5%` (**−37.5%**).
  - Check whether `SHARDED` exhibits a ≥ 20% relative drop vs. `FULL` on both tasks while `CONCAT` retains most of `FULL` (`CONCAT ≫ SHARDED`).

### O2 — `CONCAT` vs. `FULL` control (collapse is not information loss in shards)
- Verify that concatenating the same shards in a single turn (`CONCAT`) retains ~85–100% of `FULL` performance.

### O3 — Increased unreliability (`U`) in `SHARDED` vs. `FULL` (Section 6.2)
- With `N=2` repeats per instruction, measure per-sample inconsistency (fraction of tasks with mixed pass/fail or `best-of-N − mean` gap) and verify higher unreliability in `SHARDED` than in `FULL`.

## Protocol Note (Proprietary Simulator Substitution)
- The paper uses `gpt-4o-mini` (paid OpenAI API) as `user_model` and `system_model` in the simulator, with full-precision target inference and 10 repeats. To reproduce without proprietary API keys or external cost, we use local `Llama-3.1-8B-Instruct` (NF4 4-bit on T4) as `user_model` and `system_model` (`temperature=0.0` for `system_model` JSON extraction/classification). Under our verdict rules, substituting the simulator model, quantization (4-bit NF4), sample count, and repeat count makes all rows qualitative (`≈`) and caps the global verdict at **R2**.

## Verdict Criteria
- Per row: `≈` (simulator model `Llama-3.1-8B` vs. `gpt-4o-mini`, NF4 4-bit quantization, and `N=2` repeats differ from Table 1).
- Global: **R2** if the official simulators run without patching `src/` and qualitatively reproduce the `FULL ≈ CONCAT ≫ SHARDED` pattern; **R4 pending double review** if `SHARDED` consistently matches or exceeds `FULL` on both tasks.

## Execution status / deviations
- **2026-12-14 (interrupted run)**: A first Colab T4 session (`N_SAMPLES=35, N_REPEATS=2`) reached `math 25/35` (50 runs/regime: `FULL=60.0% | CONCAT=52.0% | SHARDED=10.0%`) before the Colab VM was reclaimed at 02:24 UTC without final JSON download.
- **2026-12-15 (relaunch)**: Adjusted `N_SAMPLES=25` (50 runs/regime per task across both `math` and `actions`, down from `40` in original objectives) and added periodic local sync of `lost_in_conv_summary.json` so both tasks finish reliably within a single T4 runtime window.
- **2026-12-15 (completed)**: Finished `25` samples × `2` repeats on both `math` and `actions` (`2,536` LLM calls, `0` script errors, `139.73 min`, `6.46 GB` peak VRAM on Tesla T4). Global verdict: **R2** as pre-registered (qualitative confirmation of `FULL ≈ CONCAT ≫ SHARDED`; O3 unreliability gap inverted by floor effect because `SHARDED` dropped to `0–2%`).
- **Correction (2026-12-27)**: `SHARDED` ran with a runtime wrapper of ours that was not disclosed and has a bug, so its results are not valid as a check. See `report.md`.
