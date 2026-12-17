# Reproduction Objectives — Nemotron-Cascade (`arXiv:2512.13607`)

- **Paper**: *Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models* — NVIDIA (`arXiv:2512.13607`, NeurIPS 2026 Best Paper)
- **Official public checkpoints (Hugging Face)**:
  - `nvidia/Nemotron-Cascade-14B-Thinking`
  - `nvidia/Nemotron-Cascade-8B` (unified model supporting `/think` and `/no_think` modes)
- **Public benchmarks (Hugging Face)**:
  - `HuggingFaceH4/aime_2024` (`n = 30` problems)
  - `MathArena/aime_2025` (`n = 30` problems)
  - `google/IFEval` (`n = 541` prompts, `prompt_level_strict_accuracy`)
- **Pre-registration date**: 2026-12-17 (committed and pushed before running any inference)
- **Planned environment**: Google Colab **NVIDIA G4 (`RTX PRO 6000 Blackwell`, `96 GB` VRAM)**, BF16 inference via `vllm` following Appendix B (p. 40): `temperature = 0.6`, `top_p = 0.95`, up to `64K` thinking budget with YaRN `factor = 2.0` on AIME (`avg@8` per problem to stay well within the 80-unit budget cap) and `32K` max response length on IFEval (`avg@4`).

## Explicit Exclusions
- Cascade RL training pipeline (2,232 multi-stage RL steps).
- `ArenaHard` (requires proprietary `GPT4-Turbo-2024-0409` judge), `SWE-bench Verified` (multi-GB per-repo Docker harness), and `MMLU`/`MMLU-Pro` (`26,000+` questions at 64K thinking budget).

## Objectives and Tolerances

### O1 (Primary) — Mathematical Reasoning Without Tools (`AIME 2024` & `AIME 2025`, Table 1, p. 7)
Evaluate in thinking mode (`temperature = 0.6`, `top_p = 0.95`, `max_tokens = 65536` with YaRN 2.0, `pass@1` reported as `avg@8` over all `30` problems per year, exact integer verification in `0..999`):
- **`nvidia/Nemotron-Cascade-14B-Thinking`**:
  - `AIME 2024 (no tools)`: published **`89.7%`** (Table 1, p. 7). Tolerance: **`±5.0 pp`**.
  - `AIME 2025 (no tools)`: published **`83.3%`** (Table 1, p. 7). Tolerance: **`±5.5 pp`**.
- **`nvidia/Nemotron-Cascade-8B` (`/think` mode)**:
  - `AIME 2024 (no tools)`: published **`89.5%`** (Table 1, p. 7). Tolerance: **`±5.0 pp`**.
  - `AIME 2025 (no tools)`: published **`80.1%`** (Table 1, p. 7). Tolerance: **`±5.5 pp`**.

### O2 (Secondary) — Instruction Following (`IFEval strict prompt`, Table 1, p. 7)
Evaluate all `541` prompts of `google/IFEval` (`temperature = 0.6`, `top_p = 0.95`, `max_tokens = 32768`, `avg@4`) with the deterministic IFEval verifier:
- **`nvidia/Nemotron-Cascade-8B` (`/no_think` mode, per Appendix B p. 40)**: published **`90.2%`** (`prompt strict`). Tolerance: **`±2.5 pp`**.
- **`nvidia/Nemotron-Cascade-14B-Thinking` (thinking mode)**: published **`81.9%`** (`prompt strict`). Tolerance: **`±3.0 pp`**.
