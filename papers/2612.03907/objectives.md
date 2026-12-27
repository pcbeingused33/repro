# Reproduction Objectives — Recurloop Transformer (arXiv:2612.03907)

- **Paper**: *Recurloop Transformer: Superposition Across Depth and Tokens* (Wenjun Feng et al., 2026)
- **Repository**: `zgcagi/Recurloop` · **Official checkpoints**: `zgcagi/Recurloop-113M`, `400M`, `766M`, `1.3B` (SHA-256 verified against `provenance.json`)
- **Hardware**: Local GPU **NVIDIA GeForce RTX 5060 Ti (8 GB VRAM, Blackwell BF16)** inside `bin/caja . --gpu`.
- **Original local fixation date**: 2026-12-14 (git-registered on 2026-12-15 before resuming remaining tasks after a partial local run).

## Primary Numerical Claims to Verify (Table 2 & `evaluation/paper_results.json`)

### O1 — Multiple-choice (log-likelihood) benchmarks on `Recurloop-1.3B` (`evaluation.public_eval`, Parallel KV `K=2, T=8, BF16`)
- **`openbookqa`** (0-shot, 500 questions): published **`39.20%`** (`196/500`), tolerance **`±2.5 pp`**.
- **`arc_challenge`** (25-shot, 1,172 questions): published **`52.30%`** (`613/1,172`), tolerance **`±2.5 pp`**.
- **`winogrande`** (5-shot, 1,267 questions): published **`63.93%`** (`810/1,267`), tolerance **`±2.5 pp`**.

### O2 — Mathematical reasoning scaling (`math500` / `gsm8k`) across official checkpoints (`evaluation.public_eval`, BF16, `K=2, T=8`)
- `Recurloop-113M` `math500` (500 questions): published **`5.00%`** (`25/500`), tolerance **`±3.0 pp`**.
- `Recurloop-400M` `math500` (500 questions): published **`17.60%`** (`88/500`), tolerance **`±3.0 pp`**.
- `Recurloop-1.3B` `math500` (500 questions): published **`41.20%`** (`206/500`), tolerance **`±3.0 pp`**.
- `Recurloop-1.3B` `gsm8k` (1,319 questions): published **`73.24%`** (`966/1,319`), tolerance **`±3.0 pp`** (README notes GPU/cuBLAS arithmetic changes can affect greedy generation tokens).

### O3 — Artifact integrity and decoding latency (`benchmarks.latency`)
- Verify SHA-256 integrity of `model.safetensors` and `tokenizer.json` against `provenance.json`, and measure Parallel KV (`Full prefix (2)`) overhead vs. `Cached (2)` on `113M` (paper claims retaining `87%–93%` of single-pass decoding speed).

## Verdict Criteria
- **R3** if `evaluation.public_eval` runs unmodified with verified SHA-256 checkpoints, O1 matches within `±2.5 pp`, and O2 confirms scaling within `±3.0 pp`.
- **R2** if only a subset runs or documented GPU/prompt differences prevent exact `✔`.
- **R4 pending double review** if SHA-256-verified official checkpoints fall far below Table 2 on O1 and O2.

## Execution status / deviations
- **2026-12-14 (partial local run)**: Prior to git pre-registration, `paper_check_1.3B` (`mean=55.647%`), `1.3B openbookqa`, and `1.3B winogrande` completed on local RTX 5060 Ti. `benchmarks.latency` failed because `fast_engine.py` requires `flash_attn` (not installed in the local PyTorch cu132 Blackwell `sm_120` environment). `1.3B arc_challenge` hit a transient CUDA driver error and O2 (`math500`, `gsm8k`) had not run yet; remaining tasks will now be executed cleanly with resume support.
- **2026-12-15 to 2026-12-16 (completion on local RTX 5060 Ti + Colab NVIDIA L4)**: `113M math500` and `400M math500` completed on the local RTX 5060 Ti (`8 GB` VRAM). `1.3B` long-context few-shot runs (`arc_challenge`, `math500`, `gsm8k`) failed on the local `8 GB` WSL GPU with `RuntimeError: CUDA driver error: device not ready / Failed to create GPU mapping`, so they were moved to an isolated Colab `NVIDIA L4` (`22 GB` VRAM, `24.68` compute units). `1.3B arc_challenge` (`50.51%`, ✔) and `1.3B gsm8k` (`73.24%`, ✔) completed on `L4`. `1.3B math500` was not completed (`—`) because `run_on_colab.sh` did not install `antlr4-python3-runtime==4.11.*` (required by `evaluation/_minerva_math_utils.py`). `benchmarks.latency` remained `—` due to missing `flash_attn`. Overall verdict: **R3**.
- **Correction (2026-12-27)**: the overall verdict changes from R3 to **R2**. The criteria above give R2 when only a subset runs, and `1.3B math500` has no result. The measured numbers have not changed.
