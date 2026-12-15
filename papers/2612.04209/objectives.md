# Reproduction Objectives — PaddleOCR-VL-1.8 (arXiv:2612.04209)

- **Paper**: *PaddleOCR-VL-1.8: Higher Accuracy, Faster Inference and Broader Language Coverage for Document Parsing* (`arXiv:2612.04209`, Baidu / PaddleOCR team)
- **Official repository / package**: `PaddlePaddle/PaddleOCR` (observed commit `5cf92330404ea5860077b488557bdce2268e980e`, PyPI package `paddleocr==3.8.0`)
- **Public weights**: `PaddlePaddle/PaddleOCR-VL-1.8` on Hugging Face (`PP-DocLayoutV4` + `PaddleOCR-VL-1.8-0.9B`, ungated)
- **Official evaluator and benchmark**: `opendatalab/OmniDocBench` (commit `ae0617a6d15daadc7f80ccb26dfee7f25503bca3`, HF dataset `opendatalab/OmniDocBench` v1.6, 1,651 pages)
- **Date fixed before running experiments**: 2026-12-14

## Quantitative Objectives

### O1 — End-to-End Evaluation on OmniDocBench v1.6 (Table 1, p. 15)
- **Paper configuration (§4.1, p. 14 and model card)**: full pipeline `PaddleOCRVL(pipeline_version="v1.8", use_layout_deform=True)` (`PP-DocLayoutV4` + `PaddleOCR-VL-1.8-0.9B`, geometric rectification enabled, chart and seal recognition disabled, default thresholds).
- **Published metrics (Table 1, `v1.6_full`, 1,651 pages)**:
  - `Overall ↑`: **97.44** (tolerance `±0.8`)
  - `Text Edit ↓`: **0.0258** (tolerance `±0.005`)
  - `Formula CDM ↑`: **98.35** (tolerance `±1.0`)
  - `Table TEDS ↑`: **96.56** (tolerance `±1.0`)
  - `Table TEDS-S ↑`: **98.31** (tolerance `±1.0`)
  - `Read. Order Edit ↓`: **0.1131** (tolerance `±0.01`)
- **Coverage and cost policy**: first measure real latency over 10 pages on Colab GPU (`L4`). If all 1,651 pages fit within `≤ 45 min` (e.g., with accelerated inference/batching or vLLM), evaluate the full **1,651/1,651** set. If the standard SDK exceeds that time/unit budget, execute a deterministic stratified subset (seed 42, covering all document types) of **at least 200–300 pages** and explicitly document the reduced scope without removing O1.
- **Note on CDM**: the official `OmniDocBench` evaluator computes `Text Edit`, `Table TEDS`, `Table TEDS-S`, `Read. Order Edit`, and `Formula Edit_dist` in pure Python; `Formula CDM` requires `pdflatex` + Ghostscript + ImageMagick 7 (`magick`). **We will attempt to enable CDM on Colab**; if CDM system dependencies (e.g., TeX Live CJK + ImageMagick 7) prevent compiling CDM within the VM budget, report the 4 exact Table 1 metrics + `Formula Edit_dist` and explicitly document the absence of `Formula CDM` / composite `Overall`.

### O2 — Sensitivity to the Default Flag `use_layout_deform`
- The `PaddleOCR-VL-1.8` model card notes that `use_layout_deform` is disabled (`False`) by default in the API, but enabled (`True`) in Tables 1–3.
- Compare `use_layout_deform=True` vs. `use_layout_deform=False` on a fixed 50-page subset of OmniDocBench v1.6 (seed 42), reporting the delta in `Text Edit`, `Table TEDS`, and `Read. Order Edit`.

### O3 — Inference Throughput and Memory (Context for Table 8, p. 26)
- Record end-to-end pages/s, peak GPU VRAM, and failure/empty-page rate on Colab GPU, documenting hardware/backend differences vs. Table 8 (A100 80 GB + Triton + vLLM 0.33.0: `3.22–4.34 pages/s`).

## Out of Scope
- Training / CPT–SFT–RL post-training of the 0.9B model or `PP-DocLayoutV4`.
- Secondary massive benchmarks (`Real5-OmniDocBench`: 6,775 pages, `Wild-OmniDocBench`, `MDPBench` 17 languages) and private internal benchmarks (Tables 5–7).

## Execution status / deviations (added post-execution, 2026-12-14)
- **GPU & sample-size commitment NOT MET**: Instead of `L4` and at least `200–300` pages, inference ran on **Colab Tesla T4** (15 GB) over **100/1,651 stratified pages** (seed 42, all 9 document categories) because native Python SDK latency was `~39.8 s/page` (`1h49m` for 100 + 50 pages).
- **CDM commitment NOT EXECUTED**: Enabling `Formula CDM` (TeX Live 2025 + CJK + ImageMagick 7 + Ghostscript) was not executed; `Formula CDM` and composite `Overall` are marked `—`.
- **O2 & O3**: Executed on 50 pages / 150 total pages respectively, with no published target numbers to compare against (`—`).
