# Reproduction Objectives — PaddleOCR-VL-1.8 (arXiv:2612.04209)

- **Paper**: *PaddleOCR-VL-1.8: Higher Accuracy, Faster Inference and Broader Language Coverage for Document Parsing* (`arXiv:2612.04209`, Baidu / PaddleOCR team)
- **Official repository / package**: `PaddlePaddle/PaddleOCR@5cf92330404ea5860077b488557bdce2268e980e` (`paddleocr==3.8.0`)
- **Public weights**: `PaddlePaddle/PaddleOCR-VL-1.8` on Hugging Face (`PP-DocLayoutV4` + `PaddleOCR-VL-1.8-0.9B`, ungated)
- **Official evaluator & dataset**: `opendatalab/OmniDocBench@ae0617a6d15daadc7f80ccb26dfee7f25503bca3` (`omnidocbench-eval==1.6.0`, HF `opendatalab/OmniDocBench` v1.6, 1,651 pages)

## Quantitative Objectives Fixed Before Execution

### O1 — End-to-End Evaluation on OmniDocBench v1.6 (Table 1, p. 15)
- **Paper configuration (§4.1, p. 14 & model card)**: Full pipeline `PaddleOCRVL(pipeline_version="v1.8", use_layout_deform=True, use_chart_recognition=False, use_seal_recognition=False)` (`PP-DocLayoutV4` + `PaddleOCR-VL-1.8-0.9B`).
- **Published Table 1 targets (`v1.6_full`, 1,651 pages)**:
  - `Overall ↑`: **97.44** (`±0.8`)
  - `Text Edit ↓`: **0.0258** (`±0.005`)
  - `Formula CDM ↑`: **98.35** (`±1.0`)
  - `Table TEDS ↑`: **96.56** (`±1.0`)
  - `Table TEDS-S ↑`: **98.31** (`±1.0`)
  - `Read. Order Edit ↓`: **0.1131** (`±0.01`)
- **Coverage & CDM policy**: Measure latency on 10 pages first; run all 1,651 pages if projected runtime fits inside budget, otherwise evaluate a deterministic stratified subset (seed 42, covering all document types) and explicitly document the reduced scope. Compute pure-Python official metrics (`Text Edit`, `Table TEDS`, `Table TEDS-S`, `Read. Order Edit`, `Formula Edit_dist`) offline; note `Formula CDM` / composite `Overall` require TeX Live 2025 + ImageMagick 7 + Ghostscript.
- **Execution status**: *Executed on deterministic stratified subset of 100/1,651 pages across all 9 document types on Tesla T4 (~40 s/page via native Paddle Python SDK); `Formula CDM` / `Overall` not executed due to TeX Live 2025 + ImageMagick 7 system dependencies.*

### O2 — Sensitivity to Default `use_layout_deform` Flag
- Compare `use_layout_deform=True` vs. `use_layout_deform=False` (the API default) on a fixed 50-page subset of OmniDocBench v1.6 (seed 42).

### O3 — Throughput, VRAM & Stability (Context for Table 8, p. 26)
- Record pages/s, peak GPU VRAM, and failure/empty-page rate on Colab GPU (noting hardware/backend differences vs. Table 8's A100 80 GB + Triton + vLLM 0.33.0 at `3.22–4.34 pages/s`).

## Out of Scope
- Training / CPT–SFT–RL post-training of the 0.9B recognizer or `PP-DocLayoutV4`.
- Secondary large benchmarks (`Real5-OmniDocBench`, `Wild-OmniDocBench`, `MDPBench`) and private in-house benchmarks (Tables 5–7).
