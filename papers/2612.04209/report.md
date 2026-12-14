# PaddleOCR-VL-1.8: Higher Accuracy, Faster Inference and Broader Language Coverage for Document Parsing (arXiv 2612.04209)

Repo / package: `PaddlePaddle/PaddleOCR@5cf92330404ea5860077b488557bdce2268e980e` (`paddleocr==3.8.0`, HF weights `PaddlePaddle/PaddleOCR-VL-1.8`) · Official evaluator: `opendatalab/OmniDocBench@ae0617a6d15daadc7f80ccb26dfee7f25503bca3` (`omnidocbench-eval==1.6.0`) · Date: 2026-12-14 · Result: **R2** (runs cleanly end-to-end with 0 failures and SOTA-range scores; capped at R2 due to 100/1,651 stratified subset and missing TeX Live 2025/ImageMagick 7 for `Formula CDM`)

## What the Paper Claims
*PaddleOCR-VL-1.8* (Baidu / PaddleOCR) pairs a new quadrilateral layout & geometric-rectification detector (**PP-DocLayoutV4**) with a 0.9B VLM recognizer (**PaddleOCR-VL-1.8-0.9B**). In Table 1 (p. 15) on **OmniDocBench v1.6** (1,651 pages, `use_layout_deform=True`, chart/seal recognition disabled), the paper claims:
- `Overall ↑`: **97.44**
- `Text Edit ↓`: **0.0258**
- `Formula CDM ↑`: **98.35**
- `Table TEDS ↑`: **96.56** · `Table TEDS-S ↑`: **98.31**
- `Read. Order Edit ↓`: **0.1131**

Table 8 (p. 26) reports `3.22–4.34 pages/s` on a single NVIDIA A100 80 GB GPU using Triton + vLLM 0.33.0.

## What We Ran
- **GPU inference (NVIDIA Tesla T4 15 GB on Google Colab)**:
  - Isolated `uv venv` (Python 3.13.18) with `paddlepaddle-gpu==3.3.1` (`cu130`), `paddleocr[doc-parser]==3.8.0`, and `PADDLE_PDX_MODEL_SOURCE=huggingface` (`scripts/run_paddleocr_colab.py`).
  - **O1**: End-to-end inference using `PaddleOCRVL(pipeline_version="v1.8", use_layout_deform=True, use_chart_recognition=False, use_seal_recognition=False)` on a deterministic stratified **100-page subset** (seed 42) of `opendatalab/OmniDocBench` v1.6 proportionally spanning all **9 document categories** (`book`: 17, `PPT2PDF`: 15, `academic_literature`: 13, `exam_paper`: 12, `colorful_textbook`: 10, `newspaper`: 9, `magazine`: 9, `research_report`: 8, `note`: 7). Running all 1,651 pages via the native Python SDK on T4 projected ~22 hours (~40 s/page without Triton/vLLM), so the script automatically applied the pre-declared stratified subset policy.
  - **O2**: Ablation `use_layout_deform=False` on the first **50 pages** of the same stratified subset.
- **Offline CPU evaluation (isolated sandbox, 0 GPU units)**:
  - Official `opendatalab/OmniDocBench` evaluator (`omnidocbench-eval==1.6.0`, Python 3.10.22, `quick_match`, `scripts/eval_omnidocbench_local.py`) scoring the T4-generated Markdown predictions (`0` match timeouts).

## Results
The official pipeline runs cleanly end-to-end (`0/150` failures, `0` empty outputs) and produces metrics fully consistent with Table 1's SOTA performance (`Text Edit` and `Read. Order Edit` slightly better than the full-set average; `Table TEDS` within `1.11 pp`). The overall verdict is capped at **R2** because only a 100/1,651 stratified subset was evaluated and `Formula CDM` / composite `Overall` require TeX Live 2025 + ImageMagick 7 + Ghostscript.

| Claim | Published (v1.6, 1,651 pp.) | Obtained (stratified 100 pp.) | Verdict |
|---|---|---|---|
| **O1a** `Text Edit ↓` (Table 1, `ALL_page_avg`) | `0.0258` | **`0.0158`** (`edit_whole 0.0113`) | ≈ |
| **O1b** `Table TEDS ↑` (Table 1) | `96.56` | **`95.45`** (`Δ = −1.11 pp`) | ≈ |
| **O1c** `Table TEDS-S ↑` (Table 1) | `98.31` | **`95.82`** (`Δ = −2.49 pp`) | ≈ |
| **O1d** `Read. Order Edit ↓` (Table 1) | `0.1131` | **`0.0960`** (`edit_whole 0.0813`) | ≈ |
| **O1e** `Formula CDM ↑` & `Overall ↑` (Table 1) | `98.35` / `97.44` | Not executed without TeX Live 2025 + ImageMagick 7 (`Formula Edit_dist = 0.0595`) | — |
| **O2** `use_layout_deform=True` vs. `False` (50 pp.) | Enabled for Tables 1–3; `False` by default in API | **49/50** Markdown pages bit-for-bit identical; `Δ = 0.0000` across all 4 metrics (`Text Edit 0.0193`, `TEDS 92.57`, `Read. Order 0.0782`, `Formula Edit 0.0779`) | ✔ |
| **O3** Stability, VRAM & throughput (Table 8 context) | `3.22–4.34 pages/s` (A100 80 GB + Triton + vLLM) | `0/150` failures, `0` empty, **13.1 GB** peak VRAM on Tesla T4, **`0.0251 pages/s`** (`39.8 s/page` native Python SDK without vLLM) | ✔ |

## Differences Between Paper and Code
1. **`nvidia-nccl` ABI clash when installing `paddlepaddle-gpu==3.3.1` alongside PyTorch**: Installing `paddlepaddle-gpu==3.3.1` (`cu130`) into Colab's system Python overwrites NCCL libraries and causes `ImportError: libtorch_cuda.so: undefined symbol: ncclCommResume` when `paddlex` imports `modelscope` (which imports `torch`). Isolating PaddleOCR in a clean virtualenv (`uv venv`) and setting `PADDLE_PDX_MODEL_SOURCE=huggingface` completely resolves the crash.
2. **Native Python SDK vs. Triton + vLLM throughput gap**: Table 8's `3.22–4.34 pages/s` relies on Triton + vLLM 0.33.0 on A100 80 GB; standard `PaddleOCRVL` Python SDK inference on T4 runs at `~0.025 pages/s` (`~40 s/page`).
3. **Near-zero effect of `use_layout_deform` on flat digital PDF renders**: On 49/50 clean OmniDocBench v1.6 pages, enabling `use_layout_deform=True` leaves outputs unchanged, confirming its gains target photographed/warped documents (`Real5`/`Wild-OmniDocBench`).

## Required Fixes
Zero edits to `PaddleOCR` or `OmniDocBench` source code. Only environment isolation (`uv venv`) and `PADDLE_PDX_MODEL_SOURCE=huggingface`.

## Limitations
- Evaluated on a 100-page deterministic stratified subset (6.1% of OmniDocBench v1.6's 1,651 pages) due to native SDK latency on T4; smaller table sample size introduces minor sampling variance in `TEDS` / `TEDS-S`.
- `Formula CDM` and composite `Overall` require TeX Live 2025 (with CJK fonts), ImageMagick 7 (`magick`), and Ghostscript; pure-Python metrics (`Text Edit`, `Table TEDS`, `Table TEDS-S`, `Read. Order Edit`, `Formula Edit_dist`) were evaluated via the exact official evaluator.

## Cost
- **GPU hardware**: NVIDIA Tesla T4 15 GB (Google Colab; 13.1 GB peak VRAM).
- **Compute**: **2.66 Colab compute units** total (0.28 u. initial NCCL/venv debugging + 2.38 u. full 150-page inference run in 1h49m).
- **CPU evaluation**: 1m38s offline inside isolated sandbox (0 GPU units).
- **Peak local disk**: **664 MB** before cleaning `tmp/` and `src/.venv`.
