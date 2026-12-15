# PaddleOCR-VL-1.8: Higher Accuracy, Faster Inference and Broader Language Coverage for Document Parsing (arXiv 2612.04209)

Repo / package: `PaddlePaddle/PaddleOCR@5cf92330404ea5860077b488557bdce2268e980e` (`paddleocr==3.8.0`, HF weights `PaddlePaddle/PaddleOCR-VL-1.8`) · Official evaluator: `opendatalab/OmniDocBench@ae0617a6d15daadc7f80ccb26dfee7f25503bca3` (`omnidocbench-eval==1.6.0`) · Date: 2026-12-14 · Result: **R2** *(runs with 0/150 failures, but evaluated only 100/1,651 pages on T4 vs. pre-registered 200–300 on L4, skipped `Formula CDM`, and all 4 measured Table 1 metrics fall outside the pre-registered tolerances)* · Authors notified: [PaddlePaddle/PaddleOCR#18543](https://github.com/PaddlePaddle/PaddleOCR/issues/18543)

## What the Paper Claims
*PaddleOCR-VL-1.8* (Baidu / PaddleOCR) pairs a quadrilateral layout & geometric-rectification detector (**PP-DocLayoutV4**) with a 0.9B VLM recognizer (**PaddleOCR-VL-1.8-0.9B**). In Table 1 (p. 15) on **OmniDocBench v1.6** (1,651 pages, `use_layout_deform=True`, chart/seal recognition disabled), the paper claims:
- `Overall ↑`: **97.44**
- `Text Edit ↓`: **0.0258**
- `Formula CDM ↑`: **98.35**
- `Table TEDS ↑`: **96.56** · `Table TEDS-S ↑`: **98.31**
- `Read. Order Edit ↓`: **0.1131**

Table 8 (p. 26) reports `3.22–4.34 pages/s` on a single NVIDIA A100 80 GB GPU using Triton + vLLM 0.33.0.

## What We Ran
- **GPU inference (NVIDIA Tesla T4 15 GB on Google Colab; deviation from pre-registered L4)**:
  - Isolated `uv venv` (Python 3.13.18) with `paddlepaddle-gpu==3.3.1` (`cu130`), `paddleocr[doc-parser]==3.8.0`, and `PADDLE_PDX_MODEL_SOURCE=huggingface` (`scripts/run_paddleocr_colab.py`).
  - **O1**: End-to-end inference using `PaddleOCRVL(pipeline_version="v1.8", use_layout_deform=True, use_chart_recognition=False, use_seal_recognition=False)` on a deterministic stratified **100-page subset** (seed 42) of `opendatalab/OmniDocBench` v1.6 proportionally spanning all **9 document categories** (`book`: 17, `PPT2PDF`: 15, `academic_literature`: 13, `exam_paper`: 12, `colorful_textbook`: 10, `newspaper`: 9, `magazine`: 9, `research_report`: 8, `note`: 7). This fell below the pre-registered 200–300 page subset commitment on L4 due to native Python SDK latency (`~39.8 s/page` on T4 without Triton/vLLM).
  - **O2**: Ablation `use_layout_deform=False` on the first **50 pages** of the same stratified subset.
- **Offline CPU evaluation (isolated sandbox, 0 GPU units)**:
  - Official `opendatalab/OmniDocBench` evaluator (`omnidocbench-eval==1.6.0`, Python 3.10.22, `quick_match`, `scripts/eval_omnidocbench_local.py`) scoring the T4-generated Markdown predictions (`0` match timeouts). `Formula CDM` was not attempted/executed.

## Results
Global verdict is **R2**: the official pipeline executes with `0/150` failures and `0` empty outputs, but only a 100/1,651 stratified subset was evaluated (below the pre-registered 200–300 pages on L4), `Formula CDM` / composite `Overall` were not executed, and all four measured Table 1 metrics fall outside their pre-registered tolerances on this 100-page subset (`Text Edit` `Δ = −0.0100` vs. `±0.005`; `Table TEDS` `Δ = −1.11` vs. `±1.0`; `Table TEDS-S` `Δ = −2.49` vs. `±1.0`; `Read. Order Edit` `Δ = −0.0171` vs. `±0.01`). Because these are measured on a 100-page subset rather than the full 1,651 pages, O1a–O1d are marked qualitative (`≈`).

| Claim | Published (v1.6, 1,651 pp., tol) | Obtained (stratified 100 pp., T4) | Verdict |
|---|---|---|---|
| **O1a** `Text Edit ↓` (Table 1, `ALL_page_avg`) | `0.0258` (`±0.005`) | **`0.0158`** (`Δ = −0.0100`, outside `±0.005`; `edit_whole 0.0113`) | ≈ |
| **O1b** `Table TEDS ↑` (Table 1) | `96.56` (`±1.0`) | **`95.45`** (`Δ = −1.11`, outside `±1.0`) | ≈ |
| **O1c** `Table TEDS-S ↑` (Table 1) | `98.31` (`±1.0`) | **`95.82`** (`Δ = −2.49`, outside `±1.0`) | ≈ |
| **O1d** `Read. Order Edit ↓` (Table 1) | `0.1131` (`±0.01`) | **`0.0960`** (`Δ = −0.0171`, outside `±0.01`; `edit_whole 0.0813`) | ≈ |
| **O1e** `Formula CDM ↑` & `Overall ↑` (Table 1) | `98.35` (`±1.0`) / `97.44` (`±0.8`) | Not executed (`Formula Edit_dist = 0.0595`) | — |

### Additional Checks (no published reference number for these conditions)
| Check | Context | Obtained | Verdict |
|---|---|---|---|
| **O2** `use_layout_deform=True` vs. `False` (50 pp.) | No published 50-page delta in paper | **49/50** Markdown pages bit-for-bit identical; `Δ = 0.0000` across all 4 metrics (`Text Edit 0.0193`, `TEDS 92.57`, `Read. Order 0.0782`, `Formula Edit 0.0779`) | — |
| **O3** Stability, VRAM & throughput (T4 native SDK) | Table 8 reports `3.22–4.34 pages/s` on A100 80 GB + Triton + vLLM only | `0/150` failures, `0` empty, **13.1 GB** peak VRAM on Tesla T4, **`0.0251 pages/s`** (`39.8 s/page` native Python SDK without vLLM) | — |

## Differences Between Paper and Code
1. **`nvidia-nccl` ABI clash when installing `paddlepaddle-gpu==3.3.1` alongside PyTorch**: Installing `paddlepaddle-gpu==3.3.1` (`cu130`) into Colab's system Python overwrites NCCL libraries and causes `ImportError: libtorch_cuda.so: undefined symbol: ncclCommResume` when `paddlex` imports `modelscope` (which imports `torch`). Isolating PaddleOCR in a `uv venv` and setting `PADDLE_PDX_MODEL_SOURCE=huggingface` resolves this crash.
2. **Native Python SDK vs. Triton + vLLM throughput gap**: Table 8's `3.22–4.34 pages/s` uses Triton + vLLM 0.33.0 on A100 80 GB; standard `PaddleOCRVL` Python SDK inference on T4 runs at `0.0251 pages/s` (`39.8 s/page`).
3. **Observed effect of `use_layout_deform` on OmniDocBench v1.6**: On 49/50 pages in the 50-page subset, enabling `use_layout_deform=True` did not change the Markdown output. Possible cause (not verified): `use_layout_deform` may primarily affect warped/photographed documents (`Real5`/`Wild-OmniDocBench`) rather than flat digital PDF renders.

## Required Fixes
Zero edits to `PaddleOCR` or `OmniDocBench` source code. Only environment isolation (`uv venv`) and `PADDLE_PDX_MODEL_SOURCE=huggingface`.

## Limitations
- Evaluated only 100 of 1,651 OmniDocBench v1.6 pages (6.1%) on T4, falling short of the pre-registered 200–300 pages on L4. Possible cause (not verified): small sample size on tables and page categories may account for the four metrics falling outside tolerance.
- `Formula CDM` and composite `Overall` were not executed (require TeX Live 2025 with CJK fonts, ImageMagick 7, and Ghostscript).

## Cost
- **GPU hardware**: NVIDIA Tesla T4 15 GB (Google Colab; 13.1 GB peak VRAM).
- **Compute**: **2.66 Colab compute units** total (0.28 u. initial NCCL/venv debugging + 2.38 u. 150-page inference run in 1h49m).
- **CPU evaluation**: 1m38s offline inside isolated sandbox (0 GPU units).
- **Peak local disk**: **664 MB** before cleaning `tmp/` and `src/.venv`.
