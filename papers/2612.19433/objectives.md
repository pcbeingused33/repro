# Pre-registered objectives — `2612.19433`

- **Paper**: *OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems* (Xingsong Ye, Yongkun Du, Yuchen Su, Yanglin Huang, Zhixian Li, Cong Xu, Leyu Zhou, Conghan Yue, Zuxuan Wu, Yu-Gang Jiang, Zhineng Chen — Fudan University, arXiv:2612.19433)
- **Repository**: `https://github.com/YesianRohn/OpenOCRv2` (commit `5cc8be29cb89cf25d99272f8b5d50d8c647ab041`)
- **Public artifacts**: `Yesianrohn/OpenOCRv2` (`det`, `rec_ar`, `rec_ctc`) and official evaluation suite `Yesianrohn/OpenOCRv2-Eval` (`evaluation/preparation/download.py` + `evaluation/evaluate.py`, with SHA-256 verification)
- **Planned compute**: Local NVIDIA GeForce RTX 5060 Ti (8 GB VRAM, sandboxed inside `bin/caja`, prefetch with `--red` followed by offline `--gpu` execution).

## Objectives

- **O1 (Primary — Full `ICDAR Series` 2,893/2,893 and full `CC-OCR` 4,250/4,250 benchmarks with `OpenOCRv2 AR` and `OpenOCRv2 CTC`, Table 5)**:
  - Restore and SHA-256-verify the full `icdar_series` (`2,893` images, 5 datasets) and `cc_ocr` (`4,250` images, 23 subsets) benchmarks using the official `evaluation/preparation/download.py`.
  - Run the official `det` + `rec_ar` and `det` + `rec_ctc` pipelines (`Yesianrohn/OpenOCRv2`, default `det.ocr(image, rec)` in FP32) on 100% of samples and score with the unmodified official `evaluation/evaluate.py --benchmark icdar_series --benchmark cc_ocr`.
  - Published targets (Table 5):
    - `OpenOCRv2 AR`: `ICDAR Series Hmean = 56.07` (`NSES = 93.22`), `CC-OCR Micro F1 = 78.11` (`NSES = 90.94`).
    - `OpenOCRv2 CTC`: `ICDAR Series Hmean = 55.51` (`NSES = 92.86`), `CC-OCR Micro F1 = 76.75` (`NSES = 90.09`).
  - **Success criterion (`✔`)**: every primary metric (`Hmean`, `Micro F1`) and `NSES` within `±1.5 pp` of Table 5, plus `AR > CTC` on both benchmarks.
- **O2 (Secondary — Table 2 parameter counts and AR vs. CTC latency ordering)**:
  - Verify released parameter counts: `OpenOCRv2-Det ≈ 9.4M`, `Rec-AR ≈ 36.7M`, `Rec-CTC ≈ 22.0M` (`±0.2M`), and record mean RTX 5060 Ti inference latency (`CTC` faster than `AR`, descriptive metric).

## Explicitly excluded
- `OCRBench v2 Subset` (2,000 samples spanning heterogeneous grounding/counting/VQA sub-tasks): we focus on the two full general OCR benchmarks (`7,143` images total) to fit local GPU runtime.
- From-scratch training on 9.4M detection images and 90.6M recognition crops.
- Additional LMDB benchmarks (`TextMuSS-Bench`, `BCTR`, `Union14M`) and re-evaluating the 8 OCR baselines / 7 VLMs.
