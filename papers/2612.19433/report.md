# Empirical Reproduction Report — `2612.19433` (OpenOCRv2)

- **Paper**: *OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems* (Xingsong Ye, Yongkun Du, Yuchen Su, Yanglin Huang, Zhixian Li, Cong Xu, Leyu Zhou, Conghan Yue, Zuxuan Wu, Yu-Gang Jiang, Zhineng Chen — Fudan University, [arXiv:2612.19433](https://arxiv.org/abs/2612.19433))
- **Upstream repository & models**: [YesianRohn/OpenOCRv2@5cc8be2](https://github.com/YesianRohn/OpenOCRv2/tree/5cc8be29cb89cf25d99272f8b5d50d8c647ab041) · Hugging Face weights [Yesianrohn/OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2) · Official evaluator [Yesianrohn/OpenOCRv2-Eval](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval) (all unmodified)
- **Pre-registered objectives**: [objectives.md](objectives.md)
- **Verdict**: **R3** *(CC-OCR 4,250/4,250 AR & CTC, ICDAR Series Hmean and NSES 2,893/2,893, and Table 2 params ✔; ICDAR Hmean needs the word adapter the authors posted in [OpenOCRv2#3](https://github.com/YesianRohn/OpenOCRv2/issues/3))*
- **Compute**: Local NVIDIA GeForce RTX 5060 Ti 8 GB (`0` Colab units; offline GPU evaluation across `14,286` inferences)
- **Authors notified**: [YesianRohn/OpenOCRv2#3](https://github.com/YesianRohn/OpenOCRv2/issues/3)

## Results

**Update (2026-12-30):** the authors posted the adapter they used for Tables 5 and 6 (oriented `region["quad"]`, lines split at whitespace on `ICDAR 2013`, `ICDAR 2015` and `HierText`). We ran ICDAR Series again with it, on all `2,893` images and with the same evaluator ([scripts/run_icdar_words.py](scripts/run_icdar_words.py)):

| Dataset | `AR` Hmean (measured / paper) | `CTC` Hmean (measured / paper) |
| --- | :---: | :---: |
| `ICDAR 2013` | `77.82` / `77.88` | `78.12` / `78.10` |
| `ICDAR 2015` | `61.14` / `61.08` | `60.77` / `60.88` |
| `SROIE` | `79.15` / `79.19` | `76.99` / `77.02` |
| `HierText` | `44.71` / `44.72` | `44.46` / `44.45` |
| `MapText` | `17.52` / `17.49` | `17.10` / `17.10` |
| **5-dataset mean** | **`56.07` / `56.07`** ✔ | **`55.49` / `55.51`** ✔ |

`NSES` is unchanged (`93.22` / `92.86`). Both means are inside the `±1.5 pp` fixed before the first run, so every metric we set out to check now passes and the verdict moves from R3 partial to R3. The adapter is in the issue, not in the released package: the raw output of `det.ocr()` still scores `39.63` / `38.77`. The visual-gap splitter we asked for below was the wrong explanation; the authors used it only in Appendix F. Logs: [logs/scores_icdar_words_ar.json](logs/scores_icdar_words_ar.json), [logs/scores_icdar_words_ctc.json](logs/scores_icdar_words_ctc.json). The rest of this report is kept as it was.

**Correction (2026-12-27):** the two `ICDAR Series Hmean` rows were marked `≈` and are now `✘`. The criterion we fixed before running set `±1.5 pp` and defined no `≈` category; those rows miss it by `16.44 pp` and `16.74 pp`. The explanation below (the authors' archived predictions are word-split, and no word-splitter is released) still stands, but it is an explanation, not a pass. Note also that our word-split diagnostic recovers about `10.7 pp` of the gap and leaves `~5.8 pp` unexplained, and that the latency figures compare different image sets (`5,482` images timed for `CTC`, per `logs/openocrv2_summary.json`). The verdict stays at R3 partial, carried by `CC-OCR`, `NSES` and the parameter counts.

Unmodified `Yesianrohn/OpenOCRv2` (`det.ocr(image, rec)`, FP32, local RTX 5060 Ti, `0` Colab units) scored by the unmodified official `Yesianrohn/OpenOCRv2-Eval` `evaluate.py` reproduces **full `CC-OCR` (`4,250/4,250`, 23 subsets)** within `±0.03 pp` (**`AR`**: `Micro F1 78.09` vs. `78.11`, `NSES 90.96` vs. `90.94`; **`CTC`**: `Micro F1 76.74` vs. `76.75`, `NSES 90.12` vs. `90.09`, ✔), **`ICDAR Series NSES` (`2,893/2,893`)** identically (**`AR 93.22` vs. `93.22`**, **`CTC 92.86` vs. `92.86`**, `Δ = 0.00 pp`, ✔), and all **Table 2 parameter counts** (`Det 9.36M`, `Rec-AR 36.66M`, `Rec-CTC 21.97M`, ✔) with `CTC` `2.45×` faster than `AR`. On `ICDAR Series Hmean`, the two line-level datasets match Table 6 within `0.25 pp` (`SROIE AR 79.06` vs. `79.19`, `MapText AR 17.50` vs. `17.49`), whereas the three word-level datasets (`ICDAR 2013`, `ICDAR 2015`, `HierText`) score lower (`AR 39.63` vs. `56.07`, `CTC 38.77` vs. `55.51`, `≈`) because `det.ocr()` returns line-level 14-vertex polygons while the authors' archived `OpenOCRv2-Eval` Parquet predictions contain word-split 4-vertex boxes from an unreleased post-processor.

### Table 5 & Table 2 Comparison (`O1` and `O2`)

| Objective | Benchmark / Metric | Model | Measured | Paper | Δ | Tol. | Status |
| --- | --- | --- | ---: | ---: | ---: | :---: | :---: |
| **O1** | `CC-OCR` Micro F1 (`4,250/4,250`, 23 subsets) | `OpenOCRv2 AR` | `78.09` | `78.11` | `−0.02 pp` | `±1.5 pp` | ✔ |
| **O1** | `CC-OCR` NSES (`4,244` eligible images) | `OpenOCRv2 AR` | `90.96` | `90.94` | `+0.02 pp` | `±1.5 pp` | ✔ |
| **O1** | `CC-OCR` Micro F1 (`4,250/4,250`, 23 subsets) | `OpenOCRv2 CTC` | `76.74` | `76.75` | `−0.01 pp` | `±1.5 pp` | ✔ |
| **O1** | `CC-OCR` NSES (`4,244` eligible images) | `OpenOCRv2 CTC` | `90.12` | `90.09` | `+0.03 pp` | `±1.5 pp` | ✔ |
| **O1** | `ICDAR Series` NSES (`2,889` eligible / `192,711` targets) | `OpenOCRv2 AR` | `93.22` | `93.22` | `0.00 pp` | `±1.5 pp` | ✔ |
| **O1** | `ICDAR Series` NSES (`2,889` eligible / `192,711` targets) | `OpenOCRv2 CTC` | `92.86` | `92.86` | `0.00 pp` | `±1.5 pp` | ✔ |
| **O1** | `ICDAR Series` Hmean (`2,893/2,893`, raw `det.ocr()`) | `OpenOCRv2 AR` | `39.63` | `56.07` | `−16.44 pp` | `±1.5 pp` |✘ |
| **O1** | `ICDAR Series` Hmean (`2,893/2,893`, raw `det.ocr()`) | `OpenOCRv2 CTC` | `38.77` | `55.51` | `−16.74 pp` | `±1.5 pp` |✘ |
| **O1** | Ordering (`AR > CTC` on `CC-OCR` and `ICDAR Series`) | `AR − CTC` | `+1.35` / `+0.86` | `+1.36` / `+0.56` | — | `AR > CTC` | ✔ |
| **O2** | Table 2 params: `Det` / `Rec-AR` / `Rec-CTC` | released weights | `9.36M` / `36.66M` / `21.97M` | `9.4M` / `36.7M` / `22.0M` | `−0.04M` / `−0.04M` / `−0.03M` | `±0.2M` | ✔ |
| **O2** | Mean GPU latency (`RTX 5060 Ti`, FP32, `7,143` imgs) | `CTC` vs. `AR` | `214.94` vs. `525.85 ms/img` | `256.39` vs. `452.88` (RTX 3090) | `CTC < AR` (`2.45×`) | descriptive | ✔ |

### Per-Dataset Breakdown of `ICDAR Series` (Table 6) & Word-Splitting Diagnostic

| Dataset (granularity) | `AR` raw Hmean | `AR` diag. split | Paper `AR` Hmean | `AR` NSES (meas. / paper) | `CTC` raw Hmean | `CTC` diag. split | Paper `CTC` Hmean | `CTC` NSES (meas. / paper) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `ICDAR 2013` (word) | `43.57` | `72.54` | `77.88` | `96.91` / `96.91` | `43.25` | `72.40` | `78.10` | `96.82` / `96.82` |
| `ICDAR 2015` (word) | `36.79` | `44.77` | `61.08` | `94.58` / `94.58` | `36.21` | `44.39` | `60.88` | `94.31` / `94.29` |
| `SROIE` (line) | `79.06` | `79.06` | `79.19` | `98.99` / `98.99` | `76.88` | `76.88` | `77.02` | `98.80` / `98.81` |
| `HierText` (word) | `21.22` | `37.78` | `44.72` | `94.90` / `94.90` | `20.64` | `37.45` | `44.45` | `94.49` / `94.50` |
| `MapText` (line/phrase) | `17.50` | `17.50` | `17.49` | `54.98` / `54.96` | `16.85` | `16.85` | `17.10` | `54.08` / `54.08` |
| **5-dataset mean** | **`39.63`** | **`50.33`** | **`56.07`** | **`93.22` / `93.22`** | **`38.77`** | **`49.59`** | **`55.51`** | **`92.86` / `92.86`** |

### Root-Cause Isolation for the `ICDAR Series Hmean` Gap
1. **Exact transcription agreement**: Across all five ICDAR datasets, `NSES` matches Table 6 to `0.00–0.02 pp` (`96.91`, `94.58`, `98.99`, `94.90`, `54.98` for `AR`), and both line-level benchmarks (`SROIE` and `MapText`) match Table 6 `Hmean` within `0.01–0.25 pp`. This proves the model weights, preprocessing (`1600×1600` letterbox), and recognition outputs match the authors' runs.
2. **Missing word-splitting post-processor**: Inspecting `data/predictions/core/icdar_series/openocrv2_ctc.parquet` in `Yesianrohn/OpenOCRv2-Eval` confirms that for `icdar2013` (`sample_id=0`), `icdar2015`, and `hiertext`, the archived author predictions consist of word-level 4-vertex boxes (e.g., `['Tiredness', 'kills', 'A', 'short', 'break', ...]`), whereas `det.ocr()` in the public `Yesianrohn/OpenOCRv2` package emits line-level 14-vertex polygons (`['Tiredness', 'kills', 'A short break', ...]`). Neither `YesianRohn/OpenOCRv2` nor `Yesianrohn/OpenOCRv2` ships the visual-gap rectification word-splitting step described in Appendix Section C/D (p. 36).
3. **Diagnostic confirmation**: Applying a naive axis-aligned proportional whitespace split (`scripts/diag_wordsplit.py`) on the three word-level datasets raises `ICDAR Series Hmean` by `+10.70 pp` (`39.63 → 50.33` AR) and `+10.82 pp` (`38.77 → 49.59` CTC) without altering `NSES`. Possible cause (not verified) for the remaining `~5.8 pp` gap vs. Table 5: naive axis-aligned splits lose IoU on rotated/curved text in `ICDAR 2015` and `HierText` compared to rectified visual-gap splitting.

All measured numbers come directly from [logs/openocrv2_summary.json](logs/openocrv2_summary.json), [logs/scores_ctc.json](logs/scores_ctc.json), [logs/scores_ar.json](logs/scores_ar.json), [logs/scores_ctc_wordsplit_diag.json](logs/scores_ctc_wordsplit_diag.json), and [logs/scores_ar_wordsplit_diag.json](logs/scores_ar_wordsplit_diag.json).

## Environment & Reproduction Scripts
- **Hardware**: Local NVIDIA GeForce RTX 5060 Ti (8 GB VRAM), Linux x86_64 (`bin/caja --gpu --hilos 2 --mem 10G`, offline during inference and scoring)
- **Software**: Python `3.11`, `torch==2.15.0+cu132`, `transformers==5.22.2`, `safetensors`, `opencv-python-headless`, `shapely`, `rapidfuzz`, `jieba==0.42.1`, `nltk==3.10.4`
- **Scripts**: [scripts/run_openocrv2_local.py](scripts/run_openocrv2_local.py), [scripts/run_local.sh](scripts/run_local.sh), [scripts/diag_wordsplit.py](scripts/diag_wordsplit.py)
- **Logs**: [logs/openocrv2_summary.json](logs/openocrv2_summary.json), [logs/scores_ctc.json](logs/scores_ctc.json), [logs/scores_ar.json](logs/scores_ar.json), [logs/scores_ctc_wordsplit_diag.json](logs/scores_ctc_wordsplit_diag.json), [logs/scores_ar_wordsplit_diag.json](logs/scores_ar_wordsplit_diag.json)
