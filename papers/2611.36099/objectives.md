# Reproduction Objectives — LingBot-Map 2.0 (arXiv:2611.36099)

- **Paper**: *Reconsolidatable Streaming 3D Reconstruction* (arXiv:2611.36099, 2026-11-21, Robbyant Team)
- **Repository**: `Robbyant/lingbot-map-v2@6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf` (official benchmark `benchmark/{prepare,run,evaluate}.py`)
- **Published checkpoint**: `robbyant/lingbot-map-v2-base-streaming` (*Geometric Streaming Base Model*, pure causal `Ours (Online)` without GCR; GCR / `Reconsolidation` weights are not released in this repo).
- **Hardware**: Native BF16 CUDA GPU + PyTorch `>= 2.8` + `flashinfer-python` (NVIDIA L4 24 GB on Google Colab).

## Quantitative Claims Fixed Before Execution

### O1 — Long-Trajectory Pose Estimation on VBR (`Ours (Online)`, Table S1, p. 27 & Table 2, p. 11)
- **Public dataset**: `Junyi42/vbr_processed` (Hugging Face, ungated), using the official `benchmark/{prepare,run,evaluate}.py` pipeline (`vbr_trajectory`, `512×288`, `input_scope: full_stream`, Sim(3)-aligned ATE).
- **Selected sequences** (two most compact VBR sequences on HF, ~12 GB compressed each):
  - **`Colosseo-0`** (`8,815` frames, `1.45 km`): published ATE = **`10.90 m`** (vs. LingBot-Map V1 `19.32 m`, HorizonStream `40.98 m`, ABot-Recon `47.99 m`).
  - **`Diag-0`** (`10,021` frames, `1.02 km`): published ATE = **`11.62 m`** (vs. LingBot-Map V1 `22.54 m`, HorizonStream `25.41 m`, ABot-Recon `28.02 m`).
- **Tolerance**: `±15%` per-sequence ATE (allowing for FlashInfer/CUDA/PyTorch stack differences), while clearly preserving the large gain over LingBot-Map V1 (`19.32 m` / `22.54 m`).

### O2 — Official Pipeline Integrity & Additional Metrics (`AUC@5`, `AUC@30`, `RPE`)
- **Claim**: Official `prepare.py -> run.py -> evaluate.py` completes both sequences with zero non-finite (`NaN`/`Inf`) predictions, writes SHA256-verified completion receipts (`COMPLETE.json`, `scores/<scene>.json`), and yields `AUC@5` / `AUC@30` consistent with Table 2 (`Ours (Online)` global VBR: `AUC@5 = 14.74`, `AUC@30 = 63.57`).

## Out of Scope
- `Ours (Reconsolidation)` / GCR mode (not included in the released causal checkpoint).
- Remaining 5 VBR sequences (~88 GB additional), KITTI, Oxford Spires, CroCoDL, Princeton365, and EuRoC dense reconstruction.
