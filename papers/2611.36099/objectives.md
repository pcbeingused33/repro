# Reproduction Objectives — LingBot-Map 2.0 (arXiv:2611.36099)

- **Paper**: *Reconsolidatable Streaming 3D Reconstruction* (arXiv:2611.36099, 2026-11-21, Robbyant Team)
- **Repository**: `Robbyant/lingbot-map-v2` (with official benchmark `benchmark/{prepare,run,evaluate}.py`)
- **Published checkpoint**: `robbyant/lingbot-map-v2-base-streaming` (*Geometric Streaming Base Model*, causal mode `Ours (Online)` without GCR; GCR / `Reconsolidation` weights are not published in this repo).
- **Hardware**: Requires CUDA GPU with `bfloat16` support and PyTorch `>= 2.8` (Colab L4, 24 GB VRAM; measure VRAM before the full run).

## Numerical Claims Fixed Before Execution

### O1 — Long-Trajectory Estimation on VBR (`Ours (Online)`, Table S1, p. 27 & Table 2, p. 11)
- **Public dataset**: `Junyi42/vbr_processed` (Hugging Face, no registration), using the official pipeline `benchmark/{prepare,run,evaluate}.py` (`configs/vbr.yaml`, `512×288`, `Uniform320`, `input_scope: full_stream`, Sim(3)-aligned ATE).
- **Selected sequences** (the two most compact VBR sequences on HF, `~11.5 GiB` each):
  - **`Colosseo-0`** (`8,815` frames, `1.45 km`): published ATE = **`10.90 m`** (vs. LingBot-Map V1 `19.32 m`, HorizonStream `40.98 m`, ABot-Recon `47.99 m`).
  - **`Diag-0`** (`10,021` frames, `1.02 km`): published ATE = **`11.62 m`** (vs. LingBot-Map V1 `22.54 m`, HorizonStream `25.41 m`, ABot-Recon `28.02 m`).
- **Tolerance**: `±15%` in ATE per sequence (allowing minor differences from FlashInfer/CUDA/PyTorch version or aligned preprocessing in `Junyi42/vbr_processed`), preserving the gain over LingBot-Map V1 (`19.32 m` / `22.54 m`).

### O2 — Official Pipeline Integrity and Additional Metrics (`AUC@5`, `AUC@30`, `RPE`)
- **Claim**: The official pipeline `prepare.py -> run.py -> evaluate.py` completes both sequences with zero non-finite (`NaN`/`Inf`) predictions, writes SHA256-verified receipts (`COMPLETE.json`, `scores/<scene>.json`), and reports `AUC@5` / `AUC@30` consistent with the Table 2 range (global VBR `Ours (Online)`: `AUC@5 = 14.74`, `AUC@30 = 63.57`).

## Out of Scope
- `Ours (Reconsolidation)` / GCR mode (not included in the public checkpoint `lingbot-map-v2-base-streaming`).
- The remaining 5 VBR sequences (`~80 GiB` additional), KITTI, Oxford Spires, CroCoDL, Princeton365, and EuRoC dense.

## Execution status / deviations (added post-execution, 2026-12-14)
- Executed on Colab NVIDIA L4 (24 GB VRAM) using pinned commit `6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf`, `torch 2.14.1+cu130`, and `flashinfer-python 0.7.7`.
- `Colosseo-0` ATE (`8.33 m` vs. `10.90 m`, `−23.6%`) fell outside the pre-registered `±15%` tolerance (lower error than published); `Diag-0` ATE (`10.66 m` vs. `11.62 m`, `−8.2%`) fell within `±15%`.
- `Micro AUC@5` / `AUC@30` are evaluated over 2 scenes vs. Table 2's 7-scene global aggregate (`≈`).
