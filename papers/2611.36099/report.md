# LingBot-Map 2.0: Reconsolidatable Streaming 3D Reconstruction (arXiv 2611.36099)

Repo: `Robbyant/lingbot-map-v2@6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf` (public checkpoint `robbyant/lingbot-map-v2-base-streaming`, SHA256 `9dcd47971f8915e731f19ff50cc42bbdbca97ffd50e3fa138d1e98f707732aeb`) · Date: 2026-12-14 · Result: **R2** (corrected on 2026-12-27; first published as R3) *(on `Diag-0` ATE within `±15%`; `Colosseo-0` ATE `−23.6%` is outside `±15%` even though lower than published, and `Micro AUC` compares 2 scenes vs. Table 2's 7-scene global)*

## What the Paper Claims
*LingBot-Map 2.0* (Robbyant Team) introduces a causal geometric streaming base model (`GCRStream`, DINOv3-ViT-L/16 backbone + FlashInfer FA2 paged attention + FP32 Camera4 head) paired with optional Global Context Reconsolidation (GCR). The publicly released checkpoint (`robbyant/lingbot-map-v2-base-streaming`) is the pure causal **`Ours (Online)`** model (without GCR). In Table S1 (p. 27) and Table 2 (p. 11) on the **VBR** long-trajectory benchmark (`512×288`, `Uniform320`, `input_scope: full_stream`, persistent memory `prefix8 + ceil(N/320)`, Sim(3) alignment), the paper claims for `Ours (Online)`:
- **`Colosseo-0`** (`8,815` frames, `1.45 km`): ATE = **`10.90 m`** (vs. LingBot-Map V1 `19.32 m`, HorizonStream `40.98 m`, ABot-Recon `47.99 m`).
- **`Diag-0`** (`10,021` frames, `1.02 km`): ATE = **`11.62 m`** (vs. LingBot-Map V1 `22.54 m`, HorizonStream `25.41 m`, ABot-Recon `28.02 m`).
- **Global VBR (7 scenes, Table 2)**: `Micro AUC@5 = 14.74`, `Micro AUC@30 = 63.57`.

## What We Ran
- **Hardware & stack**: NVIDIA L4 (24 GB VRAM, Google Colab), Python 3.13.18, `torch 2.14.1+cu130`, `flashinfer-python 0.7.7`, `numpy 2.4.6`, `scipy 1.16.3`, `torch.backends.cuda.matmul.allow_tf32 = False`, `_compile: true` (`reduce-overhead`), `_depth: false` (official pose-only setting documented in `configs/methods/lingbot_map2.yaml`).
- **Public data**: `Junyi42/vbr_processed` on Hugging Face (`colosseo_train0.tar.gz` 12.09 GB and `diag_train0.tar.gz` 12.02 GB, 18,836 aligned RGB frames + TUM GT).
- **Unmodified official benchmark pipeline**:
  1. `prepare.py --config vbr.yaml --check-only` (`data ready, 2/7 scenes, 18836 raw frames`)
  2. `prepare.py --config vbr.yaml` (frozen SHA256 plan)
  3. `run.py --config vbr.yaml` (`colosseo_train0` 1,444 s, `diag_train0` 1,594 s; 3,111 s total including FlashInfer JIT compilation)
  4. `evaluate.py --config vbr.yaml --plot-trajectory` → `logs/lingbot_summary.json`.

## Results
**Correction (2026-12-27):** the verdict changes from R3 to R2. The authors explained that the paper's `Ours (Online)` row comes from a different checkpoint, trained jointly and run in causal mode, and from `Uniform480` (see Author Response). So the published `11.62 m` and our `10.66 m` were not measured under the same conditions, and the match does not confirm the published number. Our run does agree with the figures the authors gave for the public checkpoint (`8.38 m` and `10.98 m`).

The first version based R3 on **O1b (`Diag-0` ATE = `10.66 m` vs. `11.62 m`, `−8.2%`, within `±15%`)**; **O1a (`Colosseo-0` ATE = `8.33 m` vs. `10.90 m`, `−23.6%`)** falls outside the pre-registered `±15%` tolerance even though the error is lower than published (marked `≈`), and **O2b (`Micro AUC@5 / AUC@30`)** compares 2 scenes against Table 2's 7-scene global aggregate (marked `≈`).

| Claim | Published (`Ours (Online)`) | Obtained (`lingbot-map-v2-base-streaming`) | Verdict |
|---|---|---|---|
| **O1a** VBR `Colosseo-0` ATE (`8,815` frames, `1.45 km`, Table S1, tol `±15%`) | `10.90 m` (V1: `19.32 m`) | **`8.33 m`** (`−2.57 m`, `−23.6%`: outside `±15%` tolerance even though lower than published) | ≈ |
| **O1b** VBR `Diag-0` ATE (`10,021` frames, `1.02 km`, Table S1, tol `±15%`) | `11.62 m` (V1: `22.54 m`) | **`10.66 m`** (`−0.96 m`, `−8.2%`, within `±15%`) | ✔ |
| **O2a** Official pipeline integrity (`prepare → run → evaluate`) | Zero `NaN`/`Inf`, SHA256 receipts | `18,836 / 18,836` valid frames (`0` dropped), `COMPLETE.json` + SHA256 hashes verified | ✔ |
| **O2b** `Micro AUC@5` / `AUC@30` (2 scenes vs. Table 2 7-scene global) | `14.74` / `63.57` (7 scenes) | **`14.51`** / **`62.38`** (`Colosseo-0`: `14.90` / `74.04`; `Diag-0`: `14.21` / `53.36`; 2-scene subset) | ≈ |
| — Additional `RPE_trans` / `RPE_rot` | — | `Colosseo-0`: `0.411 m` / `0.685°` · `Diag-0`: `0.674 m` / `5.583°` | — |

## Differences Between Paper and Code
1. **Stale note in `benchmark/README.md` (line 10)**: Still states the causal checkpoint is "pending release", even though `robbyant/lingbot-map-v2-base-streaming` is published and executable.
2. **`SHA256SUMS` required alongside checkpoint**: `run.py` checks `SHA256SUMS` next to `model.safetensors` and `config.json`; downloading only weights + config via `hf_hub_download` triggers `FileNotFoundError`.
3. **Released checkpoint ATE lower than Table S1**: The public checkpoint (`9dcd4797...`) gives `8.33 m` (`−23.6%`) and `10.66 m` (`−8.2%`) vs. `10.90 m` and `11.62 m` in Table S1. Possible cause (not verified): updated released base checkpoint weights or CUDA/FlashInfer stack differences (`torch 2.14.1+cu130`, `flashinfer 0.7.7`).
4. **GCR (`Ours (Reconsolidation)`) weights unreleased**: Only the pure causal `Ours (Online)` model is publicly available.

## Required Fixes
Zero edits to upstream source (`git diff` empty). Our Colab script (`scripts/run_lingbot_colab.py`) downloads `SHA256SUMS` alongside `model.safetensors` and `config.json`, and symlinks extracted `Junyi42/vbr_processed` folders into the `vbr_aligned/{scene}_processed_aligned/rgb` + `processed_gt/{scene}_gt.txt` layout documented in `benchmark/README.md`.

## Limitations
- Evaluated 2 of the 7 VBR sequences (`Colosseo-0` and `Diag-0`, 24.1 GB compressed, 18,836 frames); the remaining 5 sequences (~88 GB), other datasets, and dense reconstruction (`_depth: true`) were out of scope.
- `Ours (Reconsolidation)` / GCR cannot be evaluated because its checkpoint is not publicly released.

## Cost
- **Hardware**: NVIDIA L4 24 GB (Google Colab; FlashInfer FA2 paged attention + `torch.compile`).
- **Compute**: **3.12 Colab compute units** total (0.29 u. initial run stopped by missing `SHA256SUMS` + 2.83 u. full 1h10m benchmark run).
- **Wall-clock time**: 1h10m (48s setup + 3m 24 GB dataset download/extract + 2m `prepare.py` + 51m51s `run.py` on 18,836 frames + 2m `evaluate.py`).
- **Peak local disk**: **165 MB** (24 GB VBR data and 4.6 GB checkpoint stayed on ephemeral Colab disk).
- **Authors notified**: [Robbyant/lingbot-map-v2#11](https://github.com/Robbyant/lingbot-map-v2/issues/11) (verified `OPEN`, 2026-12-14).


## Author Response (2026-12-15)
In [Robbyant/lingbot-map-v2#11](https://github.com/Robbyant/lingbot-map-v2/issues/11), author `@sqc-cyh` clarified why `Colosseo-0` (`8.33 m`) differed from Table 2 (`10.90 m`):
- The released public checkpoint was trained exclusively in causal mode (whereas Table 2's **Ours (Online)** ran the jointly trained checkpoint in causal mode), and the public benchmark defaults to `Uniform320` (whereas Table 2 used `Uniform480`).
- Under the public checkpoint + `Uniform320`, the authors report **`8.38 m` ATE on `Colosseo-0`** (our run: `8.33 m`, `−0.6%`) and **`10.98 m` ATE on `Diag-0`** (our run: `10.66 m`, `−2.9%`).
- Upstream updated `benchmark/README.md` and merged commit [`bd3b8428`](https://github.com/Robbyant/lingbot-map-v2/commit/bd3b8428c30590c42fb88a210a6ad4eb7d7f31c4) fixing the loader so it verifies `model.safetensors` with `config.json` alone without requiring `SHA256SUMS`.
