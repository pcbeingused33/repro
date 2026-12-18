# What and Where: Side-Decoupled Language-Image Pre-Training — SdLIP (arXiv:2612.02243)

Repo: [hku-sail/SdLIP@33ebe06](https://github.com/hku-sail/SdLIP/tree/33ebe0605c8a33e211d99ed2e41df02aa3fdf524) · Date: 2026-12-18 · Verdict: **R3**

## What the paper claims
*What and Where: Side-Decoupled Language-Image Pre-Training* (Jinghua Hou, Zhe Liu, Yuxiang Lu, Zhenya Yang, Hengshuang Zhao — The University of Hong Kong, `arXiv:2612.02243`) introduces a side-decoupled vision encoder separating coarse context (`composer`) and fine spatial (`patch`) visual tokens. The official repository README publishes the Apache-2.0 checkpoint `almoonysl/SdLIP-256px-Qwen3-2B-SI` (`SdLIP-300M-256px-pretrain` + `Qwen3-2B`) at **`67.4%`** average on `VSI-Bench` (above the general VLM baselines in Table 1, p. 6: `Qwen2.5-VL-7B-Instruct` `32.7%` and `ViLaSR-7B` `45.4%`) and notes `~3 FPS` inference throughput.

## What we ran
- **Hardware**: Google Colab **NVIDIA L4** (`22.03 GB` VRAM, `bfloat16`), disposable VM.
- **Resolved software** (`Python 3.12.3`): `torch==2.9.1+cu128`, `vllm==0.14.0`, `transformers==4.57.3`, `huggingface-hub==0.36.2`, `av==19.1.0`, `pillow==13.0.0`, `sdlip==1.0.0` (built unmodified from upstream source).
- **Upstream code**: unmodified (`git diff` empty).
- **Protocol executed** (`scripts/run_sdlip_colab.py`):
  - Loaded `almoonysl/SdLIP-256px-Qwen3-2B-SI` through the official `deploy/sdlip_vllm` plugin (`dtype="bfloat16"`, `max_model_len=16384`, `limit_mm_per_prompt={"image": 16}`, `enforce_eager=True`, `FLASH_ATTN` backend, `3.79 GiB` model weights).
  - **O2**: unmodified loading check + 5 timed single-image (`256×256`) calls after warmup (`temperature=0.0`).
  - **O1**: full evaluation on `nyu-visionx/VSI-Bench` (`test.jsonl`: **`288/288`** scenes, **`5,130/5,130`** questions, **`0`** missing videos; `16` uniformly sampled frames per video, greedy `temperature=0.0`, MCQ accuracy + official VSI-Bench Mean Relative Accuracy over thresholds `{0.50..0.95}` for numerical questions).

## Results
Global verdict **R3**: the primary claim (**O1**) on the full `VSI-Bench` test set (`5,130/5,130` questions, `288/288` scenes) reproduces the README's `67.4%` within the pre-registered `±3.0 pp` tolerance both under the 10-subtype mean logged in `logs/sdlip_summary.json` (`67.96%`, `Δ = +0.56 pp`, ✔) and under the 8-category macro mean (`66.00%`, `Δ = −1.40 pp`, ✔).

| Claim | Published | Obtained | Δ / Details | Tolerance | Verdict |
| --- | --- | --- | --- | --- | --- |
| **O1a** Full `VSI-Bench` (`5,130/5,130` q., `288/288` scenes, 10 subtypes) | `67.4%` (README) | **`67.96%`** (8-cat. macro: `66.00%`) | `+0.56 pp` (`−1.40 pp` 8-cat.), `0` missing videos, `1,490.8 s` | `±3.0 pp` | **✔** |
| **O1b** Margin over Table 1 general baselines (`Qwen2.5-VL-7B` `32.7%`, `ViLaSR-7B` `45.4%`) | `> 45.4%` | **`67.96%`** (`+35.26 pp` / `+22.56 pp`) | Clear margin preserved | strict | **✔** |
| **O2** Unmodified model load (`SdLIPQwen3ForCausalLM`) & inference speed | Clean load, `~3 FPS` (README, hardware unspecified) | Loaded in `69.5 s` (`3.79 GiB`), smoke `'blue'`, **`16.44 FPS`** (single-image, L4) | Clean load verified; FPS qualitative (different hardware) | qualitative | **≈** |

### Per-category `VSI-Bench` breakdown (`logs/sdlip_summary.json`)
| Category | Score (%) |
| --- | --- |
| `obj_appearance_order` | `78.80` |
| `object_abs_distance` | `50.42` |
| `object_counting` | `67.20` |
| `object_rel_direction_easy` | `80.18` |
| `object_rel_direction_medium` | `79.37` |
| `object_rel_direction_hard` | `67.83` |
| `object_rel_distance` | `64.93` |
| `object_size_estimation` | `74.31` |
| `room_size_estimation` | `71.70` |
| `route_planning` | `44.85` |

*(Averaging the three `object_rel_direction_{easy,medium,hard}` subtypes first into a single `75.79%` direction category yields an 8-category macro mean of `66.00%`, also within `±3.0 pp` of `67.4%`.)*

## Differences between paper and code
None in upstream code (`git diff` empty). Environment deviation from pre-registration: executed on Colab **NVIDIA L4** (`22.03 GB`, `bfloat16`, official `deploy/sdlip_vllm` plugin with `FLASH_ATTN`) instead of Tesla T4 (`float16` without FlashAttention-2), preserving the model's native `bfloat16` precision.

## Required fixes
None (`git diff` empty).

## Limitations
- Multi-GPU pre-training and the 32 additional tasks in Tables 2–5 (`8B` + LIBERO/CALVIN/ADE20K/NYUv2) were excluded per pre-registration.
- The `16.44 FPS` figure measures single-image `256×256` greedy calls on L4 via `vllm==0.14.0` and is not directly comparable to the README's `~3 FPS` figure without hardware/resolution details.

## Cost
- **Wall-clock time**: `69.5 s` model load + `1,490.8 s` (`24 m 51 s`) full `VSI-Bench` evaluation (`~31 min` total VM wall time including package installation and video download/extraction).
- **Compute units**: Colab account balance moved `2,109.72 → 2,106.73` (`2.99` total units across the window while a TPU session ran concurrently; L4 share `~1.0–1.5` units).
- **Peak local disk**: `~2.0 MB` after cleanup of `tmp/`.

## Author notification
- Opened and verified: [hku-sail/SdLIP#3](https://github.com/hku-sail/SdLIP/issues/3) (2026-12-18).
