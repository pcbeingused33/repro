# WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales (arXiv 2612.15097)

Repo: `Tencent/WeMM-Embedding@000e56b4c4e534277acb84ea09aa691db6e85ff8` · Date: 2026-12-14 · Result: **R3 partial (LongEmbed 6/6 only)** *(O1 MMEB-v3 Text 53-task main claim was only partially executed at 31/53; O2 LongEmbed 6/6 matched within −0.02 pp)*

## What the Paper Claims
*WeMM-Embedding-Omni* (WeChat Vision / Tencent) introduces a family of omnimodal embedding models (0.9B–35B-A3B) built on Qwen3.5 backbones with native text, image, video, and audio (Whisper + Q-Former) encoding and long-context support. For the public `tencent/WeMM-Embedding-Omni-0.9B` checkpoint (Table 3, p. 9; §4.1, p. 8), the paper claims:
- **45.6** `NDCG@5` across all 53 **MMEB-v3 Text** tasks (Table 3, p. 9).
- **60.8** `NDCG@5` on all 6 **LongEmbed** long-context retrieval tasks (single-vector baseline, §4.1 p. 8).
- **49.9** mean across 11 **MMEB-v3 Audio** tasks (Table 3, p. 9; no per-task audio breakdown in the paper).

## What We Ran
- **Hardware & environment**: NVIDIA L4 (24 GB VRAM, native `bfloat16`), Python 3.13, `torch 2.14.1+cu130`, `transformers==5.11.0`, `datasets==4.7.0`, `flash-linear-attention==0.6.1`, `attn_implementation="sdpa"`.
- **Pinned official data**: `VLM2Vec/MMEB-V3@4a5560b2b64384204b6fea8a82ea986eba51f5aa` (`text_tasks.tar.part-000` 1.30 GiB + 4 lightweight audio archives 1.44 GiB).
- **Official evaluation pipeline (unmodified upstream code)**: `mmeb_v3_eval/eval.py` with `--pooling last --normalize true --model_backbone wemm_omni --max_len 262144` (internally capped at `131072` in `eval.py:535` for `wemm_omni`), loading weights from a concrete `snapshot_download(..., local_dir=...)` directory to bypass the `transformers==5.11.0` symlink bug.
- **Completed stages**:
  - **O2 (`LongEmbed` 6/6 complete)**: `2wikimqa`, `narrativeqa` (10,449 queries × 355 book-length documents up to 131K tokens, 1h28m03s on L4 with `fla`), `needle`, `passkey`, `qmsum`, `summ_screen_fd`.
  - **O1 (`MMEB-v3 Text`, 31/53 tasks completed within 1×L4 budget)**: `LongEmbed` (6/6), `InfoSearch` (6/6), `MultiConIR` (5/5), `NanoBEIR` (13/13), and `BRIGHT/pony` (1/12). The remaining 22 tasks (11 `BRIGHT` tasks with ~188k documents each, 8 `R2MED`, 3 `FollowIR`) exceeded a single-L4 budget (upstream uses multi-node/multi-GPU evaluation via `scripts/run_multinode.sh`).
  - **O3a (`Audio`, 4/4 lightweight tasks)**: `SpeechCommands` (1,000 queries), `NSynth` (1,000), `CREMA-D` (7,442), and `ESC-50` (2,000) — 27m37s total on L4 (`logs/audio_4tasks.json`).
  - **O3b (post-hoc MRL truncation)**: not executed because our wrapper's summary step raised `KeyError: 'ndcg@5'` (the JSON key emitted by `eval.py` is `ndcg_linear@5`) right before invoking `stage_mrl`.

## Results
Global verdict is **R3 partial (LongEmbed 6/6 only)** (corrected from plain R3): the main 53-task claim **O1** (`45.6` `NDCG@5`) was not verified in full (`31/53` tasks completed, marked **—**), while the published 6-task long-context benchmark **O2 (`LongEmbed` 6/6)** reproduced **60.78** vs. **60.8** (`Δ = −0.02 pp`, within `±0.5`, **✔**). **O3a** (4 audio tasks) has no per-task published target (marked **—** under Additional checks), and **O3b** (MRL) was not executed (**—**).

| Claim | Published | Obtained | Verdict |
|---|---|---|---|
| **O1** `MMEB-v3 Text` (53/53 tasks, Table 3 p. 9, tol `±0.5`) | **45.6** `NDCG@5` (53 tasks) | Partial **31/53** = `60.50` (`InfoSearch` 6/6: `67.56`, `MultiConIR` 5/5: `62.96`, `LongEmbed` 6/6: `60.78`, `NanoBEIR` 13/13: `60.23`, `BRIGHT/pony` 1/12: `7.60`) | — |
| **O2** `LongEmbed` (6/6 tasks, single-vector, §4.1 p. 8, tol `±0.5`) | **60.8** `NDCG@5` | **60.78** `NDCG@5` (`Δ = −0.02 pp`) | ✔ |
| — `LongEmbed/2wikimqa` | — | `94.66` (`Hit@1 91.00`) | — |
| — `LongEmbed/narrativeqa` | — | `56.21` (`Hit@1 46.27`, 10,449 queries × 355 docs) | — |
| — `LongEmbed/needle` | — | `26.96` (`Hit@1 10.50`) | — |
| — `LongEmbed/passkey` | — | `38.21` (`Hit@1 12.75`) | — |
| — `LongEmbed/qmsum` | — | `52.13` (`Hit@1 39.16`) | — |
| — `LongEmbed/summ_screen_fd` | — | `96.48` (`Hit@1 93.45`) | — |
| **O3b** Matryoshka truncation (`d=1024→512→256`) | `≥ 95%` / `≥ 90%` retention | Not executed (wrapper summary key bug before `stage_mrl`) | — |

### Additional Checks (no per-task published number in paper)
| Check | Reference | Obtained | Verdict |
|---|---|---|---|
| **O3a** Native audio branch (4/11 lightweight tasks) | Paper reports 11-task mean `49.9` only | 4/4 completed (`exit 0`): `SpeechCommands` `90.00`, `ESC-50` `82.95`, `NSynth` `70.70`, `CREMA-D` `39.77` (`Hit@1`, mean `70.86`) | — |

## Differences Between Paper and Code
1. **`transformers==5.11.0` symlink loading bug**: Passing the Hugging Face repo ID directly to `eval.py` causes `mmeb_v3_eval/src/model/wemm_omni.py` to download via HF's symlinked `blobs/` cache, triggering `FileNotFoundError: .../blobs/embedding_output.py` inside `transformers.dynamic_module_utils.get_relative_imports`. Downloading weights with `snapshot_download(..., local_dir=...)` resolves this.
2. **Undocumented `flash-linear-attention` dependency in `requirements-omni.txt`**: `requirements-omni.txt` omits `flash-linear-attention`. Without `fla`, `Qwen3.5-0.8B` falls back to pure-PyTorch `torch_chunk_gated_delta_rule`, which is ~3.5× slower and OOMs a 24 GB L4 GPU (`21.79 / 22.03 GiB`) on `LongEmbed/narrativeqa` (131K tokens). Installing `flash-linear-attention==0.6.1` (pure Triton wheel) enables `fla.ops.gated_delta_rule.chunk_gated_delta_rule`, eliminates the OOM, and accelerates inference 3.5×.

## Required Fixes
Zero modifications to upstream repository files (`git diff` empty). Environment workarounds in our orchestration script (`scripts/run_wemm_colab.py`): `snapshot_download(..., local_dir=...)`, installing `flash-linear-attention==0.6.1`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Limitations
- On a single L4 GPU, the 12 `BRIGHT` tasks contain ~188k candidate documents each (~2.2M documents total); we completed `BRIGHT/pony` (`7.60` `NDCG@5`) alongside all 30 tasks in `LongEmbed`, `InfoSearch`, `MultiConIR`, and `NanoBEIR`. The remaining 11 `BRIGHT`, 8 `R2MED`, and 3 `FollowIR` tasks were not evaluated, so the 53-task `Text` aggregate (`45.6`) was not verified.
- Post-hoc MRL truncation (O3b) did not run due to a `KeyError: 'ndcg@5'` in our wrapper (`eval.py` writes `ndcg_linear@5`).

## Cost
- **Hardware**: NVIDIA L4 24 GB GPU (Google Colab; 2.11 GB VRAM in short probe; fits under 22 GB at 131K tokens with `fla`).
- **Compute**: **14.74 Colab compute units** total across initial diagnostic run without `fla` (3.74 u.), cancelled BRIGHT/aops attempt (0.80 u.), SSH drop at 49 min (2.23 u.), and final detached `nohup` run (7.51 u. + 0.46 u. session billing delta).
- **Wall-clock time**: ~2h53m final run (28m `LongEmbed` fast-5 + 35m 25 compact text tasks + 1h28m `narrativeqa`) + 28m audio run.
- **Peak local disk**: **31 MB** (datasets and weights lived on ephemeral Colab VM disk).
- **Authors notified**: [Tencent/WeMM-Embedding#22](https://github.com/Tencent/WeMM-Embedding/issues/22) (verified `OPEN`, 2026-12-14).


## Author Response (2026-12-15)
In [Tencent/WeMM-Embedding#22](https://github.com/Tencent/WeMM-Embedding/issues/22), author `@JUNJIE99` cross-checked our partial MMEB-v3 logs against their official per-task leaderboard submission ([TIGER-Lab/MMEB-Leaderboard#211](https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/discussions/211)):
- Across the exact same **31 MMEB-v3 text tasks**, the authors' official mean nDCG@5 is **`60.45`** vs. our **`60.50`** (mean absolute difference of **`0.18` points** across tasks).
- All **4 audio tasks** we evaluated matched within **`0.10` points** in `Hit@1`.
- The authors noted that `NarrativeQA` long inputs pressure 24 GB L4 memory and thanked us for documenting the `flash-linear-attention` dependency and local checkpoint workaround.
