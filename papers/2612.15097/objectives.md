# Reproduction Objectives — WeMM-Embedding-Omni (arXiv:2612.15097)

- **Paper**: *WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales* (arXiv:2612.15097v1, 2026-12-09, WeChat Vision / Tencent)
- **Repository**: `Tencent/WeMM-Embedding@000e56b4c4e534277acb84ea09aa691db6e85ff8`
- **Target checkpoint**: `tencent/WeMM-Embedding-Omni-0.9B` (1024-dim, MRL, native audio branch)
- **Hardware / protocol**: `mmeb_v3_eval/eval.py` uses `torch.autocast(..., dtype=torch.bfloat16)` and `--max_len 262144` for `text` (LongEmbed); requires native BF16 CUDA GPU (NVIDIA L4, 24 GB VRAM) and the pinned dataset revision `VLM2Vec/MMEB-V3@4a5560b2b64384204b6fea8a82ea986eba51f5aa`.

## Quantitative Claims Fixed Before Execution

### O1 — Full MMEB-v3 `Text` Category (53/53 tasks, Table 3, p. 9)
- **Claim**: `WeMM-Embedding-Omni-0.9B` achieves **45.6** mean `NDCG@5` across the 53 MMEB-v3 `Text` tasks (`BRIGHT` 12 + `FollowIR` 3 + `InfoSearch` 6 + `LongEmbed` 6 + `MultiConIR` 5 + `NanoBEIR` 13 + `R2MED` 8) using `mmeb_v3_eval/experiments/public/eval/text.yaml`.
- **Tolerance**: `±0.5` points.
- **Execution status**: *Partially executed (`31/53` tasks completed within single-GPU L4 budget: `LongEmbed` 6/6, `InfoSearch` 6/6, `MultiConIR` 5/5, `NanoBEIR` 13/13, `BRIGHT/pony` 1/12; remaining 11 `BRIGHT` + 8 `R2MED` + 3 `FollowIR` deferred due to multi-million-document BRIGHT corpus scale on 1×L4).*

### O2 — Full `LongEmbed` Long-Context Subset (6/6 tasks, single-vector baseline, §4.1, p. 8)
- **Claim**: §4.1 (p. 8) explicitly reports **60.8** `NDCG@5` for `WeMM-Embedding-Omni-0.9B` single-vector retrieval across all 6 `LongEmbed` tasks (`2wikimqa`, `narrativeqa`, `needle`, `passkey`, `qmsum`, `summ_screen_fd`).
- **Tolerance**: `±0.5` points.

### O3 — Omnimodal Audio Branch (Whisper + Q-Former) & Matryoshka Truncation (MRL, Table 2, p. 6)
- **O3a Audio (4/11 lightweight tasks from `audio.yaml`)**: `SpeechCommands`, `NSynth`, `CREMA-D`, and `ESC-50` (`1.44 GiB` total, avoiding `sounddescs-1k.tar` at `90.9 GiB`). Verifies end-to-end native audio inference with `MODEL_BACKBONE=wemm_omni` and strong above-chance `Hit@1` (the paper reports only the 11-task mean `49.9`, with no per-task breakdown).
- **O3b MRL (0 GPU cost on saved O1 embeddings)**: Truncating `d=1024 → 512 → 256` with L2 renormalization should retain `≥ 95%` / `≥ 90%` retrieval quality.
- **Execution status**: *O3a executed completely (4/4 tasks); O3b not executed due to a summary-script key mismatch (`'ndcg@5'` vs `'ndcg_linear@5'`) right before `stage_mrl`.*

## Out of Scope
- Full 190-task MMEB-v3 sweep (`~295 GiB` raw data including video, `sounddescs-1k`, and GUI).
- Larger model scales (`3B`, `5B`, `9B`, `35B-A3B`) and private WeChat benchmarks (Tables 10–11).
