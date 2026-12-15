# Reproduction Objectives — WeMM-Embedding-Omni (arXiv:2612.15097)

- **Paper**: *WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales* (arXiv:2612.15097v1, 2026-12-09, WeChat Vision / Tencent)
- **Repository**: `Tencent/WeMM-Embedding@000e56b4c4e534277acb84ea09aa691db6e85ff8`
- **Target checkpoint**: `tencent/WeMM-Embedding-Omni-0.9B` (1024-dim, MRL, audio 0.2s / 5 tok/s; and `3B` optional if time/cost budget allows)
- **Hardware / protocol**: `mmeb_v3_eval/eval.py` uses `torch.autocast(..., dtype=torch.bfloat16)` and `--max_len 262144` for `text` (LongEmbed documents); requires a native BF16 GPU (Colab L4, 24 GB VRAM) and official data pinned at `VLM2Vec/MMEB-V3@4a5560b2b64384204b6fea8a82ea986eba51f5aa`.

## Numerical Claims Fixed Before Execution

### O1 — Full MMEB-v3 `Text` Category (53/53 tasks, Table 3, p. 9)
- **Claim**: `WeMM-Embedding-Omni-0.9B` achieves **45.6** mean `NDCG@5` across the 53 MMEB-v3 `Text` tasks (`BRIGHT` 12 + `FollowIR` 3 + `InfoSearch` 6 + `LongEmbed` 6 + `MultiConIR` 5 + `NanoBEIR` 13 + `R2MED` 8), using `mmeb_v3_eval/experiments/public/eval/text.yaml` (`text_tasks.tar.part-000`, `1.30 GiB`).
- **Tolerance**: `±0.5` points (deterministic `bfloat16` inference on the exact revision pinned in `download_data.sh`).

### O2 — `LongEmbed` Subset (6/6 tasks, single-vector baseline, §4.1, p. 8)
- **Claim**: §4.1 (p. 8) explicitly reports **60.8** (`NDCG@5`) for `WeMM-Embedding-Omni-0.9B` in single-vector mode across the 6 `LongEmbed` tasks (`2wikimqa`, `narrativeqa`, `needle`, `passkey`, `qmsum`, `summ_screen_fd`).
- **Tolerance**: `±0.5` points (obtained directly from per-task O1 results at zero extra cost).

### O3 — Omnimodal Audio Check (Whisper + Q-Former Branch) and Matryoshka Truncation (MRL, Table 2, p. 6)
- **Audio (4/11 lightweight tasks from `audio.yaml`)**: `SpeechCommands` (28 MiB), `NSynth` (96 MiB), `CREMA-D` (578 MiB), and `ESC-50` (738 MiB) — total `1.44 GiB` (avoiding `sounddescs-1k.tar` at `90.9 GiB`). Checks that the native audio branch runs end-to-end with `MODEL_BACKBONE=wemm_omni` and produces above-chance `Hit@1` (the PDF has no per-task audio breakdown, only the 11-task mean = `49.9`; if additional lightweight audio tasks complete, all are reported).
- **MRL (0 GPU cost on saved O1 embeddings)**: truncating `0.9B` outputs from `d=1024` to `d=512` and `d=256` with L2 renormalization (Eq. 3, p. 6) should retain `≥ 95%` quality at `d=512` and `≥ 90%` at `d=256`.

## Out of Scope
- Full 190-task MMEB-v3 sweep (`~295 GiB` raw downloads, including `147 GiB` video, `91 GiB` `sounddescs-1k`, and `53 GiB` GUI).
- `5B`, `9B`, and `35B-A3B` variants (the latter requires `≥ 80 GiB` VRAM + `flash-linear-attention` + `causal-conv1d`).
- Internal WeChat benchmarks (Tables 10–11, private data).

## Execution status / deviations (added post-execution, 2026-12-14)
- **O1**: Partially executed (`31/53` tasks completed within 1×L4 budget: `LongEmbed` 6/6, `InfoSearch` 6/6, `MultiConIR` 5/5, `NanoBEIR` 13/13, `BRIGHT/pony` 1/12; remaining 11 `BRIGHT` + 8 `R2MED` + 3 `FollowIR` deferred).
- **O2**: Executed in full (`6/6` tasks: `60.78` vs. `60.8`, `Δ = −0.02 pp`, within `±0.5`).
- **O3a**: Executed `4/4` lightweight audio tasks (no per-task published reference → additional check, `—`).
- **O3b**: Not executed due to a key mismatch (`'ndcg@5'` vs. `'ndcg_linear@5'`) in our summary wrapper before `stage_mrl`.
- **Optional `3B`**: Not executed.
