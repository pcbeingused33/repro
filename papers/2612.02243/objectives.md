# Reproduction Objectives — SdLIP (`arXiv:2612.02243`)

- **Paper**: *What and Where: Side-Decoupled Language-Image Pre-Training* — Jinghua Hou, Zhe Liu, Yuxiang Lu, Zhenya Yang, Hengshuang Zhao (The University of Hong Kong, `arXiv:2612.02243`, Dec 2026)
- **Official repository**: `https://github.com/hku-sail/SdLIP` @ `33ebe0605c8a33e211d99ed2e41df02aa3fdf524`
- **Official public checkpoint (Hugging Face, Apache 2.0)**: `almoonysl/SdLIP-256px-Qwen3-2B-SI` (`almoonysl/SdLIP-300M-256px-pretrain` vision encoder + Qwen3-2B, reported in the official repo README at **`67.4`** on `VSI-Bench` and `3 FPS`)
- **Official public benchmark (Hugging Face)**: `nyu-visionx/VSI-Bench` (`test.jsonl` + `arkitscenes.zip`, `scannet.zip`, `scannetpp.zip`, 8 spatial categories)
- **Pre-registration date**: 2026-12-17 (committed and pushed before executing any repository code)
- **Planned environment**: Google Colab **NVIDIA Tesla T4 (`15 GB` VRAM, FP16 without FlashAttention-2)** running `sdlip` (`pip install -e .`, `use_flash_attn=False`). Any FP16-vs-BF16 precision note on T4 will be explicitly documented.

## Explicit Exclusions
- Multi-GPU training (`torchrun --nproc-per-node=8` on 8M spatial samples) and the full 32-benchmark `8B` suite (LIBERO/CALVIN/ADE20K/NYUv2) on T4.
- If full `VSI-Bench` (`5,130` questions) exceeds single-session T4 runtime, progress is checkpointed continuously and any partial subset is scored as `≈` per protocol.

## Objectives and Tolerances

### O1 (Primary) — `VSI-Bench` with `almoonysl/SdLIP-256px-Qwen3-2B-SI` (Official Repo README, Dec 2, 2026)
Evaluate `almoonysl/SdLIP-256px-Qwen3-2B-SI` on `nyu-visionx/VSI-Bench` (`config="full", split="test"`, deterministic decoding `temperature=0.0`, uniform video frame sampling following standard `VSI-Bench` protocol, official MCQ accuracy + numerical MRA):
- **Overall `VSI-Bench` average (`SdLIP-256px-Qwen3-2B-SI`)**: published in README **`67.4%`**. Tolerance: **`±3.0 pp`** (on full evaluation).
- **Clear margin over published general-VLM baselines in Table 1 (p. 6)**: `Qwen2.5-VL-7B-Instruct` (`32.7%`) and `ViLaSR-7B` (`45.4%`).

### O2 (Secondary) — Clean Model Loading & Decoupled Token Verification (`SdLIPQwen3ForCausalLM`)
- Verify unmodified loading of `almoonysl/SdLIP-256px-Qwen3-2B-SI` (`SdLIPVisionTower` + `almoonysl/SdLIP-300M-256px-pretrain`), checking decoupled composer/patch visual token forward pass and measured inference latency (README reference: `~3 FPS`).


## Execution status / deviations
- **2026-12-18 (Completed — R3)**: Executed on Colab **NVIDIA L4** (`22.03 GB` VRAM, `bfloat16`) using the official `deploy/sdlip_vllm` plugin (`vllm==0.14.0`, `FLASH_ATTN`, `16` uniform frames/video) instead of Tesla T4 (`float16` without FlashAttention-2), preserving native `bfloat16` precision.
- **O1 (`✔`)**: Full `nyu-visionx/VSI-Bench` (`288/288` scenes, `5,130/5,130` questions, `0` missing videos) achieved **`67.96%`** (10-subtype mean; `66.00%` 8-category macro mean), within `±3.0 pp` of the README's `67.4%` (`Δ = +0.56 pp` / `−1.40 pp`), and well above `Qwen2.5-VL-7B-Instruct` (`32.7%`) and `ViLaSR-7B` (`45.4%`).
- **O2 (`≈`)**: Unmodified loading verified (`SdLIPQwen3ForCausalLM`, `69.5 s`, `3.79 GiB`, smoke `'blue'`); single-image throughput measured `16.44 FPS` on L4 (qualitative vs. README `~3 FPS` on unspecified hardware).
