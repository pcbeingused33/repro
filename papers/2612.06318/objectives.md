# Reproduction Objectives — LiteCa (`arXiv:2612.06318`)

- **Paper**: *LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration* — Mian-Heng Shan et al. (NYCU, `arXiv:2612.06318`, 2026)
- **Official repository**: `https://github.com/samynhn/LiteCa` @ `1dc8211c685fe6e179313e502573eb12b397dfa5`
- **Public ungated models (Hugging Face)**:
  - `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (video, `480×832`, `81` frames — Table 2, p. 7)
  - `Qwen/Qwen-Image-2512` (image, `1024×1024` — Table 1, p. 7, if VRAM/time permits after O1)
- **Pre-registration date**: 2026-12-17 (committed and pushed before executing any repository code)
- **Planned environment**: Google Colab **NVIDIA A100 (`40 GB` VRAM)**, installing `pip install -e '.[diffusers,presets]'` and running the unmodified official `liteca` API (`apply_patch`, `LiteCaConfig`, `load_model_config`). Note: absolute latencies in the paper were measured on `NVIDIA Blackwell Pro 6000` (Appendix A, p. 20); on A100 we verify exact persistent cache memory (`GiB` and `%` reduction), relative speedup (`> 2.3×`), and visual retention metrics (`PSNR`, `SSIM`, `LPIPS`) against full-step inference under paired prompt seeds.

## Explicit Exclusions
- `FLUX.1-dev` (gated checkpoint on Hugging Face without token on disposable VM).
- Full `HunyuanVideo` and `MiniMax-H3` sweeps (944 / 128 full videos exceed the 80-unit Colab cap).
- On `Wan2.1-T2V-1.3B`, evaluating all `944` VBench prompts takes `~34 h` for full-step alone on a single GPU; to stay within the `≤ 80`-unit cap we fix a deterministic subset of `20` VBench prompts (`base_seed + i`) for visual retention (scored as `≈` when compared against the `944`-prompt mean), while persistent cache memory (`GiB`) and reduction factor are deterministic architectural quantities independent of prompt count (`✔`).

## Objectives and Tolerances

### O1 (Primary) — Cache Memory, Speedup, and Visual Retention on `Wan2.1-T2V-1.3B` (Table 2, p. 7)
Run `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (`480×832`, `81` frames, `FE=8, N=5, O=1`, formal repo precision) comparing `Full-step`, `LiteCa-TS (rank 1)` (`forecast="taylor", gate_rank=1, correction="ttc"`), and `LiteCa-Hi (rank 0)` (`forecast="hermite", gate_rank=0, correction="ttc"`) on `20` fixed VBench prompts with paired seeds:
- **Persistent feature-cache memory (deterministic)**:
  - `LiteCa-TS (rank 1)`: published **`1.500 GiB`** (`95.56%` reduction vs `33.742 GiB`). Tolerance: **`±0.15 GiB`**.
  - `LiteCa-Hi (rank 0)`: published **`0.750 GiB`** (`97.78%` reduction vs `33.742 GiB`). Tolerance: **`±0.10 GiB`**.
- **Relative speedup over `Full-step` on the same GPU (A100)**:
  - `LiteCa-TS (rank 1)`: published **`3.07×`**. Tolerance: **`±0.50×`** (and strictly `> 2.3×`).
  - `LiteCa-Hi (rank 0)`: published **`3.09×`**. Tolerance: **`±0.50×`** (and strictly `> 2.3×`).
- **Visual retention vs `Full-step` (`20`-prompt VBench subset; Table 2 reference over `944` prompts)**:
  - `LiteCa-TS (rank 1)`: published `PSNR = 21.99 dB`, `SSIM = 0.8121`, `LPIPS = 0.1319` (tol. `±2.0 dB / ±0.05 / ±0.04`).
  - `LiteCa-Hi (rank 0)`: published `PSNR = 23.81 dB`, `SSIM = 0.8437`, `LPIPS = 0.1076` (tol. `±2.0 dB / ±0.05 / ±0.04`), plus `LiteCa-Hi > LiteCa-TS` on `PSNR`/`SSIM`.

### O2 (Secondary) — `Qwen-Image-2512` on `DrawBench` (`1024×1024`, Table 1, p. 7)
If A100 runtime and VRAM permit (with `--cpu-offload` if >40 GB), evaluate `Qwen/Qwen-Image-2512` (`FE=5, N=6, O=2`, first `50` prompts of `sayakpaul/drawbench` or all `200` if total runtime `< 2.5 h`) comparing `Full-step`, `LiteCa-TS (rank 2)` (`Cache 0.422 GiB`, `3.14×`, `PSNR 18.19`, `SSIM 0.694`, `LPIPS 0.282`), and `LiteCa-Hi (rank 1)` (`Cache 0.281 GiB`, `3.19×`, `PSNR 20.02`, `SSIM 0.753`, `LPIPS 0.249`).
