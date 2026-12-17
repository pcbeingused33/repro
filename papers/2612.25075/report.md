# Empirical Reproduction Report — `2612.25075` (Theta)

- **Paper**: *Theta: A Foundation Model of Neural Networks* (Boris Knyazev, Urban Lutz, Damian Falk, David Jin, Aron Asefaw, Léo Meynent, Moritz Grävinghoff, Tobias Ettling, Konstantinos Tzevelekakis, Rico Städeli, Damian Borth — Weight Space Labs, [arXiv:2612.25075](https://arxiv.org/abs/2612.25075))
- **Upstream repository**: [weightspacelabs/theta@b7ca355](https://github.com/weightspacelabs/theta/tree/b7ca355f0549b5ed1c55a348b615a1cdccb5e3f9) (unmodified; `git diff` empty)
- **Pre-registered objectives**: [objectives.md](objectives.md)
- **Verdict**: **R3 partial** *(11/12 Table 4 unseen CIFAR cells + 24/24 `pytest` ✔)*
- **Compute**: Local NVIDIA GeForce RTX 5060 Ti (8 GB VRAM, `5m 20s`, `0` Colab units)
- **Authors notified**: [weightspacelabs/theta#22](https://github.com/weightspacelabs/theta/issues/22)

## Results

Unmodified `weightspacelabs/theta@b7ca355` (`torch==2.15.0+cu132`, local RTX 5060 Ti, `5m 20s`) passes **`24/24` official `pytest` tests** (`7.89 s`, ✔) and reproduces **11 of 12** evaluated Table 4 unseen CIFAR-10/100 reconstruction and 10-step refinement cells within `±3.0 pp` (✔), including an exact match on the matched-original `ViT-S CIFAR-10` checkpoint (`85.12%` orig vs. `85.1%`: `Theta-200M` `39.64% → 59.89%` vs. `39.2% → 60.9%`; `Theta-1B` `64.10% → 74.02%` vs. `64.1% → 74.7%`, `Δ = 0.00 pp` on `enc.`). On the released `eval-zoo-resnet18-cifar10` (`92.38%` orig vs. Table 4 `86.3%`) and `eval-zoo-resnet18-cifar100` (`74.05%` vs. `69.6%`) checkpoints, `Theta-1B +10` on ResNet-18 CIFAR-10 reaches `87.79%` (`+5.09 pp` above Table 4 `82.7%`, `≈`), and `Theta-200M +10` dips `−0.65 pp` vs. `enc.` (`80.46%` vs. `81.11%`). `O3` (`Theta-3B`) and ImageNet rows were not executed (`—`).

### Table 4 — Unseen CIFAR Model Zoos (`O1`, top-1 accuracy %)

| Network (unseen zoo, `model_00`) | Orig. (meas. / paper) | Backbone | Setting | Measured (%) | Paper (%) | Δ (pp) | Tol. | Status |
| --- | :---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `ResNet-18 CIFAR-10` (`epoch_050`) | `92.38` / `86.3` | `Theta-200M` | `enc.` (BN recal) | `81.11` | `79.0` | `+2.11` | `±3.0` | ✔ |
| `ResNet-18 CIFAR-10` (`epoch_050`) | `92.38` / `86.3` | `Theta-200M` | `+10` (BN recal) | `80.46` | `80.6` | `−0.14` | `±3.0` | ✔ |
| `ResNet-18 CIFAR-10` (`epoch_050`) | `92.38` / `86.3` | `Theta-1B` (`bf16`) | `enc.` (BN recal) | `84.21` | `82.0` | `+2.21` | `±3.0` | ✔ |
| `ResNet-18 CIFAR-10` (`epoch_050`) | `92.38` / `86.3` | `Theta-1B` (`bf16`) | `+10` (BN recal) | `87.79` | `82.7` | `+5.09` | `±3.0` | ≈ |
| `ResNet-18 CIFAR-100` (`epoch_060`) | `74.05` / `69.6` | `Theta-200M` | `enc.` (BN recal) | `59.49` | `59.1` | `+0.39` | `±3.0` | ✔ |
| `ResNet-18 CIFAR-100` (`epoch_060`) | `74.05` / `69.6` | `Theta-200M` | `+10` (BN recal) | `61.74` | `63.2` | `−1.46` | `±3.0` | ✔ |
| `ResNet-18 CIFAR-100` (`epoch_060`) | `74.05` / `69.6` | `Theta-1B` (`bf16`) | `enc.` (BN recal) | `59.54` | `58.2` | `+1.34` | `±3.0` | ✔ |
| `ResNet-18 CIFAR-100` (`epoch_060`) | `74.05` / `69.6` | `Theta-1B` (`bf16`) | `+10` (BN recal) | `65.54` | `65.9` | `−0.36` | `±3.0` | ✔ |
| `ViT-S CIFAR-10` (`epoch_100`) | `85.12` / `85.1` | `Theta-200M` | `enc.` | `39.64` | `39.2` | `+0.44` | `±3.0` | ✔ |
| `ViT-S CIFAR-10` (`epoch_100`) | `85.12` / `85.1` | `Theta-200M` | `+10` | `59.89` | `60.9` | `−1.01` | `±3.0` | ✔ |
| `ViT-S CIFAR-10` (`epoch_100`) | `85.12` / `85.1` | `Theta-1B` (`bf16`) | `enc.` | `64.10` | `64.1` | `0.00` | `±3.0` | ✔ |
| `ViT-S CIFAR-10` (`epoch_100`) | `85.12` / `85.1` | `Theta-1B` (`bf16`) | `+10` | `74.02` | `74.7` | `−0.68` | `±3.0` | ✔ |
| **3-network mean (`O1` trend)** | `83.85` / `80.33` | `Theta-200M` | `enc.` → `+10` | `60.08` → `67.36` | `59.10` → `68.23` | `+0.98` / `−0.87` | trend | ≈ |
| **3-network mean (`O1` trend)** | `83.85` / `80.33` | `Theta-1B` (`bf16`) | `enc.` → `+10` | `69.28` → `75.78` | `68.10` → `74.43` | `+1.18` / `+1.35` | trend | ✔ |
| **O2** `pytest -q tests/` | — | — | unit suite | `24 passed, 0 failed` | `0 failed` | `0` | exact | ✔ |
| **O3** `Theta-3B` (optional Colab) | — | `Theta-3B` | `enc.` / `+10` | not run | `83.0/60.3/73.3 → 84.4/65.4/81.8` | — | `±3.0` | — |

All measured figures come directly from [logs/theta_summary.json](logs/theta_summary.json) and [logs/pytest.out](logs/pytest.out).

### Key Empirical Observations
1. **BatchNorm recalibration is essential (Section 6.2 confirmed)**: Without recomputing BatchNorm running statistics on unlabeled CIFAR training batches, decoded ResNet-18 networks collapse to near-chance accuracy (`10.03%` / `10.79%` for `Theta-200M` CIFAR-10; `1.00%` / `1.00%` for CIFAR-100; `10.00%` / `27.27%` for `Theta-1B` CIFAR-10; `1.00%` / `1.00%` for CIFAR-100), exactly as described in Section 6.2. Recomputing BatchNorm stats on 20 unlabeled batches (5,120 images) restores them to `59.49%–87.79%`.
2. **Original checkpoint accuracy mismatch on the released ResNet-18 zoos**: Every final checkpoint in `weightspacelabs/eval-zoo-resnet18-cifar10` (`91.82%–92.37%`; `model_00` = `92.38%` under `recipe.json` normalization) and `weightspacelabs/eval-zoo-resnet18-cifar100` (`73.89%–74.40%`; `model_00` = `74.05%`) scores higher than the Table 4 originals (`86.3%` and `69.6%`). Possible cause (not verified): Table 4 may have evaluated a different checkpoint or earlier epoch from Schürholt et al. (2022b) than the 10-trajectory final checkpoints later packaged in the HF `eval-model-zoos` collection. In contrast, `eval-zoo-vit-cifar10` `model_00/epoch_100` matches Table 4 (`85.12%` vs. `85.1%`), and all 4 ViT-S cells match within `1.01 pp` (`0.00 pp` on `Theta-1B enc.`).
3. **Minor API ergonomics note (`inference_mode` tensors)**: `WeightSpacePipeline.decode()` returns inference-mode tensors. Loading `decoded.state_dict` directly into a ResNet and calling `BatchNorm2d.reset_running_stats()` raises `RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed` unless state-dict tensors are cloned (`v.detach().clone()`) first.
4. **Why `R3 partial` instead of `R3`**: Although 11/12 evaluated Table 4 cells and `24/24` tests pass (`✔`) and `Theta-1B` beats `Theta-200M` on both `enc.` (`69.28%` vs. `60.08%`) and `+10` (`75.78%` vs. `67.36%`), one cell (`Theta-1B +10` on `ResNet-18 CIFAR-10`, `87.79%` vs. `82.7%`, `+5.09 pp`) exceeds the `±3.0 pp` tolerance on the upside due to the higher-accuracy released checkpoint, `Theta-200M +10` on `ResNet-18 CIFAR-10` dipped `−0.65 pp` below `enc.` (`80.46%` vs. `81.11%`), `Theta-1B` was loaded in `bfloat16` to fit 8 GB VRAM, and `Theta-3B` + ImageNet rows were outside scope.

## Environment & Reproduction Scripts
- **Hardware**: NVIDIA GeForce RTX 5060 Ti (8 GB VRAM), Linux x86_64 (`bin/caja --gpu --hilos 2 --mem 10G`, offline during evaluation)
- **Software**: Python `3.12`, `torch==2.15.0+cu132`, `torchvision==0.29.2`, `transformers==5.27.1`, `diffusers`, `timm`, `safetensors`, `wsl-theta` installed editable from `weightspacelabs/theta@b7ca355`
- **Scripts**: [scripts/run_theta_local.py](scripts/run_theta_local.py), [scripts/run_local.sh](scripts/run_local.sh)
- **Logs**: [logs/theta_summary.json](logs/theta_summary.json), [logs/pytest.out](logs/pytest.out)
