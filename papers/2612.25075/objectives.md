# Pre-registered objectives — `2612.25075`

- **Paper**: *Theta: A Foundation Model of Neural Networks* (Boris Knyazev, Urban Lutz, Damian Falk, David Jin, Aron Asefaw, Léo Meynent, Moritz Grävinghoff, Tobias Ettling, Konstantinos Tzevelekakis, Rico Städeli, Damian Borth — Weight Space Labs, arXiv:2612.25075)
- **Repository**: `https://github.com/weightspacelabs/theta` (commit `b7ca355f0549b5ed1c55a348b615a1cdccb5e3f9`)
- **Public artifacts**: `weightspacelabs/theta-200M` (`0.86 GB`), `weightspacelabs/theta-1B` (`3.77 GB`), `weightspacelabs/theta-3B` (`13.07 GB`), and public held-out evaluation zoos `weightspacelabs/eval-zoo-resnet18-cifar10`, `weightspacelabs/eval-zoo-resnet18-cifar100`, `weightspacelabs/eval-zoo-vit-cifar10`
- **Planned compute**: Local RTX 5060 Ti (8 GB VRAM, sandboxed) for `O1` (`Theta-200M` and `Theta-1B`) and `O2` (`pytest`); optional Colab L4 for `O3` (`Theta-3B`) if a slot opens.

## Objectives

- **O1 (Primary — Reconstruction and 10-step latent refinement on the three unseen CIFAR zoos, Table 4, p. 12)**:
  - Evaluate `Theta-200M` and `Theta-1B` on the final checkpoint of `model_00` from each of the three public held-out evaluation zoos (`eval-zoo-resnet18-cifar10` `epoch_050`, `eval-zoo-resnet18-cifar100` `epoch_060`, `eval-zoo-vit-cifar10` `epoch_100`), measuring top-1 test accuracy (%) of the original network, the decoded network from encoder latents (`enc.`, no text description; with BatchNorm statistics recomputed on unlabeled training batches for the ResNet-18 models per Section 6.2 / Appendix D.2), and after 10 Adam latent-refinement steps (`lr=0.05`, masked relative squared error per window, following `notebooks/refine.ipynb`).
  - Published targets (Table 4, single runs):
    - `ResNet-18 CIFAR-10 (unseen)` (orig `86.3%`): `Theta-200M` `79.0%` (`enc.`) → `80.6%` (`+10`); `Theta-1B` `82.0%` (`enc.`) → `82.7%` (`+10`).
    - `ResNet-18 CIFAR-100 (unseen)` (orig `69.6%`): `Theta-200M` `59.1%` (`enc.`) → `63.2%` (`+10`); `Theta-1B` `58.2%` (`enc.`) → `65.9%` (`+10`).
    - `ViT-S CIFAR-10 (unseen)` (orig `85.1%`): `Theta-200M` `39.2%` (`enc.`) → `60.9%` (`+10`); `Theta-1B` `64.1%` (`enc.`) → `74.7%` (`+10`).
  - **Success criterion (`✔`)**:
    - Top-1 accuracy within `±3.0 pp` of Table 4 on each evaluated cell (accounting for single-run evaluation, unlabeled BatchNorm recalibration, and hardware/library differences explicitly noted in `notebooks/refine.ipynb`), plus the main qualitative ordering (`+10` improves over `enc.` on all 3 networks for both model sizes, and `Theta-1B` exceeds `Theta-200M` in mean top-1 across the 3 networks for both `enc.` and `+10`).
- **O2 (Secondary — Official unit test suite)**:
  - Run `pytest -q tests/` on the unmodified `weightspacelabs/theta` repository.
  - **Success criterion (`✔`)**: 100% pass (`0 failed`).
- **O3 (Optional secondary — `Theta-3B` on the same three unseen CIFAR zoos, Table 4)**:
  - If a Colab L4 slot becomes available, repeat `O1` with `weightspacelabs/theta-3B` (Table 4: ResNet-18 CIFAR-10 `83.0% → 84.4%`, ResNet-18 CIFAR-100 `60.3% → 65.4%`, ViT-S CIFAR-10 `73.3% → 81.8%`, tolerance `±3.0 pp`).

## Explicitly excluded
- ImageNet-1k classifiers (ResNet-18, ResNet-50, ViT-S on 50,000 ILSVRC2012 validation images): requires gated/manual ImageNet archive download.
- 50,000-model training-collection embedding evaluation (Table 3 / Figure 9) and pretraining from scratch (170B weight tokens).
- Text-description conditioning via `Qwen3-Embedding-8B` remote InferenceClient (`HF_TOKEN`).

## Execution status / deviations

- **Executed on 2026-12-17** on local NVIDIA GeForce RTX 5060 Ti (8 GB VRAM, `torch==2.15.0+cu132`, `transformers==5.27.1`, `timm`, offline inside `bin/caja --gpu` after prefetching public CIFAR-10/100 and Hugging Face artifacts). Total runtime: `5m 20s` (`0` Colab units).
- **O1 (`Theta-200M` + `Theta-1B` on the 3 unseen CIFAR zoos)**: executed all 12 cells (`enc.` and `+10` refinement steps with Adam `lr=0.05`, BatchNorm stats recomputed on 20 unlabeled CIFAR train batches of size 256 for ResNet-18).
  - **Deviations**:
    1. `Theta-1B` (`3.77 GB` in fp32) was loaded in `bfloat16` (`encode_batch_size=2`, `refine_windows_per_batch=1`) with `torch.autocast("cuda", dtype=torch.bfloat16)` during decoding/refinement to fit 8 GB VRAM (matching Theta's built-in `amp_dtype: "bfloat16"`). `Theta-200M` ran in `float32` weights with `bfloat16` autocast (`batch_size=4`).
    2. `pipeline.decode()` returns inference-mode tensors, so decoded state dicts were detached and cloned (`v.detach().clone()`) before loading into ResNet-18 modules for BatchNorm recalibration (otherwise `BatchNorm2d.reset_running_stats()` raises `RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed`).
    3. The released Hugging Face `eval-zoo-resnet18-cifar10` (`model_00/epoch_050`: `92.38%`, all 10 models `91.8%–92.4%`) and `eval-zoo-resnet18-cifar100` (`model_00/epoch_060`: `74.05%`, all 10 models `73.9%–74.4%`) final checkpoints have higher original accuracy than Table 4 (`86.3%` and `69.6%`); `eval-zoo-vit-cifar10` (`model_00/epoch_100`: `85.12%`) matches Table 4 (`85.1%`).
- **O2 (`pytest -q tests/`)**: executed unmodified (`24 passed in 7.89s`, `0 failed`).
- **O3 (`Theta-3B` on Colab L4)**: not executed (`—`, local GPU run completed without needing Colab compute).
