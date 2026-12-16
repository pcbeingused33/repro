# Empirical Reproduction Report — DFlash (arXiv:2602.06036)

- **Paper**: *DFlash: Block Diffusion for Flash Speculative Decoding* (Jian Chen, Yesheng Liang, Zhijian Liu — UC San Diego / Z-Lab, ICML 2026; [arXiv:2602.06036](https://arxiv.org/abs/2602.06036))
- **Upstream repository**: [z-lab/dflash@1a3834c](https://github.com/z-lab/dflash/tree/1a3834c3bcadca24a3b996ef102ec8dd957514a0) (`v0.1.1`, unmodified)
- **Official checkpoints**: `Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16`, `Qwen/Qwen3-4B` + `z-lab/Qwen3-4B-DFlash-b16`
- **Hardware & environment**:
  - **O1a (`Qwen3-8B` `mt-bench`)**: Google Colab **NVIDIA A100-SXM4-40GB** (`5,739.3 s` ≈ `1h 36m`).
  - **O1b–O1e & O2a–O2d**: Google Colab **NVIDIA RTX PRO 6000 Blackwell Server Edition (`G4`, `95.0 GB` VRAM)** (`11,890.2 s` ≈ `3h 18m` for the 8 saved benchmarks; peak VRAM `17.67 GB` on `Qwen3-8B`).
  - **Software**: Python 3.13, `torch==2.14.1+cu130`, `transformers==5.25.0` (pinned in `pyproject.toml [local]`), `bfloat16`, `sdpa`, `temperature=0`, `reasoning=off`, `block_size=16`, `max_new_tokens=2048`.
- **Global verdict**: **R3** *(all 6/6 full-dataset `τ` claims on `Qwen3-8B` and `Qwen3-4B` match Table 1 within `±0.052`, vs. `±0.50` tolerance)*
- **Authors notified**: [z-lab/dflash#185](https://github.com/z-lab/dflash/issues/185) (2026-12-15)

## Results
Unmodified `z-lab/dflash@1a3834c` reproduces all **6/6 full-dataset** mean acceptance length (`τ`) claims in **O1** (`Qwen3-8B`) and **O2** (`Qwen3-4B`) within **`±0.052`** of Table 1 (pre-registered tolerance `±0.50`, all **✔**): `Qwen3-8B` achieves `4.249` vs. `4.24` (`mt-bench`, 80/80), `6.511` vs. `6.50` (`humaneval`, 164/164), and `5.927` vs. `5.95` (`mbpp`, 257/257); `Qwen3-4B` achieves `4.359` vs. `4.35` (`mt-bench`), `6.641` vs. `6.64` (`humaneval`), and `6.038` vs. `6.09` (`mbpp`). All 3 completed 128-sample subsets (`O1d`, `O1e`, `O2d`) also agree within `±0.169` (`≈` due to subset sampling); `O2e` (`Qwen3-4B` `gsm8k`) was interrupted at `80/128` (`—`) by a local power outage.

### Primary Claims — Mean Acceptance Length `τ` (Table 1, p. 6; [dflash_summary.json](logs/dflash_summary.json))
| Obj. | Model & Dataset | Samples (Turns) | GPU | Published `τ` | Obtained `τ` | `Δ` | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **O1a** | `Qwen3-8B` `mt-bench` | `80/80` (`160`) | A100 | `4.24` (`±0.50`) | `4.249` | `+0.009` | **✔** |
| **O1b** | `Qwen3-8B` `humaneval` | `164/164` (`164`) | G4 | `6.50` (`±0.50`) | `6.511` | `+0.011` | **✔** |
| **O1c** | `Qwen3-8B` `mbpp` | `257/257` (`257`) | G4 | `5.95` (`±0.50`) | `5.927` | `-0.023` | **✔** |
| **O1d** | `Qwen3-8B` `math500` (`seed=42`) | `128/500` (`128`) | G4 | `7.87` *(ref. `±0.80`)* | `7.828` | `-0.042` | **≈** |
| **O1e** | `Qwen3-8B` `gsm8k` (`seed=42`) | `128/1,319` (`128`) | G4 | `6.54` *(ref. `±0.80`)* | `6.394` | `-0.146` | **≈** |
| **O2a** | `Qwen3-4B` `mt-bench` | `80/80` (`160`) | G4 | `4.35` (`±0.50`) | `4.359` | `+0.009` | **✔** |
| **O2b** | `Qwen3-4B` `humaneval` | `164/164` (`164`) | G4 | `6.64` (`±0.50`) | `6.641` | `+0.001` | **✔** |
| **O2c** | `Qwen3-4B` `mbpp` | `257/257` (`257`) | G4 | `6.09` (`±0.50`) | `6.038` | `-0.052` | **✔** |
| **O2d** | `Qwen3-4B` `math500` (`seed=42`) | `128/500` (`128`) | G4 | `7.84` *(ref. `±0.80`)* | `8.009` | `+0.169` | **≈** |
| **O2e** | `Qwen3-4B` `gsm8k` (`seed=42`) | `80/128` *(partial)* | G4 | `6.53` *(ref. `±0.80`)* | `6.175` *(partial)* | — | **—** |

### Additional Checks (Not Counted Toward Global Verdict)
| Check | Model & Dataset | Baseline (`b=1`) | DFlash (`b=16`) | Obtained Speedup | H200 Ref. | Exact Token-ID Match (`b=16 == b=1`) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A1 / A2** | `Qwen3-8B` `mt-bench` (A100) | `19.22` tok/s | `50.18` tok/s | `2.610×` | `2.75×` | `41/160` (`25.62%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-8B` `humaneval` (G4) | `60.05` tok/s | `271.27` tok/s | `4.518×` | `5.14×` | `28/164` (`17.07%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-8B` `mbpp` (G4) | `60.62` tok/s | `251.45` tok/s | `4.148×` | `4.65×` | `98/257` (`38.13%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-8B` `math500` (G4) | `60.06` tok/s | `315.41` tok/s | `5.251×` | `6.08×` | `23/128` (`17.97%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-8B` `gsm8k` (G4) | `60.41` tok/s | `272.78` tok/s | `4.516×` | `5.15×` | `53/128` (`41.41%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-4B` `mt-bench` (G4) | `75.03` tok/s | `183.50` tok/s | `2.446×` | `2.85×` | `38/160` (`23.75%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-4B` `humaneval` (G4) | `74.94` tok/s | `351.64` tok/s | `4.692×` | `5.21×` | `56/164` (`34.15%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-4B` `mbpp` (G4) | `74.54` tok/s | `318.50` tok/s | `4.273×` | `4.78×` | `92/257` (`35.80%`) | **≈ / —** |
| **A1 / A2** | `Qwen3-4B` `math500` (G4) | `74.29` tok/s | `407.86` tok/s | `5.490×` | `6.09×` | `29/128` (`22.66%`) | **≈ / —** |

Across all 9 completed benchmarks (`1,546` total turns), bitwise turn-level token-ID equivalence between `block_size=1` and `block_size=16` at `temperature=0` occurred in **`458/1,546` turns (`29.62%`)**. Possible cause (not verified): `bfloat16` floating-point non-associativity between single-token decoding and 16-token parallel verification triggers occasional `argmax` tie-breaking divergence over long generations (`max_new_tokens=2048`), while keeping `τ` closely aligned with Table 1.

## Differences, Fixes, and Limitations
- **Upstream patches**: None (`git diff` empty).
- **Dependency note**: Running against an older Colab `transformers` raised `TypeError: Cache.activate_past_recording() got an unexpected keyword argument 'recurrent_states_to_keep'` ([colab_run.log](logs/colab_run.log)); installing `transformers==5.25.0` as pinned in `pyproject.toml [local]` resolved the issue ([colab_setup.log](logs/colab_setup.log)).
- **Limitations**:
  - End-to-end speedups (`A1`) were measured on Colab `A100` (`Qwen3-8B` `mt-bench`) and `G4` (`RTX PRO 6000 Blackwell`, remaining runs) rather than `NVIDIA H200`, yielding `2.45×–5.49×` (`~5–14%` below Table 1 H200 figures; graded `≈`).
  - `math500` and `gsm8k` used 128-sample subsets (`seed=42`, matching the upstream README example, graded `≈`), and `Qwen3-4B` `gsm8k` (`O2e`) was interrupted at `80/128` by a local power outage (`—`, [colab_live.log](logs/colab_live.log)).
  - Larger models (`Qwen3-Coder-30B-A3B`, `LLaMA-3.1-8B`) and the SGLang backend were not tested.

## Compute Cost
- Google Colab `A100` (`1h 36m`, `~12.6` units) + `G4` (`~3h 28m`, `~42.9` units) ≈ **`~55.5` Colab units** total; local disk `5.3 MB` (`src/` + `tmp/`, weights cached inside ephemeral Colab VMs).
