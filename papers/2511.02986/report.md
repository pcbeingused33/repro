# scLDM: Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models (arXiv 2511.02986)

Repo: `czi-ai/scldm`@`3be2f3a7f2ad11f262b8f58cc8eecea90b46e8e6` · Date: 2026-12-17 · Verdict: **R2**

## What the Paper Claims
- *Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models* (Giovanni Palla et al., Chan Zuckerberg Initiative, `arXiv:2511.02986`) introduces **scLDM** (Transformer VAE + latent diffusion with Negative Binomial decoder) with public checkpoints and datasets at `s3://czi-scldm`.
- **Table 2** (p. 8, Dentate Gyrus on HVGs):
  - Unconditional `scLDM (NB)`: `W2 = 10.710 ± 0.034`, `MMD2 RBF = 0.017 ± 0.000`, `1-NN = 0.709 ± 0.002`, `Precision = 0.664 ± 0.001`, `Recall = 0.291 ± 0.004` (vs. `scLDM (Gauss)`: `W2 = 17.678`, `MMD2 RBF = 0.185`, `1-NN = 0.991`, `Precision = 0.212`, `Recall = 0.000`).
  - Conditional `scLDM (NB)`: `W2 = 10.485 ± 0.271`, `MMD2 RBF = 0.084 ± 0.008`, `1-NN = 0.689 ± 0.007`, `Precision = 0.643 ± 0.016`, `Recall = 0.276 ± 0.015`.
- **Table 1** (p. 8, Dentate Gyrus VAE reconstruction `scLDM (NB)`): `RE = 4571.6 ± 26.5`, `PCC = 0.273 ± 0.005`, `MSE = 0.206 ± 0.002`.

## What We Executed
- **Environment**:
  - **Local** (`bin/caja --gpu`, RTX 5060 Ti 8 GB, Python `3.12.16`, `torch==2.7.0+cu128`, `anndata==0.10.9`, `scvi-tools==1.2.1`, `cellarium-ml==0.0.8`): `pytest -v tests/` (`13 passed, 1 skipped`, `12.89 s`; full generation at `test_batch_size=16` was paused by local gaming mode).
  - **Google Colab NVIDIA L4 (22.0 GB VRAM)** (`Python 3.12.3`, `torch==2.7.0+cu128`, `anndata==0.10.9`, `scvi-tools==1.2.1`, `lightning==2.4`, `cellarium-ml==0.0.8`): `pytest -v tests/` plus unmodified `experiments/scripts/inference.py` (`--config-name generation.yaml`, `test_batch_size=64`, `num_workers=2`, `guidance_weight.clusters=1.0`, which outputs both `generated_unconditional` and `generated_conditional` in a single pass per `scldm/_utils.py:232-239`) on `dentate_gyrus_negative_binomial.ckpt` (`57/57` batches, `2,898.3 s`) and `dentate_gyrus_gaussian.ckpt` (`57/57` batches, `3,314.6 s`).
- **Metrics (reimplemented in `scripts/run_scldm_colab.py` using upstream `scldm.evaluations.wasserstein` and `scldm.mmd.mix_rbf_mmd2`)**: `2,000` HVGs from `dentategyrus_train.h5ad`, `normalize_total(1e4)` + `log1p`, evaluated in PCA-30, PCA-50, and raw 2,000-HVG space (global and 14-cluster mean for conditional).
- **Colab compute**: `~6.7` actual L4 units (`~5.4` units for the main `1 h 58 min` run + `~1.3` units on prior setup/OOM attempts at `test_batch_size=128`).

## Results
**Correction (2026-12-27):** the `≈` rows need spelling out. Most of the values we obtained miss the tolerances fixed in `objectives.md`, and the report did not say so. Unconditional (O1a, HVG PCA-30): `W2 12.795` against `10.710 ±1.5`, `Precision 0.954` against `0.664 ±0.08`, `Recall 0.105` against `0.291 ±0.08` are all outside; only `MMD2_med` and `1-NN` are inside. Conditional (O1b): only `W2` is inside globally, and only `MMD2_med` per cluster. The headline below also takes the closer aggregation for each metric (global `W2`, per-cluster `MMD2_med`), which no single setting produces. **Second correction (2026-12-27), checked:** the O1a and O1b metrics are withdrawn. `logs/colab_run.log` carried four scanpy warnings that `adata.X` looked already log-transformed. It is. In the official `dentategyrus_test.h5ad` (`s3://czi-scldm`), `uns` carries the authors' `log1p` marker, the raw counts are kept separately in `layers['X_counts']`, and a sample of `X` itself (`min 0.432`, `max 6.075`, mean `1.49`, no integral values) is normalised log data, not counts. Our `eval_pair` (`scripts/run_scldm_colab.py:112-115`) applies `normalize_total` and `log1p` to both sides, so the real cells were transformed twice and the generated cells once. The two clouds are not on the same scale, which also explains the shape of the numbers below (`Precision` near `0.95` with `Recall` near `0.10`). Those rows are now `—`: they measure our own scaling error, not the paper. Redoing this needs `layers['X_counts']` as the real matrix, or no second transformation on either side.

The `scLDM (Gauss)` rows never produced numbers at all: that pass aborted in `log1p` on negative outputs and then in `pca.transform` (`logs/colab_run.log`), and `logs/scldm_summary_colab.json` holds only the `nb` metrics.

The verdict stays at R2, and the reason for it is unchanged: the evaluation script is not released, so no strict comparison is possible.

The official `pytest` suite passes on both local RTX 5060 Ti and Colab L4 (`13 passed, 1 skipped`, `✔`) and unmodified `inference.py` completes all `57/57` batches for both `scLDM (NB)` (`48 m 18 s`) and `scLDM (Gauss)` (`55 m 15 s`), each generating `(7286, 17002)` cells; however, the repository omits the Table 1/2 evaluation script (exact HVG/PCA embedding, `k` for Precision/Recall, and Gaussian post-processing), so `scLDM (NB)` metrics are qualitative (`≈`: `W2 = 12.79 / 11.91` in HVG PCA-30, `MMD2_med = 0.0236 / 0.0980` per-cluster, `1-NN = 0.740`), our post-processing of `scLDM (Gauss)` raised `NaN` in `log1p` on negative outputs (`—`), and **O2** (VAE reconstruction) was not reached (`—`).

| Claim | Published | Obtained | Verdict |
|---|---|---|---|
| **O1a** Dentate Gyrus Unconditional `scLDM (NB)` (Table 2) | `W2 10.710`, `MMD2 0.017`, `1-NN 0.709`, `Prec 0.664`, `Rec 0.291` | `inference.py` `rc=0` (`3,643` cells, `48m 18s`). Reimpl. HVG PCA-30: `W2 12.795`, `MMD2_med 0.0236`, `1-NN 0.740`, `Prec 0.954`, `Rec 0.105` (PCA-50: `W2 15.948`, `1-NN 0.657`; raw 2000-HVG: `W2 45.883`, `1-NN 0.502`; `logs/scldm_summary_colab.json`) | **—** |
| **O1b** Dentate Gyrus Conditional `scLDM (NB)` (Table 2) | `W2 10.485`, `MMD2 0.084`, `1-NN 0.689`, `Prec 0.643`, `Rec 0.276` | Reimpl. HVG PCA-30 global: `W2 11.912`, `MMD2_med 0.0228`, `1-NN 0.753`, `Prec 0.962`, `Rec 0.090`; 14-cluster mean PCA-30: `W2 20.664`, `MMD2_med 0.0980`, `1-NN 0.583` (`logs/scldm_summary_colab.json`) | **—** |
| **O1c** Dentate Gyrus `scLDM (Gauss)` ablation (Table 2) | `W2 17.678 / 18.034`, `MMD2 0.185 / 0.570`, `1-NN 0.991 / 0.990` | `inference.py` `rc=0` (`57/57`, `55m 15s`, `(7286, 17002)` in `logs/colab_run.log`); our post-processing raised `ValueError: Input X contains NaN` after `log1p` on negative Gaussian outputs | **—** |
| **O2** VAE Reconstruction `scLDM (NB)` (Table 1) | `RE 4571.6`, `PCC 0.273`, `MSE 0.206` | Not reached after `o1_gauss` post-processing exception | **—** |
| **O3** Official test suite `pytest tests/` | `0` failures | **`13 passed, 1 skipped, 0 failed`** (`8.17 s` on Colab L4, `12.89 s` on RTX 5060 Ti; `logs/scldm_summary_colab.json`) | **✔** |

## Differences Between Paper and Code
1. **Missing Table 1/2 evaluation script**: the repository ships `scldm/evaluations.py` (`wasserstein`) and `scldm/mmd.py` (`mix_rbf_mmd2`), but not the evaluation script that computes Table 1/2 metrics (HVG flavor, PCA dimensionality / embedding space, `k` for Precision/Recall, RBF sigma list, and post-processing for negative Gaussian outputs). As shown in `logs/scldm_summary_colab.json`, metrics depend strongly on embedding space (`W2`: `12.79` in PCA-30 vs. `15.95` in PCA-50 vs. `45.88` in raw 2,000-HVG).
2. **`pyproject.toml` dependency conflict**: pins `anndata<=0.10.9` while leaving `scvi-tools>=1.2` unpinned; fresh installs resolve `scvi-tools 1.5.x`, which fails on import (`ModuleNotFoundError: anndata.io`). Pinning `scvi-tools==1.2.1` + `cellarium-ml==0.0.8` resolves the import error.
3. **Default `test_batch_size=128` VRAM requirement**: in `experiments/configs/generation.yaml`, `test_batch_size=128` on Dentate Gyrus (`17,002` genes) needs `~26 GiB` VRAM and hits CUDA OOM on a 22 GB L4 (`20.37 GiB` allocated when requesting `5.58 GiB` more); `test_batch_size=64` peaks at `13.7 GiB` and completes without errors.

## Required Fixes
None in upstream `src/` (`git diff` empty).

## Limitations
- Hardware deviation from pre-registration: moved from local RTX 5060 Ti (8 GB, paused by local gaming mode at `test_batch_size=16`) to Colab **NVIDIA L4 (22 GB)** at `test_batch_size=64`.
- The `log1p` `NaN` exception in our post-processing script on `scLDM (Gauss)` prevented logging numeric `O1c` metrics and advancing to `O2`.

## Cost
- Wall time: `1 h 58 min` on Colab L4 (main run).
- Colab compute: `~6.7` units (`L4`).
- Peak local disk: `12 GB` (`.venv` and downloaded S3 artifacts in `tmp/`, cleaned up after publication).

## Author Notification
- Issue opened and verified (`OPEN`): https://github.com/czi-ai/scldm/issues/24 (2026-12-17).
