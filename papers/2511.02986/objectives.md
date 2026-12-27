# Pre-Registered Reproduction Objectives — scLDM: Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models (`arXiv:2511.02986`)

- **Paper**: *Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models* (Giovanni Palla et al., Chan Zuckerberg Initiative, `arXiv:2511.02986`, 2025)
- **Official repository**: `https://github.com/czi-ai/scldm` @ `3be2f3a7f2ad11f262b8f58cc8eecea90b46e8e6`
- **Official artifacts**: Public unsigned S3 bucket `s3://czi-scldm` (`datasets/dentategyrus_{train,test}.h5ad`, `resubmission/dentate_gyrus_{negative_binomial,gaussian}.{ckpt,yaml}`, `fm_observational/dentate_gyrus_log_size_factor_{mu,sd}.pkl`)
- **Pre-registration date**: 2026-12-16 (committed and pushed before executing any upstream code)
- **Planned environment**: Local **NVIDIA GeForce RTX 5060 Ti (8 GB VRAM)** inside `bin/caja --gpu` (Python 3.12, `cellarium-ml` from GitHub per README, unmodified `src/`).

## Objectives and Tolerances

### O1 — (Un)conditional Cell Generation on **Dentate Gyrus** with Official `scLDM (NB)` vs. `scLDM (Gauss)` Checkpoints (Table 2, p. 8)
Run unmodified `experiments/scripts/inference.py` with official checkpoints `dentate_gyrus_negative_binomial.ckpt` and `dentate_gyrus_gaussian.ckpt` on `dentategyrus_test.h5ad`, and compute Table 2 HVG metrics (`W2 ↓`, `MMD2 RBF ↓`, `1-NN → 0.5`, `Precision ↑`, `Recall ↑`):
- **Dentate Gyrus Unconditional — `scLDM (NB)`**:
  - `W2`: **`10.710 ± 0.034`** (tol. `±1.5`) · `MMD2 RBF`: **`0.017 ± 0.000`** (tol. `±0.015`) · `1-NN`: **`0.709 ± 0.002`** (tol. `±0.05`) · `Precision`: **`0.664 ± 0.001`** (tol. `±0.08`) · `Recall`: **`0.291 ± 0.004`** (tol. `±0.08`).
- **Dentate Gyrus Unconditional — `scLDM (Gauss)`** (key ablation control: NB clearly improves over Gaussian):
  - `W2`: **`17.678 ± 0.022`** (tol. `±2.0`) · `MMD2 RBF`: **`0.185 ± 0.001`** (tol. `±0.05`) · `1-NN`: **`0.991 ± 0.000`** (tol. `±0.03`) · `Precision`: **`0.212 ± 0.004`** (tol. `±0.08`) · `Recall`: **`0.000 ± 0.000`** (tol. `±0.05`).
- **Dentate Gyrus Conditional — `scLDM (NB)` vs. `scLDM (Gauss)`**:
  - `scLDM (NB)`: `W2 = 10.485 ± 0.271` (tol. `±1.5`), `MMD2 RBF = 0.084 ± 0.008` (tol. `±0.03`), `1-NN = 0.689 ± 0.007` (tol. `±0.05`), `Precision = 0.643 ± 0.016` (tol. `±0.08`), `Recall = 0.276 ± 0.015` (tol. `±0.08`).
  - `scLDM (Gauss)`: `W2 = 18.034 ± 0.242` (tol. `±2.0`), `MMD2 RBF = 0.570 ± 0.014` (tol. `±0.10`), `1-NN = 0.990 ± 0.001` (tol. `±0.03`).

### O2 — VAE Cell Reconstruction on **Dentate Gyrus** with `scLDM (NB)` (Table 1, p. 8)
Evaluate the VAE inside `dentate_gyrus_negative_binomial.ckpt` on `dentategyrus_test.h5ad`:
- **Published (Table 1)**: `RE ↓ = 4571.6 ± 26.5` (tol. `±200`), `PCC ↑ = 0.273 ± 0.005` (tol. `±0.03`), `MSE ↓ = 0.206 ± 0.002` (tol. `±0.03`).

### O3 — Official Test Suite (`pytest tests/`)
- Run unmodified `pytest` across `tests/` (`test_basic.py`, `test_encoder_metadata.py`, `test_load.py`, `test_tokenize.py`) and verify **`0` failures**.

## Global Verdict Criteria
- **R3**: O1 reproduces Table 2 Dentate Gyrus metrics (`scLDM (NB)` and its advantage over `scLDM (Gauss)`) within tolerance (`✔`).
- **R3 partial**: O3 and/or O2 verify within tolerance, while exact Table 2 evaluation differs due to unreleased upstream evaluation script.
- **R2**: Unreleased evaluation code prevents strict comparison under identical protocol or checkpoint exceeds 8 GB VRAM.
- **R4 (pending double review)**: Under identical protocol, `scLDM (NB)` substantially disagrees with Tables 1–2 (subject to independent double review).

## Execution status / deviations
- **Hardware & batch-size deviation**: Local RTX 5060 Ti (8 GB) passed `O3` (`pytest`: `13 passed, 1 skipped`) but `test_batch_size=16` generation was interrupted by local gaming pause; generation was moved to Google Colab **NVIDIA L4 (22 GB)** with `test_batch_size=64` (default `128` hit CUDA OOM at `20.37 / 22.03 GiB`).
- **Dependency pin**: `pyproject.toml` pins `anndata<=0.10.9` with unpinned `scvi-tools>=1.2`, which breaks on `scvi-tools 1.5.x` (`anndata.io`); resolved with `scvi-tools==1.2.1` (`--exclude-newer 2025-12-01`) and `cellarium-ml==0.0.8`.
- **O3 (`pytest`)**: Completed (`✔`), `13 passed, 1 skipped, 0 failed` on both local RTX 5060 Ti (`12.89 s`) and Colab L4 (`8.17 s`).
- **O1 (`scLDM NB` & `Gauss`)**: Unmodified `inference.py` completed `57/57` batches for both `NB` (`48m 18s`) and `Gauss` (`55m 15s`), producing `(7286, 17002)` cells each (`3,643` unconditional + `3,643` conditional). Because the repository omits the Table 2 evaluation script, `NB` metrics were computed with our own script (`≈`: HVG PCA-30 `W2 12.79 / 11.91`, `MMD2_med 0.0236 / 0.0980` per-cluster, `1-NN 0.740`), and `Gauss` post-processing hit `NaN` in `log1p` on negative outputs (`—`).
- **O2 (VAE reconstruction)**: Not reached (`—`) after the `o1_gauss` post-processing exception.
- **Correction (2026-12-27)**: most O1a/O1b values are outside the tolerances above; the `≈` marks are not passes. A possible scaling problem (double `log1p`) is flagged in `report.md` and was not checked.
