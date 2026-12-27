# Boltzina: Efficient and Accurate Virtual Screening via Docking-Guided Binding Prediction with Boltz-2 (arXiv:2508.17555)

**Paper**: [arXiv:2508.17555](https://arxiv.org/abs/2508.17555) *(AI4Mat-NeurIPS 2025)* · **Upstream Repo**: [ohuelab/boltzina@227f2e5](https://github.com/ohuelab/boltzina/tree/227f2e534a23c8bdecf50f5f37af6d81069e84ec) · **Date**: 2026-12-13 · **Verdict**: **R3**

## What the Paper Claims
- **Virtual screening on MF-PCBA (O1, Figs. 2a, 3, and 4a, pp. 5–7)**: evaluated across 8 MF-PCBA assays (~400,000 compounds total), Boltzina skips Boltz-2's diffusion structure module and scores AutoDock Vina docking poses directly with Boltz-2's affinity module, achieving **Mean AP = 0.056** vs. Boltz-2 (`0.084`), GNINA (`0.016`), and AutoDock Vina (`0.012`), with `Cycle=1` at `0.048` and `No Pose` at `0.043`. For assay `588689` (PDB `3EVG`, Dengue NS5), Fig. 3 reports ROC-AUC of `0.92` (Boltz-2), `0.84` (Boltzina), and `0.52` (Vina); for `434954-2097` (PDB `1J1B`, GSK-3β), `0.89` / `0.88` / `0.45`.
- **End-to-end GPU reproducibility (O2)**: running the full pipeline from scratch (Boltz-2 holo structure prediction → 20 Å grid center → AutoDock Vina → Boltzina `Cycle=5` and `Cycle=1` scoring) on stratified MF-PCBA subsets should reproduce the enrichment over Vina, ROC-AUC within `±0.08` of published scores on the same ligands, and ligand-level correlation `Spearman ρ ≥ 0.70`.
- **Speedup over full Boltz-2 (O3, Fig. 5a, p. 7)**: on 1×H100 GPU + 48 CPU cores, Boltzina reduces mean per-ligand runtime from `16.5 s` (Boltz-2) to `2.3 s` (**7.3×**) and `1.4 s` with `Cycle=1` (**11.8×**), with AutoDock Vina docking (~`0.8 s`/ligand across 48 CPUs) becoming rate-limiting in `Cycle=1`.

## What We Ran (Commands, Hardware, Time, Versions)
- **Deterministic local CSV audit (O1, 0 GPU units)**: downloaded the official benchmark release `v1.0.1/mf-pcba_test.zip` (8 CSVs, 399,711 compounds) and recomputed exact Mean AP and ROC-AUC on local CPU ([`logs/o1_mfpcba_audit.json`](logs/o1_mfpcba_audit.json)).
- **End-to-end GPU reproduction (O2 & O3)**: executed on an ephemeral **Colab NVIDIA L4 GPU (23,034 MiB VRAM, 12 vCPU, Ubuntu 24.04)**.
  - **Locked environment** (`uv.lock`, `uv sync --frozen --group dev`): Python `3.12.3`, `torch 2.7.0+cu126`, `boltz 2.2.1`, `boltzina 1.1.1`, `rdkit 2026.3.1`, `meeko 0.7.1`, `cuequivariance 0.9.1`, `triton 3.3.0`, AutoDock Vina `1.2.0`, MAXIT `v11.300`.
  - **Unit tests & repo smoke test**:
    - `uv run pytest tests/ --ignore=tests/test_integration.py` → **`151 passed, 7 skipped`** in `6.62 s` (`rc=0`).
    - `sample/CDK2` (`boltzina run` on `sample/CDK2/2vta.pdb`, 5 ligands) → `rc=0`, `163.1 s`, `5/5` ligands scored.
  - **O2 ([`scripts/run_on_colab.sh`](scripts/run_on_colab.sh) → [`scripts/colab_run_boltzina.py`](scripts/colab_run_boltzina.py))**:
    - Assay `588689` (`3EVG`, 275 aa, holo reference `SAH`, stratified sample seed `42`: 30 actives + 30 inactives = 60 ligands, 59 docked & scored): Boltz-2 holo prediction (`120.5 s`, peak `3.35 GiB` VRAM) → Vina (`12` workers, `exhaustiveness=8`, 20 Å box) + Boltzina `Cycle=5` (`batch_size=4`, `976.9 s`, peak `5.74 GiB` VRAM) → Boltzina `Cycle=1` reusing docked poses (`199.7 s`, `3.38 s`/lig, peak `5.74 GiB` VRAM). Outputs in [`logs/588689/metrics.json`](logs/588689/metrics.json) and [`logs/588689/merged_comparison.csv`](logs/588689/merged_comparison.csv).
    - Assay `434954-2097` (`1J1B`, 420 aa, holo reference `ANP`, 60 ligands): Boltz-2 holo prediction succeeded (`159.8 s`, peak `7.54 GiB` VRAM) and 60/60 ligands were prepared, then `mk_prepare_receptor.py` failed on the predicted receptor (details below).
  - **O3 (`run_speedup_benchmark` in [`scripts/colab_run_boltzina.py`](scripts/colab_run_boltzina.py))**: head-to-head timing on the same NVIDIA L4 over `n = 8` ligands of `588689` (`3EVG`) reusing the precomputed MSA (`3evg_0.csv`), comparing `boltz predict --model boltz2 --recycling_steps 3 --sampling_steps 200 --diffusion_samples 1 --seed 42` (`518.46 s`, `rc=0`) against `Boltzina` `Cycle=5` and `Cycle=1` (`batch_size=1`, with and without Vina docking). Results in [`logs/speedup_3evg.json`](logs/speedup_3evg.json).
- **Colab GPU consumption**: `NVIDIA L4`, **`5.90` actual compute units** across all runs and environment debugging (~`2.4` units/h; ~`2.45 h` cumulative VM time, of which `51.6 min` for the final staged run).

## Results
**Correction (2026-12-27):** the O3 speedup did not meet the threshold we fixed before running. That threshold (`≥ 4×` for `Cycle=5`, `≥ 6×` for `Cycle=1`) was written "accounting for fewer Colab CPUs (12 vs. 48)", so it applies to the paper's own metric, total runtime per ligand including Vina docking. End to end we measured `3.91×` and `5.06×` (`n=59`), below both. The `✔` was given to a GPU-score-only comparison, which leaves Vina out and is not the check we had set; that row is now `≈` and the end-to-end row is `✘`. O2 also covered one of the two planned assays. The numbers are unchanged, and the paper's qualitative claim (GPU scoring is much faster, and Vina becomes the bottleneck with fewer CPUs) still holds.

O1 matches published Mean AP to the third decimal across all 6 methods on ~400k compounds; O2 on `588689` (`3EVG`) reproduces `Cycle=5` and `Cycle=1` ROC-AUC, strong ligand-level correlation (`ρ = 0.795`), and clear enrichment over AutoDock Vina; O3 confirms the GPU scoring speedup and confirms §3.1's observation that Vina CPU docking becomes the bottleneck with fewer CPU cores. The second tested assay (`434954-2097` / `1J1B`) could not run without patching `src/` due to a Meeko 0.7.1 error on the Boltz-2 predicted receptor.

| Claim | Published | Obtained | Verdict |
| --- | --- | --- | --- |
| **O1** Mean AP (8 assays, ~400k): Boltz-2 / Boltzina / `Cycle=1` / `No Pose` / GNINA / Vina | `0.084` / `0.056` / `0.048` / `0.043` / `0.016` / `0.012` | `0.0840` / `0.0565` / `0.0479` / `0.0432` / `0.0165` / `0.0124` | ✔ |
| **O1** Per-assay ROC-AUC (Fig. 3, Boltz-2 & Boltzina, 8/8 assays) | e.g., `3EVG`: `0.92` / `0.84`; `1J1B`: `0.89` / `0.88` | `3EVG`: `0.923` / `0.845`; `1J1B`: `0.888` / `0.882` (8/8 within `±0.01`) | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): ROC-AUC Boltzina `Cycle=5` | `0.7793` (same 59 ligs) | `0.7609` (`Δ = −0.0184`, AP `0.7745` vs. `0.7929`) | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): ROC-AUC Boltzina `Cycle=1` | `0.7540` (same 59 ligs) | `0.7575` (`Δ = +0.0035`; drop vs. `C5`: `−0.0034`) | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): ligand-level correlation (`Cycle=5` / `Cycle=1`) | `ρ ≥ 0.70` (target threshold) | `C5`: Spearman `0.7950`, Pearson `0.8252`; `C1`: Spearman `0.7240`, Pearson `0.7636` | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): gain over AutoDock Vina | `+0.227` AUC (`0.779` vs. `0.552`) | `+0.137` AUC (`0.761` vs. `0.624`; Vina Spearman `0.9068`) | ✔ |
| **O2** `434954-2097` (`1J1B`): end-to-end with Boltz-2 predicted receptor | `0.88` AUC | Failed in `mk_prepare_receptor.py` (Meeko `RuntimeError` at `A:12`–`A:96`) | — |
| **O3** GPU scoring speedup vs. Boltz-2 (`3EVG`, L4, `n=8` / amortized `n=59`) | `7.3×` (`C5`) / `11.8×` (`C1`) on H100 + 48 CPU | Score-only: `6.33×`–`8.9×` (`C5`, `5.13 s`/lig GPU) and `9.29×`–`19.2×` (`C1`, `1.88 s`/lig GPU) vs. Boltz-2 (`64.81 s`/lig) | ≈ |
| **O3** End-to-end speedup incl. Vina (12 Colab vCPU vs. 48 CPU in paper) | `7.3×` (`C5`) / `11.8×` (`C1`), Vina `0.8 s`/lig | `3.91×` (`C5`, `16.56 s`/lig) / `5.06×` (`C1`, `~12.8 s`/lig) on `n=59` (`3.11×`/`3.69×` on `n=8`); Vina `~9.4–10.6 s`/lig on 12 CPUs | ✘ |
| **O3 extra** Unit test suite & `sample/CDK2` smoke test | — | `151 passed, 7 skipped` (`6.62 s`) · `sample/CDK2`: `5/5` (`163.1 s`, `rc=0`) | ✔ |

## Paper vs. Code Differences & Setup Notes
- **Empty `score_vina`/`score_gnina` cells in two CSVs of `mf-pcba_test.zip`**: `504329.csv` (`37,656 / 49,982` rows) and `588689.csv` (`27,859 / 49,985` rows) have empty Vina/GNINA cells. Dropping empty rows yields Vina ROC-AUC `0.443` and `0.609` vs. `0.50` and `0.52` in Fig. 3 (suggesting Fig. 3 imputed missing Vina/GNINA poses with a constant/random score). Boltz-2 and Boltzina have zero missing values.
- **Missing directory creation in `boltzina/cli.py:503` (`_download_boltz_models`)**: calls `download_boltz1(cache)` without creating `~/.boltz` first, raising `FileNotFoundError: '/root/.boltz/ccd.pkl'` on clean machines.
- **MAXIT build failure on Ubuntu 24.04 (GCC 13)**: `maxit-v11.300-prod-src/etc/platform.sh` checks `gcc --version` only up to GCC 11 (`11.`..`2.`), failing with `unsupported operating system` under GCC 13.
- **Meeko 0.7.1 failure on Boltz-2 predicted `1J1B` (`boltzina/engine.py:317`)**: `mk_prepare_receptor.py` raises `RuntimeError: Expected 2 paddings for (A:12, A:96) with bonds [(1, 21)], but got 0` on the predicted receptor, and `boltzina` does not pass `--allow_bad_res` or offer a fallback.
- **API detail in `Boltzina._extract_results` (`boltzina/engine.py:1064`)**: `ligand_name` stores the full input PDB file path rather than the filename stem.

## Required Patches
None on upstream source code (`src/` completely unmodified). On a clean Ubuntu 24.04 VM, `boltzina setup --all` required three environment steps (automated in [`scripts/run_on_colab.sh`](scripts/run_on_colab.sh)):
1. Install MAXIT build prerequisites (`apt-get install -y csh bison flex gcc-11 g++-11`) and prepend symlinks `gcc`/`g++ → gcc-11`/`g++-11` to `PATH` during `boltzina setup --all`.
2. Pre-create `~/.boltz` (`mkdir -p /root/.boltz`) before `boltzina setup --all`.
3. Export `RCSBROOT=/root/.boltzina/maxit-v11.300-prod-src` before running `boltzina`.

## Limitations
- Out of scope per [`objectives.md`](objectives.md): full 400,000-compound sweep (~250 GPU-h), GNINA baseline, and multi-pose selection (`Top-3`/`Top-5`).
- End-to-end GPU reproduction completed on `588689` (`3EVG`, `n=59` + `n=8` speedup benchmark), while `434954-2097` (`1J1B`) failed in Meeko receptor preparation without patching upstream `src/`.
- End-to-end speedup on Colab L4 (`3.91×`–`5.06×`) is lower than the paper's `7.3×`–`11.8×` because Colab provides 12 vCPUs vs. 48 CPU cores for AutoDock Vina; excluding Vina, GPU scoring speedup (`6.33×`–`8.9×` for `Cycle=5` and `9.29×`–`19.2×` for `Cycle=1`) directly confirms the method's design.

## Cost
- **Wall-clock time**: ~`2.5 h` cumulative session time (local O1 audit `< 5 s`; final staged Colab L4 run `51.6 min`, plus earlier MAXIT/SSH debugging runs).
- **Colab GPU**: `NVIDIA L4`, **`5.90` actual compute units** (`0` active sessions upon completion). Measured peak VRAM: `3.35 GiB` (`3EVG` holo), `5.74 GiB` (`Cycle=5`/`Cycle=1` at `batch_size=4`), `7.54 GiB` (`1J1B` holo).
- **Peak disk usage**: `248 MiB` before cleanup (81 MiB remaining locally).
