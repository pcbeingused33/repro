# Reproduction Objectives — Boltzina (arXiv:2508.17555)

- **Paper**: [arXiv:2508.17555](https://arxiv.org/abs/2508.17555) *(AI4Mat-NeurIPS 2025)*
- **Upstream Repo**: [ohuelab/boltzina@227f2e5](https://github.com/ohuelab/boltzina/tree/227f2e534a23c8bdecf50f5f37af6d81069e84ec)

## Target Claims & Tolerances

### O1 — Deterministic audit of released MF-PCBA benchmark CSVs (`v1.0.1/mf-pcba_test.zip`, 8 assays, ~400k compounds)
- **Claim** (Figs. 2a, 3, 4a, pp. 5–7): Mean AP across 8 assays: Boltz-2 `0.084`, Boltzina `0.056`, Boltzina (`Cycle=1`) `0.048`, Boltzina (`No Pose`) `0.043`, GNINA `0.016`, Vina `0.012`; per-assay ROC-AUC matching Fig. 3.
- **Tolerance**: `±0.002` Mean AP and `±0.02` ROC-AUC.

### O2 — End-to-end GPU reproduction on stratified MF-PCBA subsets
- **Protocol**: Stratified samples (seed `42`) from two high-separation holo PDB targets in Table 1: `588689` (`3EVG`, Dengue NS5, ref `SAH`) and `434954-2097` (`1J1B`, GSK-3β, ref `ANP`), running Boltz-2 holo structure prediction → 20 Å grid center → AutoDock Vina → Boltzina (`Cycle=5` & `Cycle=1`).
- **Tolerances**: ROC-AUC within `±0.08` of published scores on the same compounds, clear enrichment over Vina, ligand-level `Spearman ρ ≥ 0.70`, and bounded `Cycle=1` vs. `Cycle=5` drop (`≤ 0.08` AUC).

### O3 — Speedup vs. full Boltz-2 (Fig. 5a, p. 7) + repo tests & smoke run
- **Claim**: `7.3×` (`Cycle=5`) and `11.8×` (`Cycle=1`) faster than Boltz-2 on H100 + 48 CPU cores.
- **Protocol**: Head-to-head timing on the same Colab GPU reusing the same precomputed MSA, separating Vina CPU docking and Boltz-2 GPU scoring, plus `pytest` unit tests and `sample/CDK2`.
- **Tolerance**: Significant GPU speedup (`≥ 4×` for `Cycle=5`, `≥ 6×` for `Cycle=1`) accounting for fewer Colab CPUs (12 vs. 48).

## Out of Scope
- Full 400,000-compound sweep (~250 GPU-h), GNINA baseline, multi-pose strategies (`Top-3`/`Top-5`), and post-v1 `bioir` backend.
- **Correction (2026-12-27)**: O3 is `✘` on the pre-registered end-to-end threshold (`3.91×` / `5.06×` against `≥ 4×` / `≥ 6×`); the score-only comparison that was marked `✔` is a different metric and is now `≈`.
