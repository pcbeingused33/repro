# Repro — Independent Empirical Reproductions of ML & Scientific Papers

Empirical verification reports of published scientific papers with public code. For every paper we clone the upstream repository at a pinned commit, define concrete numerical claims and tolerances upfront (`objectives.md`), execute the published code in an isolated environment without modifying upstream source unless documented, compare against the published numbers, and publish an honest report (`report.md`) alongside our measurement scripts and structured logs.

## Verdict Scale
- **R0**: Does not install
- **R1**: Installs, fails to run
- **R2**: Runs, cannot compare strictly under the same conditions (e.g., missing author script/data or paper–code mismatch)
- **R3**: Reproduces within tolerance
- **R4**: Discrepancy — runs cleanly under the same conditions and the published number does not hold *(requires independent double review by a second model)*

## Published Reports

| arXiv | Paper | Upstream Repo | Verdict | Compute | Summary |
| --- | --- | --- | --- | --- | --- |
| [2606.09257](https://arxiv.org/abs/2606.09257) | **BSTabDiff**: Block-Subunit Diffusion Priors for High-Dimensional Tabular Data Generation *(NeurIPS 2026)* | [zadid6pretam/BSTabDiff@8bfe78b](https://github.com/zadid6pretam/BSTabDiff/tree/8bfe78b1515aa54cbead0362798f3a42a4b8c4d3) | **R2** *(double-reviewed)* | CPU (0 GPU units) | [Report](papers/2606.09257/report.md) — `COL`/`LNG`/`GLI` (and `COL GO-BS`) reproduce within `0.2–1.4 pp`; on the 5 datasets lacking author TSTR notebooks/CSVs (`SMK`/`AML`/`PRS`/`TOX`/`ARC`), our reconstruction with published code + Table A16.2 hyperparameters gives `−5.2` to `−20.0 pp` lower accuracy (a second model re-ran `TOX` and `ARC` with an independent script and obtained the same numbers), and Table A3.1 Acc/AUC pairs are internally implausible in `ARC`/`PRS`/`TOX`. |
| [2508.17555](https://arxiv.org/abs/2508.17555) | **Boltzina**: Efficient and Accurate Virtual Screening via Docking-Guided Binding Prediction with Boltz-2 *(AI4Mat-NeurIPS 2025)* | [ohuelab/boltzina@227f2e5](https://github.com/ohuelab/boltzina/tree/227f2e534a23c8bdecf50f5f37af6d81069e84ec) | **R3** | NVIDIA L4 (5.90 Colab units) | [Report](papers/2508.17555/report.md) — Exact match on all 6 methods' Mean AP across ~400k MF-PCBA compounds; end-to-end GPU run on `588689` (`3EVG`) reproduces Boltzina `Cycle=5` (`0.761` vs. `0.779` AUC, Spearman `0.795`), `Cycle=1` (`0.758` vs. `0.754`), gain over Vina (`+0.137` AUC), and `6.3–19.2×` GPU scoring speedup vs. Boltz-2 (`3.9–5.1×` end-to-end on 12 CPUs). Notes MAXIT/GCC-13 & `~/.boltz` setup workarounds and Meeko failure on `1J1B`. |

## Repository Layout
Each `papers/<arxiv-id>/` directory contains:
- `objectives.md` — claims, metrics, and tolerances set before running experiments (any claim later left unexecuted is flagged as such, not removed)
- `report.md` — full empirical report, hardware/software versions, limitations, and cost
- `scripts/` — independent reproduction and verification scripts
- `logs/` — structured JSON/CSV/TXT metrics produced by our runs

*(Upstream repositories and PDFs are not redistributed here; each report links directly to the exact arXiv paper and upstream commit hash.)*

## License
Scripts are MIT; reports, objectives and logs are CC BY 4.0. Third-party material (papers, upstream code, dataset excerpts) keeps its original terms. See [LICENSE](LICENSE).
