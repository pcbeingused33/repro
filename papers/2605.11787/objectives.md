# Reproduction Objectives — CERTIFY-ED (arXiv:2605.11787)

- **Paper**: *CERTIFY-ED: A Multi-Layer Verification Framework for Exact Diagonalization* (arXiv:2605.11787v2, SciPost Physics Submission)
- **Repository**: `sarang-kernel/CERTIFY-ED` (evolved to v3.0+ with v1 `legacy/` module + exact FLINT `S6` layer + 60-case planted-error corpus + Pyrochlore/AKLT applications)
- **Hardware**: Local CPU (`bin/caja --hilos 2`, 0 Colab units).
- **Local fixation date**: 2026-12-14 (git-published with execution report on 2026-12-15).

## Primary Numerical Claims to Verify

### O1 — Test suite and self-verification (`pytest` + `E0`)
- Run the repository test suite (`pytest`; `arXiv v2` states `53/53` unit tests and `81/81` validation tests in `<30 s`) and experiment `E0` (`e0_verifier_validation.py`), checking for **100% passing tests** and **0 false positives**.

### O2 — Planted-error corpus (`corpus/run_corpus.py`, 60 cases across 14 error classes)
- Run the official planted-error corpus (`arXiv v2` validates 6 injected classes; v3 expands this to 60 cases / 14 classes) and verify detection rate on planted errors (`53/53`) and `0` false alarms on clean controls (`7/7`).

### O3 — `run.py` experiments (`E0`, `E1`, `E3`, `E7`, `E8`, `E9` Pyrochlore, `E10` AKLT) with exact FLINT (`S6`) arithmetic
- Run `python run.py --jobs 2` offline, verifying in particular:
  - **E9 (Pyrochlore, `arXiv:2601.07800`)**: exact `S = 1/2` bound $\lambda_{\min} \ge -0.550158299$ certified in FLINT integer arithmetic and `S = 1` counterexample with $\lambda_{\min} \le -1.6380246$ (below published bound `-1.632985`).
  - **E10 (2D AKLT, `arXiv:1911.01410`)**: all 5 lattices (`star`, `square-octagon`, `cross`, `decorated-honeycomb`, `decorated-square`) satisfy the spectral-gap criterion in exact arithmetic.
  - **E3 (precision/Hermiticity)**: precision bounds vs. exact/Arb reference around `~10^-14`–`10^-15`.

## Verdict Criteria
- **R3** if `pytest`, `run.py` (`E0`, `E1`, `E3`, `E7`, `E8`, `E9`, `E10`), and `corpus/run_corpus.py` pass without critical errors confirming O1, O2, and O3 (documenting the v1→v3 repo evolution).
- **R2** if execution is partial or the v1→v3 evolution prevents mapping specific v2 metrics.
- **R4** if exact certifications (Pyrochlore/AKLT) fail or false certifications occur on the planted-error corpus.

## Execution status / deviations
- Executed offline in an isolated CPU sandbox (`2` threads) with `numpy`, `scipy`, `python-flint==0.9.0`, `jsonschema`, and `pytest`, without optional `quspin` or `matplotlib`.
- Because `quspin` was not installed, `E0`, `E1`, `E3`, and `188` QuSpin-dependent pytest cases were skipped. `run.py` quick mode runs `E7`, `E8`, `E9` (`S=1` contradiction only; `S=1/2` not run), and `E10` (4 lattices + 6-site kernel; `decorated-square` not included in quick mode). `make_numbers_apps.py` exited `1` due to missing optional `matplotlib`.
- `corpus/run_corpus.py` expects `--results <dir>` (not `--out`); after the initial flag error in `run_certify_cpu.sh`, `corpus/run_corpus.py --results /logs/corpus_results` completed all 60 cases in `62 s`.
- Both `pytest` invocations passed `2,504/2,505` executed tests (`188` skipped) with 1 different failure each (`test_two_openblas_pools_listed_in_another_order_by_the_workers_compare_equal` in standalone run 1; `test_cli_certify_from_recorded_bundle` with negative elapsed wall-clock seconds in `run.py` run 2). Under our verdict rules (O1 `≈`/`—`, O2 `✔`, O3 `E9 S=1` and `E10` 4 lattices `✔`), the global verdict is **R3 partial (`60-case corpus + E7/E8/E9/E10 exact FLINT`)**.
- **Correction (2026-12-27)**: the global verdict changes from "R3 partial" to **R2**, which is what the criteria above give for a partial execution.
