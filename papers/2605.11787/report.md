# Empirical Reproduction Report — CERTIFY-ED (arXiv:2605.11787)

- **Paper**: *CERTIFY-ED: A Multi-Layer Verification Framework for Exact Diagonalization* ([arXiv:2605.11787v2](https://arxiv.org/abs/2605.11787))
- **Upstream repository**: [sarang-kernel/CERTIFY-ED@c2af9f1c](https://github.com/sarang-kernel/CERTIFY-ED/tree/c2af9f1c082116a6abcec67e4af4a4a0c245c1f2) (`certify-ed==3.3.1.dev0`, `computational source 49b811fdccb04f50`)
- **Hardware & environment**: Local CPU (AMD Ryzen 5 7600, 2 threads in isolated offline sandbox, `0` Colab GPU units), Python 3.12, `numpy`, `scipy`, `python-flint==0.9.0`, `jsonschema`, `pytest` (optional `quspin` and `matplotlib` not installed).
- **Global verdict**: **R2** (corrected on 2026-12-27; first published as R3 partial) *(completed parts: 60-case planted-error corpus + `E7`/`E8`/`E9`/`E10` exact FLINT certifications)*
- **Authors notified**: [sarang-kernel/CERTIFY-ED#1](https://github.com/sarang-kernel/CERTIFY-ED/issues/1) (2026-12-15)

## Correction (2026-12-27)
This report was first published as "R3 partial". The criteria fixed in `objectives.md` give R2 when execution is partial, and `E0`, `E1`, `E3`, `E9` for `S=1/2` and the `decorated_square` lattice were not run. "R3 partial" was not in those criteria. The results of the parts that did run have not changed.

## Results
The 60-case planted-error corpus (`53/53` planted errors detected, `0` missed, `0` false alarms on `7/7` clean controls, `62 s`) and the exact FLINT (`S6`) applications in `run.py` (`E9` Pyrochlore `S=1` contradiction `λ_min ≤ -1.6380246425` vs. `-1.632985`, `E10` AKLT exact `η` bounds on 4 lattices + 6-site kernel check, `E7` Heisenberg 4×4 `CERTIFIED`, `E8` `symveig` comparison across 17 systems) reproduce with unmodified upstream code. O1 is graded `≈`/`—` because the repository evolved from `arXiv:2605.11787v2` (v1) to v3.3.1 (`2,693` tests), `E0`/`E1`/`E3` were skipped without optional `quspin`, and each of the two `pytest` runs recorded `2,504` passed, `188` skipped, and `1` failure (`1` different flaky failure per run).

| Objective | Benchmark / Check | Published / Expected | Obtained | Verdict | Log |
| --- | --- | --- | --- | --- | --- |
| **O1a** | `pytest` suite (standalone & inside `run.py`) | `100%` pass (`arXiv v2`: `53+81` tests; v3.3.1: `2,693` tests) | `2,504` passed, `188` skipped, `1` failed in both runs (`322.57 s` and `310.33 s`; different single failure in each run) | **≈** | [pytest.log](logs/pytest.log), [tests.log](logs/run_quick/tests.log) |
| **O1b** | `E0` (`e0_verifier_validation.py`) | Verifier validation, `0` false positives | Skipped (`skipped (needs quspin)`) | **—** | [SUMMARY.md](logs/run_quick/SUMMARY.md) |
| **O2** | Planted-error corpus (`corpus/run_corpus.py`, 60 cases / 14 classes) | `53/53` detected, `0` missed, `0` false alarms (`7/7` controls) | **`53/53` detected, `0` missed (`unsound 0, silent 0, error 0`), `0` false alarms (`7/7` clean controls)** (`62 s`) | **✔** | [report.md](logs/corpus_results/report.md) |
| **O3a** | `E9` Pyrochlore (`arXiv:2601.07800`, `S=1` exact FLINT) | Contradiction `λ_min ≤ -1.6380246` vs. `-1.632985` | **`eigenvalue <= -1.6380246425` vs. `-1.632985` (`contradiction True`, margin `5.040e-03`, `2.6 s`)** | **✔** | [E9.log](logs/run_quick/E9.log) |
| **O3b** | `E9` Pyrochlore `S=1/2` (`λ_min ≥ -0.550158299`) | Exact FLINT lower bound | Not run in `run.py` quick mode | **—** | [E9.log](logs/run_quick/E9.log) |
| **O3c** | `E10` 2D AKLT (`arXiv:1911.01410`, 4 quick-mode lattices + 6-site kernel) | `star 0.1110430220`, `square_octagon_par 0.1061446858`, `square_octagon_perp 0.1589663310`, `cross 0.1997384500`, `decorated_honeycomb 0.1530329085`, criterion `True` | **`star ≤ 0.1110430220` (`True`), `square-octagon` `4η_⊥ + 2η_∥ ≤ 0.848155` (`True`), `cross ≤ 0.1997384507` (`True`), `decorated_honeycomb ≤ 0.1530329086` (`True`), 6-site `kernel = VBS range: True` (`26.9 s`)** *(`decorated_square` not in quick mode)* | **✔** | [E10.log](logs/run_quick/E10.log) |
| **O3d** | `E1`, `E3` (precision / Hermiticity) | Bounds `~10^-14`–`10^-15` | Skipped (`skipped (needs quspin)`) | **—** | [SUMMARY.md](logs/run_quick/SUMMARY.md) |

## Additional Checks (Not Counted Toward Global Verdict)
- **`E7` (2D Heisenberg 4×4 PBC, `Sz=0`, 32 symmetry sectors)**: `E0 = -11.228483208429`, exact FLINT radius `1.203101297864281e-14`, status `CERTIFIED` in `55.9 s` ([E7.log](logs/run_quick/E7.log)).
- **`E8` (`symveig` comparison across 17 systems, `L=4..12`)**: `complete True, reference outside by 0.0e+00` on all 17 systems (`99.1 s`, [E8.log](logs/run_quick/E8.log)).
- **IEEE 754 runtime probe**: `floating-point standard model holds: True` ([SUMMARY.md](logs/run_quick/SUMMARY.md)).

## Setup Notes, Deviations, and Observed Failures
1. **Repository evolution (v1 in `arXiv:2605.11787v2` → v3.3.1 at `c2af9f1c`)**: The repository has expanded beyond the v2 preprint (`53` unit + `81` validation tests) to `2,693` tests, the 60-case planted-error corpus, and exact FLINT applications (`E7`–`E10`).
2. **Single pytest failure in each run (`2,504/2,505` passed, `188` skipped)**:
   - Standalone run ([pytest.log](logs/pytest.log)): `tests/test_d04_experiment.py::test_two_openblas_pools_listed_in_another_order_by_the_workers_compare_equal` failed (`assert {'forward'} == {'forward', 'reversed'}`); this test passed in the second run inside `run.py`.
   - `run.py` run ([tests.log](logs/run_quick/tests.log)): `tests/test_recorder.py::test_cli_certify_from_recorded_bundle` failed schema conformance because elapsed timings were negative (`statements/3/seconds: -1.775461`, `timing/total_seconds: -1.6676170825958252`); this test passed in standalone run 1. *Possible cause (not verified):* wall-clock step under WSL2 if elapsed durations are computed from non-monotonic wall time rather than `time.monotonic()`/`time.perf_counter()`.
3. **Optional dependencies omitted**: Without `quspin`, `run.py` skips `E0`, `E1`, `E3`, and `188` tests. Without `matplotlib`, `make_numbers_apps.py` fails with `ModuleNotFoundError: No module named 'matplotlib'` ([make_numbers_apps.log](logs/run_quick/make_numbers_apps.log)).
4. **Corpus runner CLI**: `corpus/run_corpus.py` takes `--results <dir>` (not `--out`).

## Compute Cost
- Local CPU only (`~12 min` total across `pytest`, `run.py --jobs 2`, and `corpus/run_corpus.py`), **`0` Colab compute units**.
