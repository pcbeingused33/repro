# certify-ed reproduce (quick)

* commit `c2af9f1c082116a6abcec67e4af4a4a0c245c1f2`
* started 2026-12-14T21:27:03, finished 2026-12-14T21:34:33
* computational source (certify_ed/ + experiments/, see certify_ed.provenance): 49b811fdccb04f50
* floating-point standard model holds: True

| step | status | seconds | records |
|---|---|---|---|
| tests | failed | 293.4 | 1 failed, 2504 passed, 188 skipped, 15 warnings in 310.33s (0:05:10) |
| E0 | skipped (needs quspin) |  |  |
| E1 | skipped (needs quspin) |  |  |
| E2 | skipped (full mode only) |  |  |
| E3 | skipped (needs quspin) |  |  |
| E4 | skipped (full mode only) |  |  |
| E5 | skipped (full mode only) |  |  |
| E10 | ok | 27.6 | e10_aklt_20261214_213157 |
| E9 | ok | 3.3 | e9_pyrochlore_20261214_213225 |
| E7 | ok | 56.6 | e7_exact_benchmarks_20261214_213157 |
| E8 | ok | 99.8 | e8_symveig_comparison_20261214_213254 |
| numbers (provenance) | commit `c2af9f1c082116a6abcec67e4af4a4a0c245c1f2` | | make_numbers.py 79f0c30e9ef9ed16d55342e34b7d6a323050eea7, make_numbers_apps.py 6eb5bd0aa4b144078b53656441a00bf194ef1bb9 |
| make_numbers_apps.py | failed | | 0/0 checks pass |
| make_numbers.py | skipped | | needs records of e0, e1, e2, e3, e4, e5 (full run) |
