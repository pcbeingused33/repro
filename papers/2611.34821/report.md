# Empirical Reproduction Report — LoopTitan (arXiv:2611.34821)

- **Paper**: *LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?* ([arXiv:2611.34821](https://arxiv.org/abs/2611.34821))
- **Upstream repository**: [datamllab/LoopTitan@207000e](https://github.com/datamllab/LoopTitan/tree/207000e38c190b6ea9f354aa2ba350048c8aea06)
- **Official checkpoints**: `huggingface.co/NaturalScale` (10 Phase 1 checkpoints)
- **Hardware & environment**:
  - **O1**: Local CPU (AMD Ryzen 5 7600, 2 threads in isolated offline sandbox, Python 3.15.2, `pytest==8.3.3`, `0` Colab units).
  - **O2 + O3**: Google Colab **NVIDIA L4 (22.03 GB VRAM)**, `torch==2.14.1+cu130`, `transformers==5.20.2`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `7h 10m` (`~19.6` Colab units at `2.73/hr`).
- **Global verdict**: **R3 partial** *(10/10 DCLM test checkpoints & Phase-1 budgets ✔; 2/690 `pytest` failures in O1a)*
- **Authors notified**: [datamllab/LoopTitan#325](https://github.com/datamllab/LoopTitan/issues/325) (2026-12-15)

## Results
The official DCLM `test` split reconstructed with unmodified `scripts/recipe_data.py` matches `docs/evidence/p1-data-manifest.json` bit-for-bit (`10/10` test-shard SHA-256 matches, `10,009,889` valid label tokens, `8,212` documents, `44,371,521` label bytes, `byte_table_sha256: b504f8826a5ed6fc6a83ceb55c1c96f6c757ada30c6e38c46995ae2e5b74e17c`), and all **10/10 official checkpoints** in **O2 + O3** reproduce their published `test_bpb` within **`±0.000174 mBPB`** across the 9 checkpoints with 12-decimal references and **`+0.041997 mBPB`** against the 4-decimal Table B2 entry for `MoE12-Deep` (pre-registered tolerance: `±0.5 mBPB`, all **✔**). Analytical Phase-1 budget checks (`scripts/compare_recipes.py`, O1b) confirm all 6 pairs within `±5%` (**✔**), while the non-torch `pytest` suite (O1a) recorded `688` passed, `96` skipped, and `2` failed (**✘**), setting the global verdict to **R3 partial** under our pre-registered rule.

### O1 — Analytical Budget Checks and Repository Tests (Local CPU, [o1_cpu.log](logs/o1_cpu.log))
| Objective | Check | Reference / Criterion | Obtained | Verdict |
| --- | --- | --- | --- | --- |
| **O1a** | `pytest` (CPU non-torch env) | `100%` pass | `688` passed, `96` skipped, `2` failed (`403.60 s`): `test_atlas_runs_without_torch_and_reproduces_the_report_csv`, `test_record_has_every_param_and_the_commit_tag` | **✘** |
| **O1b** | `scripts/lineage.py` + `compare_recipes.py` (6 Phase-1 pairs) | All 3 budgets within `±5%` | All 6 pairs within `±5%` (`m3` vs. `m4`: `−1.092%` unique non-embedding params, `+0.104%` FLOPs/token, `0.000%` logical KV bytes) | **✔** |

### O2 + O3 — Exact DCLM `test` Split Evaluation (`10,009,889` tokens / `44,371,521` bytes, FP32, tolerance `±0.5 mBPB`, [looptitan_summary.json](logs/looptitan_summary.json))
| Obj. | Checkpoint (`NaturalScale/...`) | Group | Published `test_bpb` | Obtained `test_bpb` | `Δ` (`mBPB`) | `CE` | Eval Time | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **O2** | `LoopTitan-MoE12-1.3B-A0.2B-AdamW` (`m0`) | Matched AdamW | `0.99953304` | `0.99953299` | `-0.000046` | `3.072698` | `1,986.7 s` | **✔** |
| **O2** | `LoopTitan-Unrolled-1.3B-A0.2B-AdamW` (`m4`) | Matched AdamW | `0.99064537` | `0.99064547` | `+0.000100` | `3.045359` | `2,250.1 s` | **✔** |
| **O2** | `LoopTitan-Looped-1.3B-A0.2B-AdamW` (`m3`) | Matched AdamW | `0.99054390` | `0.99054408` | `+0.000174` | `3.045051` | `2,517.9 s` | **✔** |
| **O2** | `LoopTitan-MoE12-1.3B-A0.2B-Muon` (`m0`) | Matched Muon | `0.97437639` | `0.97437639` | `+0.000001` | `2.995303` | `1,980.5 s` | **✔** |
| **O2** | `LoopTitan-Base-1.3B-A0.2B` (`u-muon`) | Matched Muon | `0.97016518` | `0.97016514` | `-0.000047` | `2.982363` | `2,220.1 s` | **✔** |
| **O2** | `LoopTitan-Unrolled-1.3B-A0.2B-Muon` (`m4`) | Matched Muon | `0.97104293` | `0.97104303` | `+0.000099` | `2.985057` | `2,250.2 s` | **✔** |
| **O2** | `LoopTitan-Looped-1.3B-A0.2B-Muon` (`m3`) | Matched Muon | `0.97067648` | `0.97067638` | `-0.000096` | `2.983934` | `2,529.1 s` | **✔** |
| **O3** | `LoopTitan-MoE12-Revisit-1.3B-A0.3B-Muon` | Unmatched Muon | `0.96213420` | `0.96213416` | `-0.000046` | `2.957665` | `2,616.3 s` | **✔** |
| **O3** | `LoopTitan-MoE12-Deep-1.3B-A0.3B-Muon` | Unmatched Muon | `0.9639` *(4 dec.)* | `0.96394200` | `+0.041997` | `2.963231` | `2,502.2 s` | **✔** |
| **O3** | `LoopTitan-MoE12-2xExperts-2.6B-A0.2B-Muon` | Unmatched Muon | `0.96452474` | `0.96452471` | `-0.000021` | `2.965015` | `2,383.9 s` | **✔** |

### Derived Comparisons (Figure 1 & Table B2)
- **AdamW revisit delta**: `m3 − m4 = -0.101 mBPB` (`0.990544 − 0.990645`), matching the published `-0.10 mBPB`.
- **Optimizer switch (`MoE-12`)**: `m0_muon − m0_adamw = -25.157 mBPB` (`0.974376 − 0.999533`).
- **Matched Muon**: `LoopTitan-Base` (`0.970165`) is `-0.511 mBPB` below `LoopTitan-Looped` (`0.970676`) without parameter revisit.
- **Unmatched Muon**: relative to `m0_muon` (`0.974376`), `Revisit` gains `-12.242 mBPB`, `2xExperts` gains `-9.852 mBPB`, and `MoE12-Deep` gains `-10.434 mBPB` — capturing **`85.2%`** of the `Revisit` improvement without parameter revisit (paper: `~85–90%`).

## Deviations and Observed Issues
1. **`--batch-size 1` instead of `--batch-size 4`**: Used `--batch-size 1` in FP32 at `seq_len=4096` to fit `22.03 GB` L4 VRAM. In `eval` mode over the full split, token-summed cross-entropy is mathematically invariant (`|Δ| ≤ 0.000174 mBPB` vs. published HF `eval-test.json`).
2. **Two `pytest` failures in O1a ([o1_cpu.log](logs/o1_cpu.log))**:
   - `tests/comparison/test_torch_free_import.py::test_atlas_runs_without_torch_and_reproduces_the_report_csv`: regenerated `atlas.csv` differs in parameter/FLOP columns from the committed `eval/atlas/atlas-p1.csv`.
   - `tests/scripts/test_run.py::test_record_has_every_param_and_the_commit_tag`: asserted `cuda.txt == '<unset>'`, whereas the isolated CPU sandbox exports `CUDA_VISIBLE_DEVICES=""` (empty string).
3. **Missing `eval-test.json` on `NaturalScale/LoopTitan-MoE12-Deep-1.3B-A0.3B-Muon`**: Unlike the other 9 checkpoints, this HF repository omits `eval-test.json` (`hf_eval_test_bpb: null`), so comparison uses the 4-decimal Table B2 value (`0.9639`).

## Compute Cost
- Google Colab `NVIDIA L4`: `7h 10m` (`~19.6` Colab units at `2.73/hr`) + Local CPU `~7 min` (`0` units).
