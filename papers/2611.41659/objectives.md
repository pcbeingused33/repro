# Pre-Registered Reproduction Objectives — ScreenSpot-Efficiency: Time to Ground (`arXiv:2611.41659`)

- **Paper**: *Time to Ground: Can GUI Grounding Match Human Efficiency?* (`arXiv:2611.41659`, 2026)
- **Official repository**: `https://github.com/DANG-ai/ScreenSpot-Efficiency-Code` @ `4b17780189116a2023e8f2e3dc4fdf08ba4bc6b8`
- **Official dataset**: `DDAI-D/ScreenSpot-Efficiency` (9,160 GUI grounding tasks across 36 scenario types with expert human reference times)
- **Pre-registration date**: 2026-12-16 (committed and pushed before executing any upstream code)
- **Planned environment**: Google Colab **NVIDIA L4 (24 GB VRAM)** using the pinned `environments/native017.txt` stack (`vllm==0.17.1`, `torch==2.10.0`, `transformers==4.57.6`) and unmodified `run_test.py` (`--benchmark sse --runs 1`) against `vllm serve` launched with the exact `serve_args` from `models.json` (note: `serve_h200.py` enforces an explicit `"H200"` CUDA device-name guard, whereas `run_test.py` natively supports `--endpoint` against an OpenAI-compatible vLLM server).

## Objectives and Tolerances

### O1 — `GUI-Owl-1.5-2B` (`mPLUG/GUI-Owl-1.5-2B-Instruct`, `gui_owl_2B_instruct` / `native`) on full ScreenSpot-Efficiency (9,160 tasks, Table 3 p. 9)
- **Published reference (Table 3, p. 9, RTX 3090 24 GB)**:
  - Hardware-independent spatial accuracy **`Acc-S = 21.8%`** · Tolerance: **`±1.5 pp`** (`[20.3%, 23.3%]`).
  - Latency-dependent metrics (RTX 3090 vs. L4, single pass `--runs 1` vs. 5-run mean): `Acc = 15.0%`, `Time = 1.16 s`, `H-GATE = 30.4` (recorded and compared transparently with the GPU/run-count difference noted).

### O2 — `GUI-Owl-1.5-4B` (`mPLUG/GUI-Owl-1.5-4B-Instruct`, `gui_owl_4B_instruct` / `native`) on full ScreenSpot-Efficiency (9,160 tasks, Table 2 p. 7)
- **Published reference (Table 2, p. 7, H200)**:
  - Hardware-independent spatial accuracy **`Acc-S = 21.8%`** · Tolerance: **`±1.5 pp`** (`[20.3%, 23.3%]`).
  - Latency-dependent metrics (H200 vs. L4): `Acc = 14.6%`, `Time = 0.49 s`, `H-GATE = 34.9` (recorded and compared transparently noting the L4 vs. H200 hardware shift).

### O3 — Official Benchmark Input Integrity (`run_test.py --check-inputs`)
- Run unmodified `python run_test.py --check-inputs` over the `DDAI-D/ScreenSpot-Efficiency` snapshot and verify **`9,160 / 9,160`** valid tasks with `0` schema, target-geometry, or timing-annotation errors.

## Global Verdict Criteria
- **R3**: O1 completes all 9,160 tasks and reproduces `Acc-S` within `±1.5 pp` (`✔`), alongside O3 (`✔`).
- **R3 partial**: O3 verifies and only a secondary claim reproduces strictly within tolerance.
- **R2**: Only a subset finishes within Colab session limits or hardware/protocol differences prevent a strict O1 comparison.
- **R4 (pending double review)**: Full 9,160-task run with exact checkpoint and protocol falls outside the `Acc-S` tolerance (subject to independent double review).

## Execution status / deviations
- **O3 (`--check-inputs`)**: Completed (`✔`), `9,160 / 9,160` tasks valid (`rc=0`).
- **O1 (`GUI-Owl-1.5-2B`)**: Stopped at `61/9,160` tasks (`—`) with unmodified `run_test.py` after observing `0/61` completions (`Acc-S = 0.0%`, `Acc = 0.0%`, `10.794 s/task`, projected `~27.5 h`) caused by `video_test.py:243` forcing `sequential=True` (`<FINAL>`) on all `gui_owl` tasks including single-point tasks (`0/273` responses had both `<tool_call>` and trailing `<FINAL>`). Added an independent A/B diagnostic (`scripts/diag_gui_owl_ab.py`, `25` single-point tasks without `<FINAL>` on the same live vLLM server), which raised parse success to `24/25` (`96.0%`), `Acc-S = 36.0%`, `Acc = 20.0%`, and mean latency to `1.193 s`.
- **O2 (`GUI-Owl-1.5-4B`)**: Not executed (`—`) after isolating the `gui_owl` family-wide `SEQUENTIAL` conflict in `video_test.py:243`.
- **Environment note**: `uv pip install` against `environments/native017.txt` required `--index-strategy unsafe-best-match` to resolve `flashinfer-python==0.6.4` from PyPI alongside the PyTorch `cu128` extra index.
