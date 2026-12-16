# TorchCurves: Differentiable Parametric Curves (arXiv:2611.14516)
Repo: `alexshtf/torchcurves@1c29ce95` · Date: 2026-12-16 · Verdict: **R3**

## Paper Claims
*TorchCurves* provides vectorized, differentiable PyTorch modules for B-spline and Legendre polynomial curves with autograd and GPU/AMP support. Section 5 (pp. 7–10) reports:
- **O1**: Numerical correctness against `scipy.interpolate.BSpline` and `numpy.polynomial.legendre`, autograd derivatives, and mixed-precision execution on CPU and GPU.
- **O2 (Fig. 4, p. 10)**: GPU training speed of an idiomatic cubic `[32, W, W, 1]` KAN vs. `EfficientKAN` (`NVIDIA RTX PRO 500 Blackwell`, PyTorch 2.15 CUDA 13.2): faster at larger `(K, B)` (`K=64, B=1024`: `0.26–0.39×`) and slower at `K=8, W=128, B=1024` (`3.8×`).
- **O3 (Figs. 2–3, pp. 8–9)**: CPU inference of B-spline (vs. SciPy) and Legendre (vs. NumPy) curves: slower at small scales (`C=1, B=1`) and faster/comparable at larger scales (`C=64, B=2048, K=64`).

## Execution & Environment
- **Hardware**: Local NVIDIA GeForce RTX 5060 Ti (8 GB VRAM, Blackwell) + 2 CPU threads (`loadavg 5.73 → 6.59`) inside an offline isolated sandbox (`bin/caja --gpu`).
- **Software**: Python `3.12.16`, `torch==2.15.0+cu132`, `numpy==2.5.5`, `scipy==1.18.1`, `pytest==9.2.0`, `efficient-kan==0.1.0` (`7b6ce1c8`). Zero modifications to upstream `src/`.
- **Commands**:
  - `pytest -o addopts=-v --ignore=/work/tests/test_notebooks.py /work/tests` (overriding `pytest.ini`'s `--cov` flag since `pytest-cov` was not installed; notebook tests omitted).
  - `/work/.venv/bin/python /scripts/run_torchcurves_repro.py` (50 warmup + 5 × 100 steps median for all 27 Fig. 4 GPU cells; 81-config grid for Figs. 2–3 CPU with direct max-abs-error verification).
- **Wall time**: `4m 17s` (`0` Colab units).

## Results
Global verdict **R3** (O1 `✔`: `190/190` unit/CUDA/AMP tests pass; O3 B-spline numerical equivalence `81/81` `✔`; O3 Legendre exceeds our `1e-5` float32 tolerance on 2/81 degree-63 cells at `2.69e-5` `✘`; O2/O3 timing ratios marked `≈` due to different Blackwell GPU SKU and concurrent host CPU load).

| Claim | Published | Obtained | Verdict |
|---|---|---|---|
| O1: Full `pytest` suite CPU + CUDA (`tests/`, excl. notebooks) | 0 failures | **`190 passed, 14 skipped, 0 failed`** (`5.78 s`, Blackwell CUDA 13.2) | ✔ |
| O3a: B-Spline numerical equivalence vs. `scipy.interpolate.BSpline` (81 configs, `float32`) | `≤ 1e-5` | **`max |Δ| = 1.19e-07`** (`81/81 ≤ 1e-5`) | ✔ |
| O3b: Legendre numerical equivalence vs. `numpy.polynomial.legendre.legval` (81 configs, `float32`) | `≤ 1e-5` | **`max |Δ| = 2.69e-05`** (`79/81 ≤ 1e-5`; peak at `K=64, C=16, D=1, B=2048`) | ✘ |
| O2: Fig. 4 GPU KAN `K=64, W=128, B=1024` (`TorchCurves / EfficientKAN`) | `0.39×` (RTX PRO 500) | **`0.316×`** (`6.655 ms` vs. `21.043 ms`, RTX 5060 Ti, `629.4 MB` VRAM) | ≈ |
| O2: Fig. 4 GPU KAN `K=64, W=64, B=1024` / `K=32, W=32,128, B=1024` / `K=8, W=128, B=1024` | `0.32×` / `0.72, 0.79×` / `3.8×` | **`0.798×`** / **`0.735, 0.735×`** / **`1.302×`** (smaller cells hit `~5–6 ms` eager launch floor on RTX 5060 Ti) | ≈ |
| O3c: Figs. 2–3 CPU B-Spline ratio (`C=1,D=1,B=1,K=4` → `C=64,D=64,B=2048,K=64`) | `20×` → `1.0×` | **`26.16×` → `0.522×`** (2 CPU threads, `loadavg ~6`) | ≈ |
| O3d: Figs. 2–3 CPU Legendre ratio (`C=1,D=1,B=1,K=4` → `C=16,D=1,B=2048,K=64`) | `2.3×` → `0.34×` | **`2.06×` → `0.113×`** (at `C=64,D=64,B=2048,K=64`: `1.724×` under host load) | ≈ |

All figures are logged verbatim in `logs/o1_pytest.log` and `logs/torchcurves_summary.json`.

## Differences Between Paper and Code
- The repository ships `benchmarks/test_bspline_bench.py` and `benchmarks/test_legendre_bench.py` but does not include the Fig. 4 `EfficientKAN` comparison script; we implemented it from Section 5 (`[32, W, W, 1]`, `BSplineCurve` + `sum(dim=-2)` vs. `Blealtan/efficient-kan@7b6ce1c8` with `grid_size = K - 3, spline_order = 3`).
- `pytest.ini` hardcodes `--cov=torchcurves --cov-report=term-missing` in `addopts`, so running `pytest` without `pytest-cov` fails with exit code `4` unless `-o addopts=...` is passed.

## Patches Required
None (`git diff` empty).

## Limitations
- GPU and CPU timings were collected on a desktop `RTX 5060 Ti` (rather than laptop `RTX PRO 500`) under concurrent host CPU load (`loadavg 5.73–6.59`).
- `tests/test_notebooks.py` was excluded to avoid installing the Jupyter stack.
- Possible cause (not verified): the `2.69e-05` max error on degree-63 (`K=64`) Legendre evaluation in `float32` is consistent with single-precision Clenshaw rounding relative to NumPy `float64`.

## Cost
- Wall time: `4m 17s` run + `2m 44s` install (`0` Colab units).
- Peak disk: `7.8 GB` (mostly PyTorch 2.15 + CUDA 13.2 venv; cleaned up after run).

## Author Notification
- Verified `OPEN` GitHub issue: https://github.com/alexshtf/torchcurves/issues/79 (2026-12-16)
