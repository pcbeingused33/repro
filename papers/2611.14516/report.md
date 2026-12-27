# TorchCurves: Differentiable Parametric Curves (arXiv:2611.14516)
Repo: `alexshtf/torchcurves@1c29ce95` · Date: 2026-12-16 · Verdict: **R2** (corrected on 2026-12-27; first published as R3)

## Correction (2026-12-27)
This report was first published with verdict R3. That was wrong under the rule fixed in `objectives.md` before the run, which required the numerical checks to pass and the speed crossovers to hold.
- **GPU crossover (O2):** `K=64, B=1024` had to be below `0.70×` at all three widths. We measured `1.051×`, `0.798×` and `0.316×`, so it failed at two of three. `K=32, B=1024` had to be below `1.0×`, and at `W=64` it was `1.334×`.
- **Omitted results:** the first version did not show the `1.051×` and `1.334×` cells and did not say that the crossover checks had failed. All 27 cells are now below. They were always in `logs/torchcurves_summary.json`.
- **Legendre (O3):** the numerical check missed our `1e-5` tolerance in 2 of 81 configurations. The first version said so, but still gave R3. The CPU speed crossover at `C=64, B=2048, K=64` holds for `D=1` and `D=16` but not for `D=64` (`1.724×`).

The new verdict is R2 and not R4. The timings come from a different GPU, under load from other programs, and with a comparison script we wrote ourselves because the repository does not include the authors' one. They do not show that the paper's speed results are wrong. Nothing was run again for this correction.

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
Global verdict **R2** (O1 `✔`: `190/190` unit/CUDA/AMP tests pass; O3 B-spline numerical equivalence `81/81` `✔`; O3 Legendre exceeds our `1e-5` float32 tolerance on 2/81 degree-63 cells at `2.69e-5` `✘`; the O2 GPU crossover fails at 3 of the 6 `B=1024` cells it covers for `K=32` and `K=64` `✘`; exact timing ratios are not comparable because of the different Blackwell GPU SKU and concurrent host CPU load).

| Claim | Published | Obtained | Verdict |
|---|---|---|---|
| O1: Full `pytest` suite CPU + CUDA (`tests/`, excl. notebooks) | 0 failures | **`190 passed, 14 skipped, 0 failed`** (`5.78 s`, Blackwell CUDA 13.2) | ✔ |
| O3a: B-Spline numerical equivalence vs. `scipy.interpolate.BSpline` (81 configs, `float32`) | `≤ 1e-5` | **`max |Δ| = 1.19e-07`** (`81/81 ≤ 1e-5`) | ✔ |
| O3b: Legendre numerical equivalence vs. `numpy.polynomial.legendre.legval` (81 configs, `float32`) | `≤ 1e-5` | **`max |Δ| = 2.69e-05`** (`79/81 ≤ 1e-5`; peak at `K=64, C=16, D=1, B=2048`) | ✘ |
| O2: Fig. 4 GPU KAN crossover, `K=64, B=1024`, `W=32, 64, 128` (rule: all `< 0.70×`) | `0.26, 0.32, 0.39×` (RTX PRO 500) | **`1.051, 0.798, 0.316×`** (RTX 5060 Ti, `629.4 MB` VRAM) | ✘ |
| O2: same, `K=32, B=1024`, `W=32, 64, 128` (rule: `< 1.0×`) | `0.72, 0.69, 0.79×` | **`0.735, 1.334, 0.735×`** | ✘ |
| O2: same, `K=8, W=128, B=1024` (rule: `> 1.3×`) | `3.8×` | **`1.302×`** | ≈ |
| O3c: Figs. 2–3 CPU B-Spline ratio (`C=1,D=1,B=1,K=4` → `C=64,D=64,B=2048,K=64`) | `20×` → `1.0×` | **`26.16×` → `0.522×`** (2 CPU threads, `loadavg ~6`) | ≈ |
| O3d: Figs. 2–3 CPU Legendre ratio (`C=1,D=1,B=1,K=4` → `C=16,D=1,B=2048,K=64`) | `2.3×` → `0.34×` | **`2.06×` → `0.113×`** (at `C=64,D=64,B=2048,K=64`: `1.724×` under host load) | ≈ |

### All 27 GPU cells (`TorchCurves / EfficientKAN`)
Measured ratio, with the published one in brackets. Below 1 means that TorchCurves is faster.

| K | B | W=32 | W=64 | W=128 |
|---|---|---|---|---|
| 8 | 64 | 1.117 (1.2) | 1.104 (1.1) | 1.195 (1.1) |
| 8 | 256 | 1.235 (1.2) | 1.108 (1.1) | 1.128 (1.9) |
| 8 | 1024 | 1.089 (1.2) | 1.302 (2.9) | 1.302 (3.8) |
| 32 | 64 | 1.206 (1.2) | 1.010 (1.2) | 1.241 (1.2) |
| 32 | 256 | 0.811 (1.2) | 1.431 (1.2) | 1.123 (1.1) |
| 32 | 1024 | 0.735 (0.72) | 1.334 (0.69) | 0.735 (0.79) |
| 64 | 64 | 1.201 (1.1) | 1.191 (1.2) | 1.291 (1.2) |
| 64 | 256 | 1.174 (1.1) | 1.208 (0.72) | 1.237 (0.49) |
| 64 | 1024 | 1.051 (0.26) | 0.798 (0.32) | 0.316 (0.39) |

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
