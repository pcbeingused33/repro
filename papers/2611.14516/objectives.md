# Pre-Registered Reproduction Objectives — TorchCurves: Differentiable Parametric Curves (`arXiv:2611.14516`)

- **Paper**: *TorchCurves: Differentiable Parametric Curves* (`arXiv:2611.14516`, 2026)
- **Official repository**: `https://github.com/alexshtf/torchcurves` @ `1c29ce95680e66a7bbe5d9c7a7c69753735f24b2`
- **Pre-registration date**: 2026-12-16 (committed and pushed before executing any upstream code)
- **Planned environment**: Local **NVIDIA GeForce RTX 5060 Ti (8 GB VRAM, Blackwell architecture)** inside `bin/caja --gpu` (Python 3.12, PyTorch CUDA, repository `uv.lock`). Paper reference environment: Lenovo P14s Gen-7 with Intel Core Ultra 7 356H and NVIDIA RTX PRO 500 Blackwell GPU (Ubuntu 26.04.01, Python 3.12, NumPy 2.5.4, SciPy 1.18.1, PyTorch 2.15 CUDA 13.2).

## Objectives and Tolerances

### O1 — Numerical Correctness, Autograd, and AMP (Full `pytest` Suite on CPU & CUDA)
- Run unmodified `pytest` across `tests/` (`test_bspline.py`, `test_legendre.py`, `test_amp.py`, `test_maps.py`, `test_meta.py`):
  - **100% passing tests** (`0` failures on CPU and CUDA), verifying numerical equivalence against `scipy.interpolate.BSpline` / `numpy.polynomial.legendre`, `gradcheck` derivatives, and `torch.amp` mixed precision on our local Blackwell GPU.

### O2 — GPU KAN Training Speed: `TorchCurves` vs. `EfficientKAN` (Figure 4, p. 10)
- Reproduce the exact Section 5 / Figure 4 protocol (`[32, W, W, 1]` cubic KAN, `W ∈ {32, 64, 128}`, `K ∈ {8, 32, 64}`, `B ∈ {64, 256, 1024}`, 50 warmup steps + 5 repeats × 100 training steps in `float32` eager mode with Adam and MSE, median across 5 repeats) on our local `RTX 5060 Ti` Blackwell GPU.
- **Published GPU reference (Figure 4 bottom row, p. 10 — `median TorchCurves / median EfficientKAN`)**:
  - `K=8`: `B=64` → `1.2, 1.1, 1.1`; `B=256` → `1.2, 1.1, 1.9`; `B=1024` → `1.2, 2.9, 3.8` (`W=32, 64, 128`).
  - `K=32`: `B=64` → `1.2, 1.2, 1.2`; `B=256` → `1.2, 1.2, 1.1`; `B=1024` → `0.72, 0.69, 0.79`.
  - `K=64`: `B=64` → `1.1, 1.2, 1.2`; `B=256` → `1.1, 0.72, 0.49`; `B=1024` → `0.26, 0.32, 0.39`.
- **Cross-GPU hardware criterion (`RTX 5060 Ti` vs. `RTX PRO 500`)**:
  - Report all 27 GPU cells alongside host load; check the published regime crossover (`K=64, B=1024` ratio `< 0.70` across all 3 widths; `K=32, B=1024` ratio `< 1.0`; `K=8, W=128, B=1024` ratio `> 1.3`). Exact timing ratios on different GPU SKUs are evaluated separately (`≈`) per our protocol.

### O3 — CPU B-Spline (`TorchCurves` vs. `SciPy`, Fig. 2 p. 8) and Legendre (`TorchCurves` vs. `NumPy`, Fig. 3 p. 9) Inference + Direct Numerical Equivalence
- Run the grid `(C ∈ {1, 16, 64}, D ∈ {1, 16, 64}, B ∈ {1, 256, 2048}, K ∈ {4, 16, 64})` on CPU with fixed thread count:
  - **Numerical equivalence** against `scipy.interpolate.BSpline` and `numpy.polynomial.legendre.legval` (`max |Δ| ≤ 1e-5` in `float32`, `✔`).
  - **Speed crossover** (Figs. 2–3): slower at small scale (`C=1, B=1`, `ratio > 1.0`) and faster at large scale (`C=64, B=2048, K=64`, `ratio < 1.0`), reporting host load (`≈`).

## Global Verdict Criteria
- **R3**: O1 (`pytest` CPU + CUDA `0` failures) and O3 numerical equivalence (`≤ 1e-5`) pass (`✔`), and O2 (GPU) / O3 (CPU) regime crossovers hold (`≈` for cross-hardware timings).
- **R2**: Missing benchmark code or environment mismatches prevent direct comparison.
- **R4 (pending double review)**: Core numerical/autograd tests fail or the GPU/CPU scaling crossover reverses systematically.

## Execution status / deviations
- **O1**: Executed unmodified `pytest` across all non-notebook tests (`--ignore=/work/tests/test_notebooks.py`, overriding `pytest.ini`'s `--cov` flag with `-o addopts=-v` since `pytest-cov` was not installed): `190 passed, 14 skipped, 0 failed` (`5.78 s`, PyTorch `2.15.0+cu132`, Blackwell RTX 5060 Ti).
- **O2**: Executed all 27 `(K, W, B)` GPU KAN configs on local `RTX 5060 Ti` (`629.4 MB` peak VRAM) against `Blealtan/efficient-kan@7b6ce1c8` (`0` patches to `src/`). Because the desktop RTX 5060 Ti differs from the paper's laptop RTX PRO 500 and host load was `5.73–6.59`, timing ratios are marked `≈`.
- **O3**: Executed all 81 B-spline and 81 Legendre CPU configs (`--hilos 2`). B-spline numerical equivalence passed `81/81` (`max |Δ| = 1.19e-07 ≤ 1e-5`, `✔`); Legendre passed `79/81` (`max |Δ| = 2.69e-05 > 1e-5` at degree 63 in `float32`, mechanically `✘` against our `1e-5` threshold).
- **Correction (2026-12-27)**: the verdict changes from R3 to **R2**. The GPU crossover fixed above did not hold (`K=64, B=1024`: `1.051, 0.798, 0.316×`; `K=32, W=64, B=1024`: `1.334×`), and the Legendre check missed its tolerance. The first report gave R3 and left out two of those cells. See `report.md`.
