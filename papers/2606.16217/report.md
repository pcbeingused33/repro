# Empirical Reproduction Report — symveig (arXiv:2606.16217)

- **Paper**: *symveig: Verified eigenvalue enclosures for symmetry-decomposed Hermitian matrices* ([arXiv:2606.16217](https://arxiv.org/abs/2606.16217))
- **Upstream repository**: [sarang-kernel/symveig@cc7ed75](https://github.com/sarang-kernel/symveig/tree/cc7ed750acd61668e5ac51a4aa97714f5df607bd)
- **Date executed**: 2026-12-07 *(audited & published 2026-12-15)*
- **Hardware & environment**: Local CPU (AMD Ryzen 5 7600, 8 logical CPUs under WSL2, shared host load `8–25`, isolated offline sandbox, `0` Colab GPU units), Python 3.14.10, `numpy==2.4.6` (matching authors' `2.4.6`), `scipy==1.17.1`, `matplotlib==3.11.0`, OpenBLAS 0.3.31 (`--exclude-newer 2026-06-15`, unmodified upstream `src/`).
- **Global verdict**: **R3** *(17/17 Table 1 global/sector half-widths and ratios within `≤0.4%` / `±0.01`, 17/17 containment ✔, 3/3 tests PASS ✔; Table 2 speedup is `≈` at `84.1–104.6×` on 1 BLAS thread due to host load and an upstream `--threads` early-import bug)*
- **Authors notified**: [sarang-kernel/symveig#1](https://github.com/sarang-kernel/symveig/issues/1) (2026-12-15)

## Results
Global verdict is **R3**: on all **17/17** `(model, L)` configurations from Table 1, unmodified upstream `run.py --full` reproduces global max half-widths within **`±0.2%`** (tol. `±10%`, **✔**), sector max half-widths within **`±0.4%`** (tol. `±10%`, **✔**), global/sector ratios identically to 2 decimals on 16/17 rows and within `+0.01` on `j1j2_1d_pbc L=10` (`7.91` vs. `7.90`, tol. `±0.1`, **✔**), and `all_contained=True` on **17/17** rows for both paths alongside `3/3` passing tests (**✔**). For **O3 (Table 2 timings)**, because `--threads` / auto-throttle did not take effect and our host had load `8–25`, we measured `84.1–104.6×` at $L = 12$ using explicit `OPENBLAS_NUM_THREADS=1` (same order of magnitude, graded **≈**), while raw `eigh` wall-clock time (`147.17–170.11 s`) and 8-thread default runs (`18.6×`, `24.9×`) are non-comparable (**—**).

| Objective | Claim | Published (Tables 1–2, §4.1) | Obtained | Verdict | Log |
| --- | --- | --- | --- | --- | --- |
| **O1a** | Table 1 global max half-width (17 rows) | `3.15e-14 … 3.49e-10` (tol. `±10%`) | 17/17 within **`±0.2%`** | **✔** | [comparacion_1hilo.md](logs/comparacion_1hilo.md), [summary.csv](logs/resultados_1hilo/summary.csv) |
| **O1b** | Table 1 sector max half-width (17 rows) | `9.33e-15 … 3.84e-11` (tol. `±10%`) | 17/17 within **`±0.4%`** | **✔** | [comparacion_1hilo.md](logs/comparacion_1hilo.md), [summary.csv](logs/resultados_1hilo/summary.csv) |
| **O1c** | Table 1 global/sector ratio (17 rows) | `3.20–3.72` ($L=4$) … `8.93–9.10` ($L=12$) (tol. `±0.1`) | 16/17 identical to 2 dec.; `j1j2 L=10`: `7.91` vs. `7.90` (`Δ=+0.01`) | **✔** | [comparacion_1hilo.md](logs/comparacion_1hilo.md) |
| **O2** | §4.1 containment (both paths) & tests | 17/17 `all_contained=True`; tests pass | **17/17 `True/True`**; **`3/3` test files PASS** (`test_certify_eig.py`, `test_models.py`, `test_reproducibility.py`) | **✔** | [comparacion_1hilo.md](logs/comparacion_1hilo.md), [run_full_4hilos_interrumpida.log](logs/run_full_4hilos_interrumpida.log) |
| **O3a** | Table 2 speedup at $L = 12$ (1 BLAS thread) | `133.5 / 130.7 / 107.6 / 103.5×` (OBC/PBC/J1J2/2D 4×3) | **`96.4 / 104.6 / 84.1 / 99.2×`** (1-thread env override on loaded host) | **≈** | [comparacion_1hilo.md](logs/comparacion_1hilo.md) |
| **O3b** | Table 2 global `eigh` wall time at $L = 12$ | `≈ 56 s` | `147.17–170.11 s` (1 thread, host load `8–25`) | **—** | [comparacion_1hilo.md](logs/comparacion_1hilo.md) |
| **O3c** | Table 2 speedup at $L = 12$ (8 default threads, loaded host) | `130.7×` (1D PBC) | `18.6×` / `24.9×` (2 reps in [speedup_hilos_defecto.log](logs/speedup_hilos_defecto.log)) | **—** | [speedup_hilos_defecto.log](logs/speedup_hilos_defecto.log) |

## Paper vs. Code Differences & Upstream Bugs Found
1. **`--threads N` and `--full` auto-throttle have no effect**: `run.py` imports `symveig.cli`, which triggers `symveig/__init__.py` → `certify_eig` → `import numpy` *before* `cli.py` writes `OPENBLAS_NUM_THREADS`. OpenBLAS therefore reads the environment before `cli.py` sets it (we observed `--threads 1` spawning 8 OpenBLAS threads; see [run_full_threads1_ignorado_interrumpida.log](logs/run_full_threads1_ignorado_interrumpida.log)). Setting `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` in the shell environment before launching Python works around this without touching `src/`. Half-widths and containment are unaffected.
2. **Editorial errata**: The caption of Figure 4 says `L = 10`, whereas the plotted figure title and sector dimension labels (`d = 924`) correspond to `L = 12` (the code plots the largest available `L`). In addition, `docs/reproducibility.md` differs in the 3rd significant digit from Table 1 in 2 rows (e.g., OBC `L = 6` sector `6.26e-14` vs. `6.31e-14`); our numbers match the paper's Table 1 (`6.31e-14`).

## Required Fixes
None (`git diff` empty in upstream `src/`; environment-variable workaround only).

## Limitations
- Timings in O3 were measured on a heavily loaded shared host (load `8–25` across 8 logical CPUs) and with 1 BLAS thread rather than the paper's unloaded default configuration.
- Containment (`_check_all_contained`) compares returned enclosures against standard `eigh` reference eigenvalues computed in the same script, matching the paper's stated validation protocol rather than an independent arbitrary-precision eigensolver.

## Compute Cost
- Local CPU only (`~44 min` wall-clock on 2026-12-07; complete 1-thread run took `731 s`), **`0` Colab compute units**. Peak local folder size `258 MB` (`.venv` `253 MB` cleaned afterwards).
