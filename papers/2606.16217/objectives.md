# Objectives — arXiv:2606.16217 (symveig)

*(Translated verbatim from local `objetivos.md` written on 2026-12-07 before execution; published retroactively on 2026-12-15, prior to our 2026-12-14 git pre-registration workflow.)*

Everything runs on CPU, is deterministic (no random seeds: the models are fixed Hamiltonians), and is inexpensive: the driver `run.py --full` completes in minutes. Output is written to a separate directory (`--results-dir`) so the frozen upstream `results/` directory is not overwritten.

## O1 — Table 1: Global/sector maximum half-widths and ratio (17 configurations)
- **Source**: Table 1 (p. 10), *"Maximum enclosure half-width for the global and sector paths, and their ratio"*.
- **Examples**: 1D Heisenberg OBC $L = 10$: global `2.68e-11`, sector `3.44e-12`, ratio `7.77`; 2D Heisenberg $4\times 3$ PBC: global `3.49e-10`, sector `3.84e-11`, ratio `9.10`. Text claim: ratio *"$\approx 3.2$ at $L = 4$ to $\approx 9.1$ at $L = 12$"* (abstract: *"factor of 3–9 across $L = 4\text{–}12$"*).
- **Tolerance**: Half-widths within `±10%`, ratio within `±0.1` (the tolerances stated in upstream `docs/reproducibility.md` across machines/BLAS implementations).

## O2 — Containment: 17/17 configurations, both paths
- **Source**: §4.1 (p. 9): *"For every one of the 17 (model, L) configurations tested, and for both the global and the sector paths, every reference eigenvalue ... is contained in some returned enclosure"*.
- **Tolerance**: Exact (`all_contained == True` in `global_t1` and `sector_t1` for all 17 configurations), plus upstream test suite passing.

## O3 — Table 2: Sector vs. global speedup at $L = 12$ ($> 100\times$)
- **Source**: Table 2 (p. 12): speedups `133.5 / 130.7 / 107.6 / 103.5` (abstract: *"up to $130\times$ at $L = 12$"*); global `eigh` $\approx 56\text{ s}$, sector $\approx 0.5\text{ s}$.
- **Tolerance**: Hardware/thread-dependent, so checked for order of magnitude: `≥ 30×` at $L = 12$ for same order (`≥ 100×` for strict match), reporting exact obtained values. Run with the thread count chosen by `--full` (auto-throttle to half of cores), as described in the paper.

---

## Execution status / deviations
- **O1 & O2**: Completed all 17/17 configurations and 3/3 upstream tests without code patches.
- **O3 deviation (upstream `--threads` bug + shared host load)**: Running `python run.py --full` directly did not throttle BLAS threads because `symveig/__init__.py` imports `numpy` before `cli.py` sets `OPENBLAS_NUM_THREADS`, causing heavy oversubscription on our shared host (load `8–25` on 8 CPUs; first run interrupted at 16/17). We therefore ran the complete 17/17 benchmark with explicit `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (`731 s`) and also ran an explicit 8-thread (default) measurement on 1D Heisenberg PBC $L = 12$ (`scripts/medir_speedup.py`). Because of the 1-thread environment override and shared host load, O3 is graded `≈` / `—`.
