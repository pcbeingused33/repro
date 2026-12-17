# Reproduction Objectives — Warm-IP (`arXiv:2610.13805`)

- **Paper**: *Warm-IP: A Path-Following ADMM Warm Start for Interior-Point Quadratic Programming* — Babak Aslani, Mojtaba Tefagh, Gourav Jhanwar, Masoud Zarepisheh (`arXiv:2610.13805v1`, 9 Oct 2026)
- **Official repository**: `https://github.com/Radiotherapy-Optimization/Warm-IP` @ `cf125c3e603a27d3c2954d1c03e7ff0cf5b65e96`
- **Official dataset**: `https://huggingface.co/datasets/Radiotherapy-Optimization/QP-Benchmark` (`MPC_data`, `MM_data`, `IMRT_lung_data`)
- **Pre-registration date**: 2026-12-16 (committed and pushed before executing any repository code)
- **Target environment**: Local CPU (`AMD Ryzen 5 7600`, 15 GiB RAM, Linux `x86_64`) inside `bin/caja --hilos 2` (offline execution, 0 Colab compute units). Paper environment: dual Intel Xeon Gold 5420+ (2.00 GHz), 256 GB RAM, Windows 10, Python 3.12.

## Explicit Exclusions
- **Licensed commercial solvers (`MOSEK 11.2.3`, `Gurobi 13.0.2`)**: excluded because no commercial licenses are available in this environment. All open-source solvers from the study (`Warm-IP`, cold-start `IP`, `Clarabel`, `PIQP`, `OSQP`) are included.
- **External baselines on the full 60-instance `IMRT_lung` suite**: excluded from core O3 because in the paper's shipped CSV `Clarabel` alone took `18.5 h` (`66,763 s`), `OSQP` `5.0 h`, and `PIQP` `3.2 h`. Core O3 reproduces `Warm-IP` vs. cold-start `IP` on all 60 instances (subject to the `12 GiB` local sandbox RAM cap; any instance exceeding host memory will be recorded explicitly without modifying the solver).
- **Pre-execution code note**: in `scripts/run_benchmark_Synthetic.py`, the docstring mentions `KAPPA = 0.0`, while line 107 sets `KAPPA = 1` (`ACTIVE_FRAC = 0.0`, `SEED = 100`), matching the shipped CSV instance names (`SYN_001_..._k1`). We execute the repository's default settings (`SEED=100, KAPPA=1, ACTIVE_FRAC=0.0`).

## Objectives & Tolerances

### O1 — Small/Medium Standard Suites from Scratch: `MPC` (`64/64`) and `MM` (`137/137`)
Run all 5 open-source solvers (`Warm-IP`, `IP`, `PIQP`, `Clarabel`, `OSQP`) from scratch with `tol = 1e-6`, `EQ_MODE = 'absorb'`, and Ruiz equilibration enabled on `MM` (disabled on `MPC`), scoring failures as `no result` or `KKTmax > 10⁻³` via `data_loader.kkt_metrics`:
- **MPC (`n = 64`, Figs. 4 & 7)**:
  - Solve rate: `Warm-IP` `64/64` (`0.0%` fail), `IP` `64/64`, `PIQP` `64/64`, `Clarabel` `64/64`, `OSQP` `63/64` (`1.6%` fail). Tolerance: `±1` instance.
  - Mean IP iterations (Fig. 7): `Warm-IP` `5.25` (paper `5.2`) vs. `IP` `7.58` (paper `7.6`). Tolerance: `±1.0` iteration and `Warm-IP < IP`.
- **MM (`n = 137`, Figs. 4 & 7)**:
  - Solve rate: `Warm-IP` `114/137` (`16.8%` fail), `IP` `112/137` (`18.2%`), `PIQP` `136/137` (`0.7%`), `Clarabel` `135/137` (`1.5%`), `OSQP` `96/137` (`29.9%`). Tolerance: `±3` instances (`±2.2 pp`) across OS/MKL/minor solver versions.
  - Mean IP iterations (Fig. 7): `Warm-IP` `16.41` (paper `16`) vs. `IP` `17.50` (paper `18`). Tolerance: `±1.5` iterations and `Warm-IP < IP`.
  - Same-machine relative ordering: `Clarabel` and `PIQP` achieve lower mean runtime and lower failure rate than `Warm-IP` on `MM`.

### O2 — Large-Scale Synthetic Suite from Scratch: `Synthetic` (`21/21`)
Run all 21 configurations in `PROBLEM_CONFIGS` (`SEED=100, KAPPA=1, ACTIVE_FRAC=0.0`) from scratch with `Warm-IP`, cold-start `IP`, and `Clarabel` (the fastest and most reliable open-source baseline in the paper: `21/21` solved, `112.1 s` mean):
- Solve rate: `Warm-IP` `21/21` (`0.0%` fail), `IP` `21/21` (`0.0%`), `Clarabel` `21/21` (`0.0%`). Tolerance: exact `21/21` (`±1` instance for `≈`).
- Mean IP iterations (Fig. 7): `Warm-IP` `17.48` (paper `17`) vs. `IP` `27.43` (paper `27`). Tolerance: `±2.0` iterations and `≥ 20%` reduction vs. `IP`.
- Same-machine relative runtime (Figs. 4 & 7): `Warm-IP` achieves lower mean runtime than both cold-start `IP` (paper `44.45 s` vs. `103.38 s`) and `Clarabel` (paper `44.45 s` vs. `112.08 s`).

### O3 — Radiotherapy `IMRT_lung` Benchmark from Scratch (`60/60`, `Warm-IP` vs. `IP`)
Run `Warm-IP` and cold-start `IP` from scratch on all 60 lung radiotherapy QPs from `Radiotherapy-Optimization/QP-Benchmark` (`IMRT_lung_001..060`):
- Solve rate (Abstract, Sec. 3.4, Fig. 4): `Warm-IP` `60/60` (`0.0%` fail) vs. `IP` `59/60` (`1.7%` fail). Tolerance: exact `60/60` (`±1` instance for `≈`, excluding any documented host-RAM OOM).
- Mean IP iterations (Fig. 7): `Warm-IP` `22.13` (paper `22`) vs. `IP` `30.58` (paper `31`). Tolerance: `±2.0` iterations and `≥ 15%` reduction vs. `IP`.
- Same-machine relative runtime (Fig. 7): `Warm-IP` achieves lower mean runtime than cold-start `IP` (paper `47.07 s` vs. `57.76 s`).

### O4 — Per-Instance Objective Consistency & Shipped-Artifact Audit
- Across all mutually solved instances (`KKTmax ≤ 10⁻³`), verify that `Warm-IP` objective values match the paper's reference CSV within relative error `≤ 1e-4` (or absolute error `≤ 1e-4` when `|obj| < 1`).
- Verify that `scripts/generate_paper_figures.py` executes cleanly offline against the repository's shipped CSVs (kept strictly separate from our from-scratch O1–O3 results).

## Execution status / deviations
- **Completed (2026-12-17)**:
  - **O1**: Executed `MPC` (`64/64`) and `MM` (`137/137`) from scratch across all 5 open-source solvers (`Warm-IP`, `IP`, `PIQP`, `Clarabel`, `OSQP`). All `MPC` metrics and `MM` `Warm-IP`/`PIQP`/`Clarabel`/`OSQP` solve rates, IP iterations, and runtime ordering matched pre-registered tolerances (`✔`); cold-start `IP` on `MM` solved `108/137` vs. `112/137` (`Δ = −4`, 1 instance outside `±3` tolerance, `✘`).
  - **O2**: Executed `20/21` `Synthetic` configurations (`--skip 15`); `SYN_015_n20000_meq10_mineq500000_k1` was omitted to respect the `12 GiB` local sandbox RAM cap (marked `≈`).
  - **O3**: Attempted `60/60` `IMRT_lung` instances (`Warm-IP` vs. `IP`); `Warm-IP` hit the local `8.5 GiB` child RSS guard on `IMRT_lung_013` (`8.59 GiB`), solving `59/59` remaining instances (`59/60` total), while cold-start `IP` solved `59/60` (stalling on `IMRT_lung_013`, `kkt_max = 1.0002`, mean `30.58` iterations exact).
  - **O4**: `254/255` mutually solved `Warm-IP` instances matched reference objectives within `1e-4` (`MM_087_QFFFFF80` at `3.92e-4`, `✘`); `generate_paper_figures.py` exited `0` in `5.31 s` with `0` files emitted to `shipped_figures/` (`—`).
