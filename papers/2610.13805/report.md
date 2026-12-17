# Warm-IP: A Path-Following ADMM Warm Start for Interior-Point Quadratic Programming (arXiv:2610.13805)

Repo: [Radiotherapy-Optimization/Warm-IP@cf125c3](https://github.com/Radiotherapy-Optimization/Warm-IP/tree/cf125c3e603a27d3c2954d1c03e7ff0cf5b65e96) · Date: 2026-12-17 · Verdict: **R3 partial** *(MPC 64/64, MM Warm-IP/PIQP/Clarabel/OSQP & IP iters ✔; cold-start IP on MM 1 instance outside tolerance ✘; Synthetic 20/21 & IMRT_lung 59/60 due to local RAM cap ≈)*

## What the paper claims
*Warm-IP* (Aslani, Tefagh, Jhanwar, Zarepisheh, `arXiv:2610.13805v1`) introduces a path-following ADMM warm start for convex QP interior-point solvers (`tol = 1e-6`, failure threshold `no result` or `KKTmax > 1e-3`). The paper reports fewer IP iterations and lower runtime than cold-start IP and open-source QP solvers (`Clarabel`, `PIQP`, `OSQP`) across small/medium (`MPC` `64`, `MM` `137`), large synthetic (`Synthetic` `21`), and radiotherapy (`IMRT_lung` `60`, reporting `60/60` solved for `Warm-IP` vs. `59/60` for `IP`) benchmarks.

## What we ran
- **Environment**: Local CPU (`AMD Ryzen 5 7600`, `15 GiB` RAM, Linux `x86_64`) in an offline sandbox (`2` CPU threads, `0` Colab units; paper environment: dual Intel Xeon Gold 5420+, `256 GB` RAM, Windows 10).
- **Resolved package versions** (`Python 3.12`): `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.2`, `mkl==2026.2.2`, `sparse_dot_mkl==0.9.10`, `clarabel==0.11.1`, `piqp==0.8.1`, `osqp==1.1.3`, `matplotlib==3.11.2`, `psutil==7.2.2`.
- **Upstream code**: unmodified (`git diff` empty). Executed via our standalone driver `scripts/run_warmip_repro.py`, which imports the repository benchmark scripts, redirects outputs to `logs/`, supports per-instance resume, and enforces an `8.5 GiB` child RSS guard to prevent host OOM.
- **From-scratch suites executed**:
  - `MPC` (`64/64`, all 5 open-source solvers: `Warm-IP`, `IP`, `PIQP`, `Clarabel`, `OSQP`)
  - `MM` (`137/137`, all 5 open-source solvers with Ruiz equilibration)
  - `Synthetic` (`20/21` with `SEED=100, KAPPA=1, ACTIVE_FRAC=0.0`, 3 solvers: `Warm-IP`, `IP`, `Clarabel`; `SYN_015` `n=20,000, m=500,000` skipped via `--skip 15` due to local `12 GiB` sandbox RAM limit)
  - `IMRT_lung` (`60/60` attempted, `Warm-IP` vs. cold-start `IP`; `Warm-IP` terminated by the local `8.5 GiB` RSS guard on `IMRT_lung_013` at `8.59 GiB`)

## Results
Global verdict **R3 partial**: in **O1 (`MPC` and `MM`)**, `MPC` (`64/64`) reproduces all 5 solver solve rates identically and both mean IP iteration counts (`✔`), and `MM` (`137/137`) reproduces `Warm-IP`, `PIQP`, `Clarabel`, `OSQP`, IP iteration counts, and relative runtime/failure ordering (`✔`), while cold-start `IP` on `MM` falls 1 instance outside the `±3` tolerance (`108/137` vs. `112/137`, `Δ = −4`, `✘`). In **O2 (`Synthetic`)** and **O3 (`IMRT_lung`)**, iteration reductions and relative speedups agree closely (`Warm-IP` `17.55` vs. `IP` `29.00` on `20/21` `Synthetic`, and `22.07` vs. `30.58` on `IMRT_lung`), but both suites are marked `≈` because 1 largest instance in each exceeded local host RAM (`15 GiB` vs. `256 GB` in the paper).

| Claim | Published (paper / CSV) | Obtained (from scratch) | Tolerance | Verdict |
| --- | --- | --- | --- | --- |
| **O1a** `MPC` (`64`) solve rate (`Warm-IP`/`IP`/`PIQP`/`Clarabel`/`OSQP`) | `64 / 64 / 64 / 64 / 63` | `64 / 64 / 64 / 64 / 63` | `±1` inst. | **✔** |
| **O1a** `MPC` mean IP iterations (`Warm-IP` vs. `IP`) | `5.25` vs. `7.58` | `5.25` vs. `7.86` (`−33.2%`) | `±1.0` iter, `W < IP` | **✔** |
| **O1b** `MM` (`137`) solve rate (`Warm-IP`/`PIQP`/`Clarabel`/`OSQP`) | `114 / 136 / 135 / 96` | `113 / 136 / 135 / 96` | `±3` inst. | **✔** |
| **O1b** `MM` (`137`) cold-start `IP` solve rate | `112/137` (`18.2%` fail) | `108/137` (`21.17%` fail, `Δ = −4`) | `±3` inst. | **✘** |
| **O1b** `MM` mean IP iterations (`Warm-IP` vs. `IP`) | `16.41` vs. `17.50` | `16.01` vs. `17.03` | `±1.5` iter, `W < IP` | **✔** |
| **O1b** `MM` runtime & failure ordering (`PIQP`, `Clarabel` < `Warm-IP`) | `PIQP`/`Clarabel` < `Warm-IP` | `0.63 s` / `0.75 s` < `0.82 s` (`0.73%`/`1.46%` < `17.52%`) | relative order | **✔** |
| **O2** `Synthetic` (`20/21`, `SYN_015` skipped for local RAM) solve rate (`W`/`IP`/`Clarabel`) | `21/21` all | `20/20` all (`0.0%` fail) | exact `21/21` (`±1` `≈`) | **≈** |
| **O2** `Synthetic` (`20/21`) mean IP iterations (`Warm-IP` vs. `IP`) | `17.48` vs. `27.43` | `17.55` vs. `29.00` (`−39.5%`) | `±2.0` iter, `≥20%` red. | **≈** *(20/21 subset)* |
| **O2** `Synthetic` (`20/21`) relative mean runtime (`W` < `Clarabel` and `W` < `IP`) | `44.45 s` < `112.08 s` / `103.38 s` | `78.63 s` < `83.03 s` < `290.90 s` | relative order | **≈** *(20/21 subset)* |
| **O3** `IMRT_lung` (`60`) solve rate (`Warm-IP` vs. `IP`) | `60/60` vs. `59/60` | `59/59` excl. local RSS cap (`59/60` total) vs. `59/60` (`IP` stalls on `013`) | `60/60` (`±1` `≈`, excl. OOM) | **≈** |
| **O3** `IMRT_lung` mean IP iterations (`Warm-IP` 59 inst. vs. `IP` 60 inst.) | `22.13` vs. `30.58` | `22.07` vs. `30.58` (`−27.8%`) | `±2.0` iter, `≥15%` red. | **≈** *(`IP` `30.58` exact ✔; `Warm-IP` 59/60)* |
| **O3** `IMRT_lung` mean runtime (`Warm-IP` < `IP`) | `47.07 s` vs. `57.76 s` | `166.92 s` vs. `243.72 s` (`1.46×`) | relative order | **≈** *(59 vs. 60 inst.; loaded host)* |
| **O4** `Warm-IP` objective consistency vs. reference CSV (`≤ 1e-4`) | `≤ 1e-4` on solved | `254/255` (`MPC 64/64`, `Syn 20/20`, `IMRT 59/59`, `MM 111/112`; `MM_087_QFFFFF80` `3.92e-4`) | `≤ 1e-4` all | **✘** *(1/255 MM inst. at `3.92e-4`)* |
| **O4** Offline `generate_paper_figures.py` execution | exit `0` | exit `0` (`5.31 s`), `0` files in `shipped_figures/` | exit `0` | **—** |

## Differences between paper and code
- In `scripts/run_benchmark_Synthetic.py`, the docstring mentions `KAPPA = 0.0`, while line 107 sets `KAPPA = 1`, which matches the shipped CSV instance names (`SYN_001_..._k1`).
- On `MM`, cold-start `IP` solved `108/137` under Linux `mkl==2026.2.2` vs. `112/137` in the paper (`Δ = −4`). Possible cause (not verified): numerical differences in MKL/Pardiso sparse factorization across OS/MKL versions on ill-conditioned Maros–Mészáros QPs.
- In `O4`, `MM_087_QFFFFF80` satisfied `KKTmax = 9.29e-5` (`≤ 1e-3`) with a relative objective difference of `3.92e-4` vs. the shipped CSV (`873,810.98` vs. `873,468.21`).

## Required fixes
None in upstream `src/` (`git diff` empty). Output redirection, resume support, and the `8.5 GiB` local RSS guard live in `scripts/run_warmip_repro.py`.

## Limitations
- Commercial solvers (`MOSEK`, `Gurobi`) were excluded due to licensing.
- Our host has `15 GiB` RAM (`10–12 GiB` sandbox limit, `8.5 GiB` child RSS cap) vs. `256 GB` in the paper; consequently `SYN_015` (`n=20,000, m=500,000`) was skipped and `Warm-IP` was stopped by the local RSS guard on `IMRT_lung_013` (`n=113,946, m=1,171,644`, `8.59 GiB > 8.5 GiB`).
- `IMRT_lung` runs occurred across multiple resumed sessions under varying host CPU load (`1.62–12.63`), so wall-clock seconds are not comparable to the paper's dual Xeon hardware (only same-machine relative ordering).

## Cost
- **Compute**: Local CPU (`2` threads), **`0` Colab units**.
- **Cumulative solver time**: `MPC` `~4 s`, `MM` `~22 min` (`1,335 s`), `Synthetic (20/21)` `~2 h 31 min` (`9,051 s`), `IMRT_lung (60)` `~6 h 48 min` (`24,471 s`: `9,848 s` `Warm-IP` + `14,623 s` `IP`).
- **Peak disk**: `7.8 GiB` prior to cleanup of `src/.venv` and `tmp/`.

## Author notification
- Opened and verified: [Radiotherapy-Optimization/Warm-IP#1](https://github.com/Radiotherapy-Optimization/Warm-IP/issues/1) (2026-12-17).
