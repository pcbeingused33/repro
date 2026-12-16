# Reproduction Objectives — Dendritic Nanotubes / Shrinkage in Continual Learning (`arXiv:2610.14258`)

- **Paper**: *Do Artificial Neural Networks Need Dendritic Nanotubes? Two Reasons for Shrinking Importance Estimates in Continual Learning* — Saurav K. Aryal (`arXiv:2610.14258`, 2026)
- **Official repository**: `https://github.com/Saurav-K-Aryal/Do-Artificial-Neural-Networks-Need-Dendritic-Nanotubes-` @ `2ffeb53fc6e5919c7cf8ce63cf6c7a6836cf9771`
- **Pre-registration date**: 2026-12-16 (committed and pushed before executing any repository code)
- **Target environment**: Isolated Colab `NVIDIA Tesla T4` (`15 GB` VRAM, CUDA, PyTorch, FP32) running the unmodified official scripts (`shrink_nbias.py`, `shrink_cl_final.py`, `dnt_poc.py`). Original paper environment: Apple M5 MacBook Pro (MPS backend, PyTorch 2.14, Python 3.14).

## Explicit Exclusions
- **Study 2 (`dnt_poc2.py`)**: excluded from initial scope because it accounted for most of the paper's ~17 h runtime (10 seeds × 3 $\lambda$ values × 14 arms). May be added as a secondary check if time/budget permit after O1–O3.
- **Note on Study 4 `CIFAR-100 superclass EWC`**: marked `[pending rerun]` in arXiv v1 Table 4 due to a float32 overflow bug subsequently fixed in the repository (`commit 2ffeb53`). We run the fixed code and report both the published Table 4 cells and independent verification of the rerun cells.

## Objectives & Tolerances

### O1 — Study 4 (Table 4, flagship claim: variance in EWC vs. bias in MAS, 10 seeds)
Run unmodified `python shrink_nbias.py --benches pmnist` and `python shrink_nbias.py --benches cifar` (10 seeds, $n \in \{10, 50, 200, 1000\}$, 20-task P-MNIST / 5-task CIFAR-100 superclass):
- **P-MNIST, EWC (variance effect)**:
  - $\beta=0.25$ gain over `none` at $n=10$: published **`+19.60 ± 0.87 pp`** (tol. `±2.5 pp`); at $n=50$: **`+6.16 ± 0.87 pp`** (tol. `±2.0 pp`); at $n=200$: **`+0.12 ± 0.37 pp`** (tol. `±1.5 pp`); at $n=1000$: **`−0.37 ± 0.28 pp`** (tol. `±1.5 pp`); slope per decade: **`−9.99 ± 0.42 pp/dec`** (tol. `±1.5 pp/dec`, Holm $p < 0.05$).
  - $\beta=0.5$ at $n=1000$: published **`−2.41 ± 0.30 pp`** (tol. `±1.5 pp`, negative and Holm $p < 0.05$); slope **`−10.30 ± 0.46 pp/dec`** (tol. `±1.5 pp/dec`).
  - Unshrunk arm (`ACC, none`) trend with $\log_{10} n$: published **`+10.74 ± 0.45 pp/dec`** (`61.7% → 83.2%`, tol. `±1.5 pp/dec`).
- **P-MNIST, MAS (bias effect)**:
  - $\beta=0.25$ gain at $n=1000$: published **`+1.06 ± 0.18 pp`** (tol. `±1.0 pp`, positive and Holm $p < 0.05$); flat slope **`−0.33 ± 0.17 pp/dec`** (tol. `±1.0 pp/dec`, non-significant after Holm).
  - $\beta=0.25$ gain at $n=10$: published **`+2.06 ± 0.36 pp`** (tol. `±1.5 pp`).
- **CIFAR-100 superclass, MAS**:
  - No detectable $\beta=0.25$ effect at any $n$ (published `−0.24, −0.29, −0.21, +0.28 pp`; all within `±1.5 pp` of published and `ACC, none ≈ 35.3%`, tol. `±2.0 pp`).
- **CIFAR-100 superclass, EWC** *(independent verification of fixed rerun)*: record gains, slope, and finiteness of empirical Bayes weights / absence of non-finite divergence.

### O2 — Study 3 (Table 3, 5-seed screen on P-MNIST and Split CIFAR-100)
Run unmodified `python shrink_cl_final.py --benches pmnist` and `python shrink_cl_final.py --benches cifar` (5 seeds, 9 cells):
- On **P-MNIST**, $\beta=0.25$ improves `SI` (`+1.24 ± 0.30 pp`, tol. `±1.5 pp`) and `MAS` (`+1.92 ± 0.34 pp`, tol. `±1.5 pp`), while `EWC Adam` (`+0.47`), `EWC-unit` (`−0.20`), and `EWC SGD` (`−0.29`) remain within `±1.5 pp` of published.
- On **Split CIFAR-100**, $\beta=0.25$ reduces mean accuracy in all 4 cells (`EWC Adam −2.31`, `SI Adam −0.79`, `MAS Adam −2.31`, `EWC SGD −1.65 pp`; negative sign in all 4 cells and magnitudes within `±1.5 pp`).

### O3 — Study 1 (Table 1, 20-task P-MNIST, 10 seeds)
Run unmodified `python dnt_poc.py --out results_night --seeds 10 --tasks 20 --extra_lifetimes 25 50 500 1000 2000` and `--summarize`:
- Non-consolidated arms (`MLP`, `Wider MLP`, `Lateral links with pruning`): ACC ~`32–35%` (tol. `±2.5 pp` vs. `32.58 / 35.06 / 32.34%`).
- Random links ($L=200$) improve over `Tag only` at all 3 $\lambda \in \{0.003, 0.01, 0.03\}$ (published `+2.57 / +2.04 / +2.35 pp`; tol. `±1.5 pp` on absolute ACC and positive gain `> +1.0 pp` at all 3 $\lambda$), while co-activity links stay within `< 1.0 pp` of `Tag only`.
- Lifetime sweep at $\lambda=0.01$: random links peak at short lifetimes ($L=25$, `81.03%`) and decline monotonically toward $L=2000$ (`79.48%`, tol. `±1.5 pp`).

## Verdict Criteria
- **R3** if O1 reproduces the Table 4 gains, slopes, and variance (EWC) vs. bias (MAS) dissociation within pre-registered tolerances (and executed O2/O3 checks are consistent).
- **R3 partial** if O1 is only partially completed or only O2/O3 meet tolerance.
- **R4 pending double review** if under unmodified official code and settings the O1 variance (EWC) or bias (MAS) effects fail to hold.
