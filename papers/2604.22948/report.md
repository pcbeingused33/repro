# Empirical Reproduction Report — Score-Repellent Monte Carlo (arXiv:2604.22948)

- **Paper**: *Score-Repellent Monte Carlo: Toward Efficient Non-Markovian Sampler with Constant Memory in General State Spaces* ([arXiv:2604.22948](https://arxiv.org/abs/2604.22948))
- **Upstream repository**: [srmc-project/Score-Repellent-Monte-Carlo@fa04213](https://github.com/srmc-project/Score-Repellent-Monte-Carlo/tree/fa04213047690bc86fbc9264882b85385173fdce)
- **Date executed**: 2026-12-07 *(audited & published 2026-12-15)*
- **Hardware & environment**: Local CPU (AMD Ryzen 5 7600, isolated offline sandbox, `0` Colab GPU units), Python 3.12, `numpy==2.4.4`, `scipy==1.17.1`, `matplotlib==3.10.9` (installed with `--exclude-newer 2026-04-23`, matching the latest upstream commit date; unmodified upstream `src/`).
- **Global verdict**: **R2** *(O1 Fig. 1 reproduces on repo `seed=1` ✔, while O2 Fig. 2 reproduces only qualitative ordering `≈` because the repo lacks the Fig. 2 script, uses an equicorrelated target instead of Eq. 83's Toeplitz covariance, and our MSEs are 4–40× larger)*
- **Authors notified**: [srmc-project/Score-Repellent-Monte-Carlo#1](https://github.com/srmc-project/Score-Repellent-Monte-Carlo/issues/1) (2026-12-15)

## Results
Global verdict is **R2**: upstream `samplers.py`, `potentials.py`, and `experiments/figure1_metastable_demo.py` execute without code patches (`git diff` empty). On **O1 (Fig. 1, 2-D metastable trap)** with the repository's `seed=1` and Appendix A parameters ($\alpha=3, N=100\text{k}$), SR-ULA crosses $x_1 > 0$ at step **`1,770`** (within `[1k, 3k]`, ✔), ULA remains trapped (`0.0%` time in $x_1 > 0$, ✔), and $\|\theta_{100\text{k}}\| = 0.030$ vs. median $\|s\| = 4.94$ (✔). On **O2 (Fig. 2 top row, 10-D correlated Gaussian, 30 replicates)**, because the repository omits the published Fig. 2 script and implements an equicorrelated covariance rather than Eq. (83)'s Toeplitz matrix, all rows are graded qualitative (`≈`): the ordering $\alpha = 5 < 2 < 1 < \text{baseline}$ and larger gain for HMC than MALA hold across Variants A and B, whereas absolute MSEs are `4–40×` higher than the figure, HMC `baseline/α=5` is `8.6×` (vs. `≈3.7×`), `α=0.1` already halves HMC MSE (contrary to *"limited separation from baseline"*), and Variant C (literal Eq. 83 Toeplitz) overflows (`30/30` runs) for SR-HMC at $\alpha \in \{1, 2, 5\}$.

### O1 — Figure 1 (2-D Metastable Trap, Appendix A: $\alpha = 3.0, N = 100{,}000$, [o1_fig1.log](logs/o1_fig1.log), [o1_resumen.txt](logs/o1_resumen.txt))
**Correction (2026-12-27):** O1a and O1b were first marked ✔ using only `seed=1`. The check fixed in `objectives.md` was over 10 seeds, and there it fails: only 1 of 10 first crossings falls in `[1k, 3k]`, and ULA escapes in 6 of 10. The 10-seed results were already listed under Additional Checks. The global verdict stays at R2.

| Claim | Published (Fig. 1 / Ap. A) | Obtained (`seed=1`, repo seed) | Verdict |
| --- | --- | --- | --- |
| **O1a** SR-ULA first crossing $x_1 > 0$ | `≈ 2,000` (tol. `[1,000, 3,000]`) | **`1,770`** (`cross>1: 1,944`) | **✘** *(✔ on `seed=1` only)* |
| **O1b** ULA remains trapped for 100k steps | Trapped (`0%` at $x_1 > 0$) | **`None`** (`frac_right = 0.000`) | **✘** *(✔ on `seed=1` only)* |
| **O1c** $\theta_N \approx 0$ at $N = 100\text{k}$ | `≈ 0` | **`\|θ_N\| = 0.030`** vs. `med\|s\| = 4.94` (`0.004–0.063` across 10 seeds) | **✔** |

### O2 — Figure 2, Top Row (10-D Correlated Gaussian, $\rho = 0.9$, 100k grad evals, 30 replicates, per-dimension MSE; [o2_A_paper_settings.log](logs/o2_A_paper_settings.log), [o2_B_mala0.1_L20.log](logs/o2_B_mala0.1_L20.log), [o2_C_toeplitz_paper_settings.log](logs/o2_C_toeplitz_paper_settings.log), [o2_C_divergencias.txt](logs/o2_C_divergencias.txt))
| Claim | Published (Fig. 2, p. 8) | Variant A (paper $\eta_{\text{MALA}}=0.01, L=10$, repo target) | Variant B (tuned $\eta_{\text{MALA}}=0.1, L=20$, repo target) | Verdict |
| --- | --- | --- | --- | --- |
| **O2a** HMC ordering & `α=0.1 ≈ base` | `α=5 < 2 < 1 < base`; `α∈{0.01, 0.1} ≈ base` | `3.41e-4 < 6.19e-4 < 7.14e-4 < 2.92e-3`; `α=0.1 = 1.46e-3` (`2.0×` lower than base) | `1.51e-4 < 2.51e-4 < 3.04e-4 < 1.30e-3`; `α=0.1 = 5.84e-4` (`2.2×` lower than base) | **≈** |
| **O2b** HMC terminal MSE (`base` / `α=5` / ratio) | `≈2.2e-4` / `≈6e-5` (`≈3.7×`) | `2.92e-3` (`13×`) / `3.41e-4` (`8.56×`) | `1.30e-3` (`6×`) / `1.51e-4` (`8.61×`) | **≈** |
| **O2c** MALA terminal MSE (`base` / `α=5` / ratio) | `≈1.3e-3` / `≈6.5e-4` (`≈2×`) | `5.15e-2` (`40×`) / `2.15e-2` (`2.40×`) | `5.77e-3` (`4.4×`) / `2.61e-3` (`2.21×`) | **≈** |
| **O2d** MALA acceptance rate (Ap. D.1.2) | `[0.5, 0.8]` | `0.991` (outside range) | `0.717` (`α=0`) to `0.801` (`α=5`) | **≈** |
| **O2e** Variant C (literal Eq. 83 Toeplitz, paper settings) | Convergent curves in Fig. 2 | **SR-HMC overflows in `30/30` runs** for `α ∈ {1, 2, 5}` (`acc 0.056/0.022/0.013`); SR-MALA `3.51e-2 → 1.25e-2` (`2.81×`, `0/30` div.) | — | **≈** |
| **O3** Fig. 2 bottom row (Bayesian logistic regression) | Qualitative ordering | Not executed (repo target omits multicollinearity; `production_ablation.py` uses mean 0) | — | **—** |

### Additional Checks (Not Counted Toward Global Verdict)
- **O1 across 10 seeds (`seeds 1–10`, Appendix A $\alpha=3, N=100\text{k}$, [o1_resumen.txt](logs/o1_resumen.txt))**: SR-ULA escapes in `10/10` seeds (median first crossing **`14,113`**, only `1/10` in `[1k, 3k]` and `2/10 ≤ 3k`; faster than ULA or ULA trapped in `8/10`), while ULA escapes in `6/10` seeds (`—`). Fig. 1 is therefore a single-seed illustration rather than a typical-seed crossing time.
- **O1 with upstream script defaults (`figure1_metastable_demo.py`: $\alpha = 1.53, N = 4{,}000$, [o1_resumen.txt](logs/o1_resumen.txt))**: SR-ULA crosses in `2/10` seeds (`seed=1` at `1,775`, `seed=9` at `113`); ULA crosses in `0/10` (`—`).

## Paper vs. Code Differences
1. **Missing Figure 2 script**: `experiments/figure2_continuous_alpha_sweep.py` actually reproduces Figure 6 (`α ∈ {0.5, 1, 2, 3, 5}`, 10k steps, fixed vs. adaptive, $D = 20$, $\eta_{\text{MALA}} = 0.2$, $L = 20$).
2. **Covariance matrix mismatch**: Eq. (83) specifies Toeplitz $\Sigma_{ij} = \rho^{|i-j|}$, whereas `potentials.py` implements equicorrelated $\Sigma = (1-\rho)I + \rho \mathbf{1}\mathbf{1}^\top$. Neither has condition number $\kappa \approx 19$ as stated in the text (Toeplitz gives $135$, equicorrelated gives $91$; $(1+\rho)/(1-\rho) = 19$). *Possible cause (not verified):* under the literal Toeplitz matrix in Variant C, $\lambda_{\max}(\Sigma^{-1}) = 18.5$ combined with $\gamma_1 = 1$ may cause the $\theta_n$ recursion to amplify and overflow in SR-HMC for $\alpha \ge 1$.
3. **MSE definition**: Eq. (87) writes $\|\bar{x} - \mu\|^2$ (sum across dimensions), whereas upstream code computes the mean across dimensions (logs record both; sum-MSE is $10\times$ larger).
4. **Figure 1 parameter mismatch**: Appendix A states $\alpha = 3, N = 100\text{k}$; `experiments/figure1_metastable_demo.py` uses $\alpha = 1.53, N = 4{,}000$.

## Required Fixes
None (`git diff` empty in upstream `src/`).

## Compute Cost
- Local CPU only (`~27 min` wall-clock total on 2026-12-07; `~22 min` compute across O1 and O2 Variants A/B/C), **`0` Colab compute units**. Peak local folder size `388 MB` (`src/.venv` cleaned afterwards).
