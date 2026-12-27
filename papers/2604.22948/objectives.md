# Objectives — arXiv:2604.22948 (Score-Repellent Monte Carlo)

*(Translated verbatim from local `objetivos.md` written on 2026-12-07 before execution; published retroactively on 2026-12-15, prior to our 2026-12-14 git pre-registration workflow.)*

Selected because they are the low-dimensional continuous experiments (2-D and 10-D, pure NumPy, CPU). CIFAR-10 (TF 1.x, pretrained EBM not included) and MNIST/GWG (PyTorch, checkpoint not included, requires training an EBM) are out of scope due to compute cost.

## O1 — Figure 1 / Appendix A (2-D, metastable trap)
2-D mixture: $w = (0.8, 0.2)$, $\mu = (-2, 0), (+2, 0)$, $\sigma = (0.18, 1.0)$. ULA and SR-ULA starting at $X_0 = (-2, 0)$, $\eta = 0.01$, $N = 100{,}000$, $\alpha = 3$, $\gamma_n = 0.1 \cdot (n + 2)^{-0.6}$.
- **Claim (text and Fig. 1 caption)**: ULA *"remains trapped near the narrow high-density mode; its trajectory stays localized even after 100k steps"*; SR-ULA *"By $n \approx 2\text{k}$ ... escapes the metastable basin"*; at $n = 100\text{k}$, $\theta_n \approx 0$.
- **Check**: First step where SR-ULA crosses $x_1 > 0$ (published $\approx 2\text{k}$; tolerance: $[1\text{k}, 3\text{k}]$, the adjacent figure panels) and ULA does not cross in $100\text{k}$ steps; $\|\theta_{100\text{k}}\|$ small relative to typical $\|s\|$. 10 seeds (the repo seed `seed=1`, plus `2–10`).

## O2 — Figure 2, top row (Correlated Gaussian $D = 10$, $\rho = 0.9$, 100k gradient evaluations)
MALA $\eta = 0.01$; HMC $\eta = 0.2$, $L = 10$; $\alpha \in \{0, 0.01, 0.1, 1, 2, 5\}$; 30% burn-in; $X_0 \sim \pi$; $\gamma_n = (n + 1)^{-0.6}$.
Values read from Figure 2 (p. 8, high-resolution render), terminal MSE at 100k gradient evaluations:
- **HMC**: baseline $\approx 2.2 \times 10^{-4}$, $\alpha = 1 \approx 1.4 \times 10^{-4}$, $\alpha = 2 \approx 1.1 \times 10^{-4}$, $\alpha = 5 \approx 6 \times 10^{-5}$ ($\approx 3.7\times$ lower than baseline). Text: *"larger repellence ($\alpha = 2$ or $5$) yields the lowest terminal MSE ... smaller values ($\alpha = 0.01$ or $0.1$) provide only limited separation from baseline"*.
- **MALA**: baseline $\approx 1.3 \times 10^{-3}$, $\alpha = 2 \approx 9 \times 10^{-4}$, $\alpha = 5 \approx 6.5 \times 10^{-4}$ (*"the improvement is modest for MALA"*).
- **Tolerance**: Ordering across $\alpha$ ($\alpha = 5 < \alpha = 2 < \text{baseline} \approx \alpha \in \{0.01, 0.1\}$) and baseline/$\alpha = 5$ ratio within a factor of $2$ of published; absolute values within a factor of $2$ (exact MSE definition — sum vs. per-dimension mean — and replicate count can shift level).
- **Scale**: 30 replicates (matching the repo script) instead of the paper's 100.

## O3 (optional, if time permits) — Figure 2, bottom row (Bayesian logistic regression)
Qualitative only: SR-MALA $\alpha \in \{1, 2\}$ better than baseline and $\alpha = 5$ worse/stuck; SR-HMC $\alpha \approx 1\text{–}2$ better.

---

## Execution status / deviations
- **O1**: Executed across 10 seeds (`1–10`) for both Appendix A settings ($\alpha = 3, N = 100\text{k}$) and the upstream script's actual settings (`experiments/figure1_metastable_demo.py`: $\alpha = 1.53, N = 4{,}000$). Reproduces on repo `seed=1` (✔); 10-seed distribution reported under Additional Checks (`—`).
- **O2**: The upstream repo does not contain a script for the published Figure 2 (`experiments/figure2_continuous_alpha_sweep.py` instead runs Figure 6), and `potentials.py` implements an equicorrelated covariance $\Sigma = (1-\rho)I + \rho \mathbf{1}\mathbf{1}^\top$ rather than Eq. (83)'s Toeplitz $\Sigma_{ij} = \rho^{|i-j|}$. We reconstructed O2 from Appendix D.1 and ran three variants (30 replicates each): **A** (paper hyperparameters + repo equicorrelated target), **B** (`production_ablation.py` tuned $\eta_{\text{MALA}}=0.1, L=20$ + repo target), and **C** (paper hyperparameters + literal Eq. 83 Toeplitz target). Graded `≈` (reconstructed protocol / target mismatch).
- **O3**: Not executed (`—`), as the upstream logistic-regression potential uses $X \sim \mathcal{N}(0, I)$ without the paper's described multicollinearity and `production_ablation.py` evaluates MSE against true mean 0 rather than the posterior mean.
- **Correction (2026-12-27)**: O1a and O1b change from ✔ to ✘, because the check fixed above was over 10 seeds and only `seed=1` meets it.
