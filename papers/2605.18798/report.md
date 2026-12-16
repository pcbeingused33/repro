# Empirical Reproduction Report — KM-ARL & KM-ADD (arXiv:2605.18798)

- **Paper**: *Accurate Evaluation of Quickest Changepoint Detectors via Non-parametric Survival Analysis* (Taiki Miyagawa, Akinori F. Ebihara — **ICML 2026**, [arXiv:2605.18798](https://arxiv.org/abs/2605.18798))
- **Upstream repository**: [TaikiMiyagawa/Kaplan-Meier-Average-Run-Length@665f015](https://github.com/TaikiMiyagawa/Kaplan-Meier-Average-Run-Length/tree/665f0152a9d8aa0d1c74b806a88d76c246a9d8f2) (unmodified)
- **Hardware & environment**: Local CPU (AMD Ryzen 5 7600, 2 threads in isolated offline sandbox, `0` Colab units), Python `3.11.18`, `torch==2.6.0+cpu`, `numpy==1.26.4`, `lifelines==0.30.0`, `scikit-learn==1.6.1`.
- **Global verdict**: **R3 partial** *(Table 2 WISDM user-labeled 9/9 exact ✔; Figures 2–3 Gaussian GSR `KM-ARL`/`KM-ADD` qualitative ≈ due to plot-only references and a `variance=0.1` vs. `sigma=0.1` paper–code discrepancy)*
- **Authors notified**: [Kaplan-Meier-Average-Run-Length#1](https://github.com/TaikiMiyagawa/Kaplan-Meier-Average-Run-Length/issues/1) (2026-12-16)

## Results
Auditing the bundled `dataset/WISDM_labeled_common.pkl` (**O1**, Table 2 p. 37) reproduces all **9/9** published statistics within pre-registered tolerance (**✔**): `83` sequences, `5,435` frames, `37` all-positive, `17` all-negative, `29` mixed, `0.7406` positive frame ratio (published `0.741`), `65.48` mean length (`65.5`), min `1`, max `565`. On the Gaussian GSR simulations (**O2** Figure 2 and **O3** Figure 3, unmodified upstream functions across 3 seeds), `KM-ARL` achieves lower MAE/MAPE against simulated True ARL than both `LB-ARL` and `Naive ARL` in all 4 regimes and all 3 seeds (e.g., Fig. 2c irregular length `[100, 1000]`: mean MAE `6.42` vs. `33.81` `LB-ARL` and `36.25` `Naive ARL`; at threshold `5.5`, `KM-ARL = 365.6–381.4` vs. `LB = 193.3–207.6` and `Naive = 190.1–198.3` against `True ARL = 419.48`), and `KM-ADD` achieves lower MAE than `LB-ADD` across all 3 regimes and seeds (Fig. 3c mean MAE `0.929` vs. `1.952`; at threshold `20`, `KM = 35.49–37.05` vs. `LB = 32.67–32.97` against `True ADD = 37.44`). Because Figures 2–3 have plot-only references and Section 5 states `variance=0.1` whereas the code runs `sigma=0.1` (`variance=0.01`), O2/O3 are graded `≈` and the global verdict is **R3 partial**.

### Primary Claims ([kmarl_summary.json](logs/kmarl_summary.json), [verify_kmarl.log](logs/verify_kmarl.log))
| Obj. | Claim | Published | Obtained | Verdict |
| --- | --- | --- | --- | --- |
| **O1** | Table 2 WISDM *user-labeled* (9 metrics, p. 37) | `83` seqs, `5,435` frames, `37/17/29`, ratio `0.741`, mean `65.5`, min `1`, max `565` | `83`, `5,435`, `37/17/29`, `0.7406`, `65.48`, `1`, `565` (`9/9` match) | **✔** |
| **O2a** | Fig. 2(a)–(b) GSR ARL (`T=1000`, `p=0.1`/`0.9`, `σ=0.1`, 3 seeds) | `KM-ARL` closer to True ARL (`~420–440` @ `5.5`) than `LB`/`Naive` | `fig2a` MAE `5.09` vs. `10.44`/`10.96`; `fig2b` MAE `5.32` vs. `15.10`/`25.65` (`True @5.5 = 419.48`, `KM = 365.6–406.0` vs. `LB = 250.0–330.7`, `Nai = 234.4–242.6`, 3/3 seeds) | **≈** |
| **O2b** | Fig. 2(c)–(d) GSR ARL irregular (`T∈[100,1000]` & `[30,300]`, `p=0.9`, `σ=0.1`, 3 seeds) | Fig. 2(c) `@5.5`: `KM ≈ 385` vs. `LB/Nai ≈ 190` | `fig2c` MAE **`6.42`** vs. **`33.81`** (`LB`) / **`36.25`** (`Nai`) (`@5.5`: `KM = 365.6–381.4` vs. `LB = 193.3–207.6`, `Nai = 190.1–198.3`); `fig2d` MAE `15.35` vs. `44.22`/`44.78` (3/3 seeds) | **≈** |
| **O2-alt** | Literal p. 5 text check (`variance=0.1`, `σ=√0.1`, seed 0) | *(p. 5 states `variance equal to 0.1`)* | `True ARL @5.5 = 288.84` (different scale from Fig. 2); `KM` still lowest MAE in 4/4 regimes (`fig2c` `2.49` vs. `14.36`/`16.11`) | **≈** |
| **O3** | Fig. 3(a)–(c) GSR ADD (`N=10,000`, geometric, `σ=0.1`, 3 seeds) | `True ADD @20 ≈ 36–37`; `KM-ADD` lower error than `LB-ADD` | `True ADD @20 = 37.44`; `fig3a` MAE `0.554` vs. `0.557`; `fig3b` `1.018` vs. `1.566`; `fig3c` **`0.929`** vs. **`1.952`** (`@20`: `KM = 35.49–37.05` vs. `LB = 32.67–32.97`, 3/3 seeds) | **≈** |

## Paper–Code Discrepancy, Notes, and Limitations
- **Upstream patches**: None (`git diff` empty).
- **`variance=0.1` vs. `sigma=0.1` discrepancy**: Section 5 (p. 5) describes the Gaussian process as *"preserving the variance equal to 0.1"*, whereas `save_dataset_Gauss.py:261–262` passes `sigma1=0.1, sigma2=0.1` to `generate_gaussian_LLRs`, where `cov1 = (sigma1 ** 2)` (line 62) produces **`variance = 0.01`**. Running both shows that `sigma=0.1` (`variance=0.01`) matches the plotted scales of Figure 2 (`True ARL @5.5 = 419.48`) and Figure 3 (`True ADD @20 = 37.44`), whereas literal `variance=0.1` (`sigma=√0.1`) gives `True ARL @5.5 = 288.84`. `KM-ARL` achieves lower error than `LB-ARL` and `Naive ARL` under both settings.
- **Limitations**: Figures 2–3 provide plotted curves without numeric tables (hence `≈`); the external 51,326-sequence WISDM *machine-labeled* dataset (Figure 1), Poisson processes, and CUSUM ablations were not run.

## Compute Cost
- Local CPU (`2` threads, `0` Colab units): `25 s` install + `3m 48s` (`230.2 s`) execution; `1.1 GB` peak disk (cleaned after completion).
