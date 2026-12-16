# Objectives — arXiv:2609.26840 (Positive weight Hermite and Legendre quadrature rules / Quadriceps.jl)

*(Translated verbatim from local `objetivos.md` written on 2026-12-07 before execution; published retroactively on 2026-12-15, prior to our 2026-12-14 git pre-registration workflow.)*

The paper does not train a model: it publishes cubature rules (nodes + weights) whose properties are listed in Table 1 (Gauss–Hermite, $\mathcal{N}(0, I_d)$) and Table 2 (Legendre, uniform on $[0, 1]^d$). The repository `Quadriceps.jl` distributes these rules (`data/rules.bin` in Float64, `rules128.bin`, `rules80.bin` at 80 decimal digits) and provides `Quadriceps.exactness_error`. Everything can be verified on CPU in minutes without external datasets.

Tables transcribed from the PDF: `logs/tablas_articulo.tsv` (`57` GH cells + `85` Le cells = `142` cells).

## O1 — Node count $N$ (Tables 1 and 2, column $N$; 142 cells), positivity, and interiority
- **Claim**: For each `(family, d, p)` there is an $N$-node rule with all weights $> 0$, and for Legendre all nodes strictly inside $(0, 1)^d$ (§1, §A.5).
- **Check**: `ghpos/lepos(d; p)` → `size(X, 1)`, `minimum(w) > 0`, and `0 < X < 1` (Le).
- **Tolerance**: Exact ($N$ is an integer).

## O2 — `rel.err` of the 80-digit rules (column `rel.err` of Tables 1–2)
- **Claim**: Maximum relative monomial error of each 80-digit rule file (e.g., GH $d=2, p=7$: `1.2e-69`), with global bounds $\le 9.3 \times 10^{-69}$ (GH) and $\le 7.2 \times 10^{-70}$ (Le) (§A.5, p. 12).
- **Check**: `ghpos(BigFloat, d; p)` / `lepos(BigFloat, d; p)` (serving `data/rules80.bin`) evaluated with `exactness_error` in 512-bit `BigFloat` across all cells that fit within budget (cost $\propto N \times \text{\# monomials}$).
- **Tolerance**: Same value to 2 significant digits (factor $\le 1.5$) cell by cell; global bounds without exception.

## O3 — Error of Float64-rounded rules (§A.5 p. 12 and table footnotes)
- **Claim**: *"Except for the trivial $p = 1$ cases, its error lies between $10^{-17}$ and $1.1 \times 10^{-15}$ for the Gaussian weight and between $10^{-18}$ and $4 \times 10^{-17}$ for the uniform weight"*, evaluated in sufficiently wide arithmetic (Table 1 footnote: *"at most $1.1 \times 10^{-15}$"*; Table 2 footnote: *"at most $3.7 \times 10^{-17}$"*).
- **Check**: Float64 rules from `data/rules.bin` promoted to 128-bit `BigFloat` and evaluated with `exactness_error`.
- **Tolerance**: The stated bounds ($\le 1.1 \times 10^{-15}$ for GH, $\le 4 \times 10^{-17}$ for Le).

---

## Execution status / deviations
- **All 142/142 cells** were evaluated for O1, O2 (split across `06_o2.tsv`, `06_o2b.tsv`, `06_o2c.tsv`, `06_o2d.tsv` by cost), and O3 (`05_o3.tsv`), plus `Pkg.test()` (`2,352/2,352` passed).
- **Post-preprint repo update (`bd2d53e`, 2026-11-14 vs. arXiv v1 2026-09-22)**: 6 of the 142 cells in `Quadriceps.jl` were updated after the v1 PDF to newer rules with *fewer* nodes (`GH d2p31`, `d2p33`, `d5p17`, `d5p19`, `d5p21`; `Le d5p15`). Those 6 cells cannot be compared against the v1 PDF rules (`—`).
- **O2 arithmetic precision floor**: Evaluating in 512-bit `BigFloat` produced strictly smaller errors (`7–230×` lower) than Table 2 on 4 unchanged Legendre cells (`d2p9`, `d2p17`, `d2p21`, `d5p19`), outside the pre-registered `≤ 1.5×` two-sided ratio tolerance (verified via `logs/07_suelo256.tsv` showing a `~1e-77` precision floor at 256 bits).
