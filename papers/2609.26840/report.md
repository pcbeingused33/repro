# Empirical Reproduction Report — Positive Weight Hermite and Legendre Quadrature Rules / Quadriceps.jl (arXiv:2609.26840)

- **Paper**: *Positive weight Hermite and Legendre quadrature rules* (Joris Pinkse, [arXiv:2609.26840](https://arxiv.org/abs/2609.26840), v1 2026-09-22)
- **Upstream repository**: [NittanyLion/Quadriceps.jl@bd2d53e](https://github.com/NittanyLion/Quadriceps.jl/tree/bd2d53eb508bea6157eeb623e26bb6befb4eab42) *(2026-11-14, "Data update from the rule bank")*
- **Date executed**: 2026-12-07 *(audited & published 2026-12-15)*
- **Hardware & environment**: Local CPU (AMD Ryzen 5 7600, WSL2, 1 thread/process in isolated offline sandbox, `0` Colab GPU units), Julia `1.10.14` LTS (SHA-256 verified, [01_descarga_julia.log](logs/01_descarga_julia.log)), `FastGaussQuadrature 1.3.0`, `SpecialFunctions 2.9.2`, `StaticArrays 1.9.26`, `Aqua 0.8.19` ([02_instalar.log](logs/02_instalar.log); unmodified upstream `src/`).
- **Global verdict**: **R3 partial** *(136/142 unchanged rules exact `N`, 142/142 positivity & 85/85 interiority, global 80-digit bounds & Float64 bounds ✔; 6/142 cells updated to smaller rules post-v1 and 4 unchanged Le cells fall below factor `1.5` in 512-bit precision)*
- **Authors notified**: [NittanyLion/Quadriceps.jl#1](https://github.com/NittanyLion/Quadriceps.jl/issues/1) (2026-12-15)

## Results
Global verdict is **R3 partial**: all **142/142** rules in `Quadriceps.jl@bd2d53e` satisfy strict weight positivity (`minw = 3.993e-15 > 0`, **✔**), all **85/85** Legendre rules lie strictly inside $(0, 1)^d$ (**✔**), all **136/142** cells whose rule was unchanged since arXiv v1 match the published node count $N$ exactly (**✔**), both global 80-digit error bounds hold (`GH max 9.279e-69 ≤ 9.3e-69`, `Le max 7.176e-70 ≤ 7.2e-70`, **✔**), and both Float64 wide-arithmetic bounds hold across all unchanged $p > 1$ rules (`GH 1.898e-17 … 1.072e-15 ≤ 1.1e-15`; `Le 1.428e-18 … 3.722e-17 ≤ 4e-17`, **✔**). Six cells (`GH d2p31, d2p33, d5p17, d5p19, d5p21`; `Le d5p15`) were improved to fewer nodes in the Nov 14 repo commit after the Sep 22 v1 PDF (`—`, not comparable to v1), and 4 unchanged Legendre cells (`d2p9, d2p17, d2p21, d5p19`) yield errors `7–230×` *smaller* than Table 2 when evaluated in 512-bit `BigFloat` (outside the two-sided factor-1.5 cell tolerance, graded **✘** for O2a; `logs/07_suelo256.tsv` shows a `~1e-77` precision floor at 256 bits).

| Objective | Claim | Published (Tables 1–2, §A.5) | Obtained | Verdict | Log |
| --- | --- | --- | --- | --- | --- |
| **O1a** | Node count $N$ (136 unchanged rules) | Exact integers in Tables 1–2 | **`136/136` exact match** (`6/142` post-v1 updated cells with fewer nodes: `GH d2p31 178→172`, `d2p33 208→194`, `d5p17 3986→3754`, `d5p19 7174→6854`, `d5p21 13199→10757`; `Le d5p15 2500→2480`, marked `—`) | **≈** *(136/136 ✔; 6/142 —)* | [04_o1.tsv](logs/04_o1.tsv), [tablas_articulo.tsv](logs/tablas_articulo.tsv) |
| **O1b** | Positivity ($w > 0$) & Le interiority ($0 < X < 1$) | `142/142` positive; `85/85` Le interior | **`142/142` positive** (`minw = 3.993e-15` at `GH d2p27`); **`85/85` Le interior** | **✔** | [04_o1.tsv](logs/04_o1.tsv) |
| **O2a** | 80-digit `rel.err` cell by cell (factor `≤ 1.5`, 136 unchanged cells) | Column `rel.err` of Tables 1–2 | `132/136` within factor `1.5` (`135/142` incl. 3 updated cells); **`4` unchanged Le cells outside factor `1.5` (strictly smaller at 512 bits)**: `d2p9` `6.000e-81` vs. `1.4e-78`, `d2p17` `7.900e-80` vs. `1.5e-78`, `d2p21` `1.340e-80` vs. `1.4e-78`, `d5p19` `2.031e-79` vs. `1.4e-78` | **✘** | [08_comparacion.txt](logs/08_comparacion.txt), [06_o2.tsv](logs/06_o2.tsv), [07_suelo256.tsv](logs/07_suelo256.tsv) |
| **O2b** | 80-digit global bounds (§A.5, p. 12) | `GH ≤ 9.3e-69`; `Le ≤ 7.2e-70` | **`GH max = 9.279e-69`** (`d3p9`); **`Le max = 7.176e-70`** (`d3p23`) | **✔** | [08_comparacion.txt](logs/08_comparacion.txt) |
| **O3a** | Float64 rules evaluated in 128-bit `BigFloat` — GH ($p > 1$) | `1e-17` to `1.1e-15` (`≤ 1.1e-15`) | **`1.898e-17 … 1.072e-15`** across all `48/48` unchanged GH $p > 1$ cells (`1.186e-15` occurs on the post-v1 updated `d2p33` 194-node rule) | **✔** | [05_o3.tsv](logs/05_o3.tsv), [08_comparacion.txt](logs/08_comparacion.txt) |
| **O3b** | Float64 rules evaluated in 128-bit `BigFloat` — Le ($p > 1$) | `1e-18` to `4e-17` (`≤ 4e-17`; Table 2 footnote: `≤ 3.7e-17`) | **`1.428e-18 … 3.722e-17`** (`d4p3`) across all `81/81` Le $p > 1$ cells (`0` above `4e-17`) | **✔** | [05_o3.tsv](logs/05_o3.tsv), [08_comparacion.txt](logs/08_comparacion.txt) |

### Additional Checks (Not Counted Toward Global Verdict)
- **Package test suite (`Pkg.test()`, [03_tests.log](logs/03_tests.log))**: **`2,352 / 2,352` tests passed** in `1m 16.8s` (`30 s` precompilation) (`—`).
- **256-bit vs. 512-bit precision floor check ([07_suelo256.tsv](logs/07_suelo256.tsv))**: On the 4 Legendre cells below factor 1.5, 256-bit `BigFloat` yields `4.318e-78` (`d2p9`), `1.727e-77` (`d2p17`), `1.727e-77` (`d2p21`), vs. `6.000e-81`–`1.340e-80` at 512 bits. *Possible cause (not verified):* the published Table 2 `rel.err` values around `1.4e-78` may reflect a working precision between 256 and 512 bits in the upstream rule bank.

## Paper vs. Code Differences
1. **Post-v1 rule updates**: Commit `bd2d53e` (2026-11-14) replaces 6 rules from the Sep 22 arXiv v1 preprint with smaller node counts, so the README and arXiv v1 tables now differ on those cells (e.g., README states `GH d=5` has `10,757` nodes vs. `13,199` in Table 1; Fig. 1 shows `N = 208` vs. `194` in the repo). The updated `GH d2p33` (194-node) Float64 rule reaches `1.186e-15` in 128-bit arithmetic (slightly above v1's `1.1e-15` ceiling).
2. **Float64 vs. wide-arithmetic error in README vs. paper**: The README states Float64 GH error is `"below 5.2e-15"` (and `data/index.tsv` reaches `5.4e-15`), which is measured in Float64 arithmetic, whereas the paper's `1.1e-15` ceiling is measured in wider arithmetic. Both numbers are consistent with their respective definitions, though they measure different quantities.

## Required Fixes
None (`git status` clean in upstream `src/`).

## Limitations
- Verifies the published quadrature rules and their exactness errors, not the multi-week cluster search (`PositiveWeightQuadratureSolvers.jl`) that originally discovered them.
- The 6 post-v1 updated rules were not checked against the Sep 2026 Zenodo snapshot (shallow git clone `--depth 1`).
- No `Manifest.toml` is committed in the repo; `FastGaussQuadrature 1.3.0` only affects 1-D rules, whereas O1–O3 verify $d \ge 2$.

## Compute Cost
- Local CPU only (`~42 min` wall-clock on 2026-12-07 across tests, O1, O2, and O3), **`0` Colab compute units**. Peak local paper folder size `61 MB`.
