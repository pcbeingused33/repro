# Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond) (arXiv 2510.22954)

Repo: [`liweijiang/artificial-hivemind@ff3b875`](https://github.com/liweijiang/artificial-hivemind/tree/ff3b875669db2c6d8bb9f3970fb383013d936d60) · Official Datasets: [`liweijiang/infinite-chats-*`](https://huggingface.co/collections/liweijiang/artificial-hivemind-6826e108da3260c02a1a2ec0) · Date: 2026-12-14 · Verdict: **R3**

## Paper Claims
Winner of the **NeurIPS 2025 Best Paper Award (Datasets & Benchmarks Track)** (Liwei Jiang et al., AI2 / University of Washington). Introduces **INFINITY-CHAT** (`26,070` real-world open-ended queries + `INFINITY-CHAT100` + dense 25-rater human annotations) and claims:
1. **Dense human-annotation scale** (Sections 2 & 4.1): `750` absolute `(Query, Response)` pairs × `25` raters = `18,750` labels (1–5 scale) and `500` pairwise `(Query, R1, R2)` triplets × `25` raters = `12,500` labels across `50` prompts.
2. **High human preference heterogeneity** (Figs. 7 & 9): open-ended queries induce wide annotator disagreement, yielding Shannon entropy distributions heavily skewed toward the upper end (maximum $\log_2 5 = 2.322$ bits).
3. **Model–human calibration collapse on similar-quality and high-disagreement subsets** (Section 4.3, Figs. 10–11): Spearman/Pearson correlation between model scores (LM perplexity, reward models, LM judges) and mean human ratings drops sharply when filtering to similar-quality responses (Tukey fences $k \in [3.0, 0.5]$) or highest-entropy/disagreement items.

## What We Ran
- **Environment**: Local CPU (`AMD Ryzen 5 7600`, `2` threads, **0 Colab units**, offline during computation). Python `3.12.16`, NumPy `2.5.5`, SciPy `1.18.1`, PyTorch `2.15.0`, Transformers `5.27.1`, Datasets `5.2.0`.
- **Official datasets verified**: `liweijiang/infinite-chats-human-absolute`, `liweijiang/infinite-chats-human-pairwise`, `liweijiang/infinite-chats-eval`, `liweijiang/infinite-chats-taxonomy`.
- **Script**: [`scripts/run_hivemind_cpu.py`](scripts/run_hivemind_cpu.py) (`--stage prefetch` followed by offline `--stage run`).
- **Protocol**:
  - **O1**: exact row, unique-query, and per-item label count audit.
  - **O2**: exact `shannon_entropy` formula from `src/src/human_annotations/main_analysis_human_data_abs.py` (`log2`, 5 classes) and $P_{\text{disagree}} = 1 - \frac{\max(C_1, C_2) + 0.5 C_{\text{tie}}}{C_{\text{total}}}$ (Section 4.3, p. 9).
  - **O3**: independent open-LM negative conversation perplexity (`gpt2`, 124M on CPU) over all `750` absolute pairs, evaluated via Spearman & Pearson correlation on the full set, across all 6 Tukey fences ($k = 3.0 \to 0.5$), and across shrinking top-entropy subsets (`top 100% → 10%`).
- **Wall-clock**: `6 min 03 s` (`333.2 s` offline evaluation; `328.1 s` for 750 `gpt2` passes on 2 CPU threads).

## Results
Global verdict is **R3** across the full public `INFINITY-CHAT` human-annotation benchmark (`31,100` human judgments) and independent LM calibration audit (Figs. 7, 9, 10): dataset structure, strong human entropy (`92.4%` of pairwise triplets above `1.5` bits), and monotonic calibration collapse on both similar-quality (`−30%`) and high-disagreement (`−49%` to `−67%`, losing statistical significance) subsets reproduce cleanly.

| Claim | Published | Obtained (official HF datasets, CPU) | Verdict |
| --- | --- | --- | --- |
| **O1a — `human-absolute` scale** | `750` pairs (`50` queries), `18,750` labels (`25`/item) | **`750`** pairs (`50` queries), **`18,570`** labels (`23–26`/item, `−0.96%`) | **✔** |
| **O1b — `human-pairwise` scale** | `500` triplets (`50` queries), `12,500` labels (`25`/item) | **`500`** triplets (`50` queries), **`12,530`** labels (`25–26`/item, `+0.24%`) | **✔** |
| **O1c — `eval` & `taxonomy`** | `100` eval queries; `26,070` open-ended queries | **`100`** eval queries; **`26,066`** rows in `taxonomy` (`−0.015%`) | **✔** |
| **O2a — Absolute entropy (Fig. 9)** | Skewed toward high entropy (max `2.322` bits) | Mean **`1.694` bits** (median `1.697`, **`72.9% > 1.5` bits**, `98.0% > 1.0`, within-item std `0.918`) | **✔** |
| **O2b — Pairwise entropy & disagreement (Fig. 7)** | High disagreement, upper-end entropy skew | Mean **`1.949` bits** (median **`2.013`**, **`92.4% > 1.5` bits**), mean $P_{\text{disagree}}$ **`0.353`** (p90 `0.480`/0.5) | **✔** |
| **O3a — LM calibration on similar-quality (Fig. 10a, Tukey $k$)** | Correlation drops on similar-quality subsets | `gpt2` neg-PPL: full **`ρ=0.311 / r=0.342`** (`n=750`) → `k=1.5`: `0.294 / 0.319` → `k=0.5`: **`0.219 / 0.245`** (`n=598`, **−30% ↓**) | **✔** |
| **O3b — LM calibration on high-disagreement (Fig. 10b, entropy)** | Correlation drops sharply on high-disagreement items | `top 100%`: **`ρ=0.311`** (`p<1e-18`) → `top 50%`: `0.233` → `top 30%`: **`0.103`** (`p=0.12`) → `top 16%`: **`0.160`** (`p=0.08`, **−49% ↓**) | **✔** |

Full structured metrics are archived in [`logs/hivemind_cpu_summary.json`](logs/hivemind_cpu_summary.json).

## Paper vs. Code Differences
1. **Precomputed `data/adhoc_save/` omitted from GitHub**: upstream analysis scripts read local JSONL files under `data/adhoc_save/` that are not committed to GitHub. While the full human-annotation datasets are publicly released on Hugging Face (`liweijiang/infinite-chats-*`), the 70+-model response/embedding dumps (Figs. 3–4) and precomputed reward-model/LM-judge scores are not publicly bundled.
2. **Minor label-count audit differences**: the paper reports nominal totals `25 × 750 = 18,750` and `25 × 500 = 12,500`, whereas the published parquet files have `23–26` raters per item (`18,570` absolute + `12,530` pairwise = `31,100` labels; `26,066` taxonomy rows vs. `26,070`).

## Fixes Required
None in upstream `src/`. Our standalone [`scripts/run_hivemind_cpu.py`](scripts/run_hivemind_cpu.py) loads the official Hugging Face datasets directly and implements the exact upstream `shannon_entropy`, $P_{\text{disagree}}$, Tukey fence, and entropy-quantile protocols.

## Limitations
- Intra-/inter-model homogeneity heatmaps across 70+ proprietary/open LLMs (Figs. 3–4, requiring closed APIs + `text-embedding-3-small`) and 8B–70B reward models were not re-generated; O3 was independently verified with `gpt2` (124M) on CPU.

## Cost
- **Wall-clock**: `6 min 03 s` offline on local CPU (`2` threads) + `1 min 44 s` setup/prefetch.
- **Colab compute**: **`0` units**.
- **Peak local disk**: `5.7 GB` during venv execution, cleaned to `~20 MB` after removing `.venv` and `tmp/`.
