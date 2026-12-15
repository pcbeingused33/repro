# Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond) (arXiv 2510.22954)

Repo: [`liweijiang/artificial-hivemind@ff3b875`](https://github.com/liweijiang/artificial-hivemind/tree/ff3b875669db2c6d8bb9f3970fb383013d936d60) · Official Datasets: [`liweijiang/infinite-chats-*`](https://huggingface.co/collections/liweijiang/artificial-hivemind-6826e108da3260c02a1a2ec0) · Date: 2026-12-14 · Verdict: **R2** *(corrected from initial R3)* · Authors notified: [liweijiang/artificial-hivemind#4](https://github.com/liweijiang/artificial-hivemind/issues/4)

## Paper Claims
*Artificial Hivemind* (Liwei Jiang et al., AI2 / University of Washington, NeurIPS 2025 Best Paper Award — Datasets & Benchmarks Track) introduces **INFINITY-CHAT** (`26,070` open-ended queries + `INFINITY-CHAT100` + dense human ratings) and reports:
1. **Dense human-annotation scale** (Sections 2 & 4.1): `750` absolute `(Query, Response)` pairs × `25` raters = `18,750` labels (1–5 scale) and `500` pairwise `(Query, R1, R2)` triplets × `25` raters = `12,500` labels across `50` prompts.
2. **High human preference heterogeneity** (Figs. 7 & 9): open-ended queries yield Shannon entropy distributions skewed toward the upper end (maximum $\log_2 5 = 2.322$ bits).
3. **Model–human calibration drop on similar-quality and high-disagreement subsets** (Section 4.3, Figs. 10–11): Spearman/Pearson correlation between model scores (LM perplexity, reward models, LM judges) and mean human ratings decreases when filtering to similar-quality responses (Tukey fences $k \in [3.0, 0.5]$) or highest-entropy/disagreement items.

## What We Ran
- **Environment**: Local CPU (`AMD Ryzen 5 7600`, `2` threads, **0 Colab units**, offline during computation). Python `3.12.16`, NumPy `2.5.5`, SciPy `1.18.1`, PyTorch `2.15.0`, Transformers `5.27.1`, Datasets `5.2.0`.
- **Official datasets verified**: `liweijiang/infinite-chats-human-absolute`, `liweijiang/infinite-chats-human-pairwise`, `liweijiang/infinite-chats-eval`, `liweijiang/infinite-chats-taxonomy`.
- **Script**: [`scripts/run_hivemind_cpu.py`](scripts/run_hivemind_cpu.py) (`--stage prefetch` followed by offline `--stage run`).
- **Protocol**:
  - **O1**: exact row, unique-query, and per-item label count audit.
  - **O2**: exact `shannon_entropy` formula from `src/src/human_annotations/main_analysis_human_data_abs.py` (`log2`, 5 classes) and $P_{\text{disagree}} = 1 - \frac{\max(C_1, C_2) + 0.5 C_{\text{tie}}}{C_{\text{total}}}$ (Section 4.3, p. 9).
  - **O3**: independent open-LM negative conversation perplexity (`gpt2`, 124M on CPU) over all `750` absolute pairs, evaluated via Spearman & Pearson correlation on the full set, across 6 Tukey fences ($k = 3.0 \to 0.5$), and across shrinking top-entropy subsets (`top 100% → 10%`).
- **Wall-clock**: `6 min 03 s` (`333.2 s` offline evaluation; `328.1 s` for 750 `gpt2` passes on 2 CPU threads).

## Results
Global verdict is **R2** (corrected from initial R3): all four public `INFINITY-CHAT` Hugging Face datasets load and verify (`750` absolute pairs, `500` pairwise triplets, `100` eval queries exact; individual rater totals differ slightly from nominal `25×` at `18,570` vs. `18,750`, `12,530` vs. `12,500`, and `26,066` vs. `26,070` taxonomy rows), and O2/O3 confirm high human entropy and `gpt2` calibration drop qualitatively (`≈`). Because Figs. 7 & 9 lack printed scalar summary tables, O3 used `gpt2` (124M) rather than the paper's unreleased `data/adhoc_save/` model scores, and the 70-model homogeneity embeddings (Figs. 3–4) are not released in the repository, this reproduction is **R2**.

| Claim | Published | Obtained (official HF datasets, CPU) | Verdict |
| --- | --- | --- | --- |
| **O1a — `human-absolute` scale** | `750` pairs (`50` queries), `18,750` nominal labels (`25`/item) | `750` pairs (`50` queries), `18,570` labels (`23–26`/item, `−0.96%`) | **≈** |
| **O1b — `human-pairwise` scale** | `500` triplets (`50` queries), `12,500` nominal labels (`25`/item) | `500` triplets (`50` queries), `12,530` labels (`25–26`/item, `+0.24%`) | **≈** |
| **O1c — `eval` & `taxonomy`** | `100` eval queries; `26,070` open-ended queries | `100` eval queries (exact); `26,066` rows in `taxonomy` (`−0.015%`) | **≈** |
| **O2a — Absolute entropy (Fig. 9)** | Histogram skewed toward high entropy (max `2.322` bits; no printed scalar) | Mean `1.6939` bits (median `1.6973`, `72.9% > 1.5` bits, `98.0% > 1.0`, within-item std `0.9184`) | **≈** |
| **O2b — Pairwise entropy & disagreement (Fig. 7)** | Histogram skewed toward high entropy (no printed scalar) | Mean `1.9490` bits (median `2.0129`, `92.4% > 1.5` bits), mean $P_{\text{disagree}}$ `0.3532` (p90 `0.4800`/0.5) | **≈** |
| **O3a — LM calibration on similar-quality (Fig. 10a, Tukey $k$)** | Correlation drops on similar-quality subsets (paper models unreleased) | `gpt2` neg-PPL: full `ρ=0.3114 / r=0.3423` (`n=750`) → `k=1.5`: `0.2941 / 0.3193` → `k=0.5`: `0.2188 / 0.2446` (`n=598`, `−29.7%`) | **≈** |
| **O3b — LM calibration on high-disagreement (Fig. 10b, entropy)** | Correlation drops on high-disagreement items (paper models unreleased) | `top 100%`: `ρ=0.3114` (`p=0.0`) → `top 50%`: `0.2330` → `top 30%`: `0.1033` (`p=0.122`) → `top 16%`: `0.1600` (`p=0.081`, `−48.6%`) | **≈** |
| **Figs. 3–4 — 70-model homogeneity heatmaps** | Intra-/inter-model cosine similarity across 70+ models | Precomputed `data/adhoc_save/` embeddings not released in repo | **—** |

Full structured metrics are archived in [`logs/hivemind_cpu_summary.json`](logs/hivemind_cpu_summary.json).

## Paper vs. Code Differences
1. **Precomputed `data/adhoc_save/` omitted from GitHub**: upstream analysis scripts read local JSONL files under `data/adhoc_save/` that are not committed to GitHub. Human annotations are publicly released on Hugging Face (`liweijiang/infinite-chats-*`), but the 70+-model response/embedding dumps (Figs. 3–4) and precomputed reward-model/LM-judge scores are not publicly bundled.
2. **Minor label-count audit differences**: the paper reports nominal totals `25 × 750 = 18,750` and `25 × 500 = 12,500`, whereas the published parquet files have `23–26` raters per item (`18,570` absolute + `12,530` pairwise = `31,100` labels; `26,066` taxonomy rows vs. `26,070`).

## Fixes Required
None in upstream `src/`. Our standalone [`scripts/run_hivemind_cpu.py`](scripts/run_hivemind_cpu.py) loads the official Hugging Face datasets directly and implements the upstream `shannon_entropy`, $P_{\text{disagree}}$, Tukey fence, and entropy-quantile protocols.

## Limitations
- Intra-/inter-model homogeneity heatmaps across 70+ models (Figs. 3–4) and 8B–70B reward models were not re-generated; O3 was checked with `gpt2` (124M) on CPU.

## Cost
- **Wall-clock**: `6 min 03 s` offline on local CPU (`2` threads) + `1 min 44 s` setup/prefetch.
- **Colab compute**: **`0` units**.
- **Peak local disk**: `5.7 GB` during venv execution, cleaned to `~20 MB` after removing `.venv` and `tmp/`.
