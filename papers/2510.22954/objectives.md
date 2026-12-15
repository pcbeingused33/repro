# Reproduction Objectives — Artificial Hivemind (arXiv:2510.22954)

- **Paper**: *Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)* (Liwei Jiang et al., AI2 / University of Washington, **NeurIPS 2025 Best Paper Award — Datasets & Benchmarks Track**)
- **Repository**: `liweijiang/artificial-hivemind` · **Official HF datasets**: `liweijiang/infinite-chats-human-absolute`, `liweijiang/infinite-chats-human-pairwise`, `liweijiang/infinite-chats-eval`, `liweijiang/infinite-chats-taxonomy`
- **Hardware**: Local CPU (`2` threads, 0 Colab units).
- **Date fixed**: 2026-12-14

## Numerical Claims Fixed Before Execution (Sections 2 & 4, Figs. 7, 9, 10, 11)

### O1 — `INFINITY-CHAT` Benchmark Scale & Structure (Sections 2 & 4.1)
- Verify on the official public Hugging Face datasets:
  - `infinite-chats-human-absolute`: `50` prompts × `15` responses = `750` `(Query, Response)` pairs × `25` raters = **`18,750`** human ratings (1–5 scale).
  - `infinite-chats-human-pairwise`: `50` prompts × `10` pairs = `500` `(Query, R1, R2)` triplets × `25` raters = **`12,500`** human ratings (5-level scale).
  - `infinite-chats-eval`: `100` representative open-ended queries (`INFINITY-CHAT100`).

### O2 — High Human Preference Heterogeneity & Shannon Entropy (Figs. 7 & 9)
- Reproduce the exact `shannon_entropy` computation from `src/src/human_annotations/main_analysis_human_data_abs.py` across all `750` absolute items (`[1..5]`, max `log2(5) = 2.322` bits) and all `500` pairwise items (`[-2..+2]`, max `2.322` bits), plus pairwise percentage disagreement $P_{\text{disagree}} = 1 - \frac{\max(C_1, C_2) + 0.5 C_{\text{tie}}}{C_{\text{total}}}$ (Section 4.3, p. 9):
  - Confirm distributions strongly skewed toward high entropy (`> 1.5` bits mean/median) and substantial annotator disagreement across the 25 raters.

### O3 — LM–Human Calibration Drop on Similar-Quality & High-Disagreement Subsets (Section 4.3, Figs. 10–11)
- Following the paper's exact Tukey fence filtering ($k \in \{3.0, 2.5, \dots, 0.5\}$ for similar-quality subsets) and top-entropy subsets (high human disagreement), compute Spearman and Pearson correlations between an open LM's negative conversation perplexity (`gpt2` on CPU) and mean human ratings over all `750` absolute pairs, verifying whether alignment degrades markedly in both subset families.
- *(Scope note: upstream GitHub does not include the precomputed `data/adhoc_save/` JSONL embeddings of the 70+ proprietary models in Figs. 3–4; document this scope explicitly.)*

## Global Verdict Criteria
- **R3** if O1 and O2 match the paper on the official human-judgment datasets and O3 confirms calibration degradation on similar-quality and high-disagreement subsets.
- **R2** if O1/O2 match but unreleased proprietary-model data or weak CPU LM signal prevents confirming O3.
- **R4** if the official human datasets contradict reported counts or exhibit low-entropy consensus.

## Execution status / deviations (added post-execution, 2026-12-14)
- **O1**: Executed on all 4 official HF datasets (`750` absolute pairs, `500` pairwise triplets, `100` eval queries exact; per-item rater counts range `23–26` yielding `18,570` vs. nominal `18,750` and `12,530` vs. nominal `12,500`, and `26,066` taxonomy rows vs. `26,070`).
- **O2**: Executed using the upstream `shannon_entropy` and `P_disagree` formulas; Figs. 7 & 9 in the paper are histograms without a printed scalar mean/median (`≈`).
- **O3**: Executed with `gpt2` (124M) on CPU rather than the paper's unreleased `data/adhoc_save/` reward-model / LM-judge outputs (`≈`).
- **Global verdict**: Downgraded to **R2** under the strict verdict rules (unreleased 70-model embeddings/scores and qualitative O2/O3 comparisons).
