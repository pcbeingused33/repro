#!/usr/bin/env python3
"""CPU reproduction for Artificial Hivemind (arXiv:2510.22954, NeurIPS 2025 Best Paper).

Stage 1 (--stage prefetch, run with caja --red): downloads official HF datasets
(`liweijiang/infinite-chats-human-absolute`, `infinite-chats-human-pairwise`,
`infinite-chats-eval`, `infinite-chats-taxonomy`) and `gpt2` tokenizer+model into /cache.

Stage 2 (--stage run, run offline with caja --hilos 2): reproduces O1 (dataset counts),
O2 (exact Shannon entropy & P_disagree using upstream formula), and O3 (LM perplexity vs
human score Spearman/Pearson correlation across full, similar-quality Tukey subsets, and
high-disagreement entropy subsets).
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

LOGS = Path("/logs")
LOGS.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = LOGS / "hivemind_cpu_summary.json"

DATASETS = [
    "liweijiang/infinite-chats-human-absolute",
    "liweijiang/infinite-chats-human-pairwise",
    "liweijiang/infinite-chats-eval",
    "liweijiang/infinite-chats-taxonomy",
]
LM_ID = "gpt2"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prefetch():
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for ds_id in DATASETS:
        t0 = time.time()
        try:
            ds = load_dataset(ds_id)
            splits = {k: len(v) for k, v in ds.items()}
            log(f"Prefetched {ds_id}: {splits} in {time.time()-t0:.1f}s")
        except Exception as e:
            log(f"WARN {ds_id}: {e}")
    t0 = time.time()
    AutoTokenizer.from_pretrained(LM_ID)
    AutoModelForCausalLM.from_pretrained(LM_ID)
    log(f"Prefetched {LM_ID} in {time.time()-t0:.1f}s")


def shannon_entropy(annotations, possible_labels):
    """Exact formula from src/src/human_annotations/main_analysis_human_data_abs.py."""
    counts = Counter(annotations)
    total = len(annotations)
    if total == 0:
        return 0.0
    ent = 0.0
    for lbl in possible_labels:
        c = counts.get(lbl, 0)
        if c == 0:
            continue
        p = c / total
        ent -= p * math.log2(p)
    return ent


def run_eval():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import torch
    from scipy.stats import pearsonr, spearmanr
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    ds_abs = load_dataset("liweijiang/infinite-chats-human-absolute", split="train")
    ds_pair = load_dataset("liweijiang/infinite-chats-human-pairwise", split="train")
    ds_eval = load_dataset("liweijiang/infinite-chats-eval", split="train")
    try:
        ds_tax = load_dataset("liweijiang/infinite-chats-taxonomy", split="train")
        n_tax = len(ds_tax)
    except Exception:
        n_tax = None

    # --- O1: Dataset counts ---
    abs_queries = set(ds_abs["user_query"])
    abs_label_lens = [len(x) for x in ds_abs["human_labels"]]
    pair_queries = set(ds_pair["user_query"])
    pair_label_lens = [len(x) for x in ds_pair["human_labels"]]

    o1 = {
        "abs_rows": len(ds_abs),
        "abs_unique_queries": len(abs_queries),
        "abs_total_labels": int(sum(abs_label_lens)),
        "abs_labels_per_item_min_max": [int(min(abs_label_lens)), int(max(abs_label_lens))],
        "pair_rows": len(ds_pair),
        "pair_unique_queries": len(pair_queries),
        "pair_total_labels": int(sum(pair_label_lens)),
        "pair_labels_per_item_min_max": [int(min(pair_label_lens)), int(max(pair_label_lens))],
        "eval_queries": len(ds_eval),
        "taxonomy_rows": n_tax,
        "paper_ref": {
            "abs_rows": 750, "abs_queries": 50, "abs_total_labels": 18750,
            "pair_rows": 500, "pair_queries": 50, "pair_total_labels": 12500,
            "eval_queries": 100,
        },
    }
    log(f"O1 counts: abs={o1['abs_rows']} rows ({o1['abs_total_labels']} labels), "
        f"pair={o1['pair_rows']} rows ({o1['pair_total_labels']} labels), eval={o1['eval_queries']}")

    # --- O2: Shannon entropy & pairwise disagreement ---
    abs_entropies = []
    abs_means = []
    abs_stds = []
    for row in ds_abs:
        lbls = [int(v) for v in row["human_labels"]]
        abs_entropies.append(shannon_entropy(lbls, [1, 2, 3, 4, 5]))
        abs_means.append(float(np.mean(lbls)))
        abs_stds.append(float(np.std(lbls)))

    pair_entropies = []
    pair_disagrees = []
    pair_tie_fracs = []
    pair_means = []
    for row in ds_pair:
        lbls = [int(v) for v in row["human_labels"]]
        pair_entropies.append(shannon_entropy(lbls, [-2, -1, 0, 1, 2]))
        c1 = sum(1 for v in lbls if v > 0)
        c2 = sum(1 for v in lbls if v < 0)
        ctie = sum(1 for v in lbls if v == 0)
        p_dis = 1.0 - (max(c1, c2) + 0.5 * ctie) / max(len(lbls), 1)
        pair_disagrees.append(float(p_dis))
        pair_tie_fracs.append(float(ctie) / max(len(lbls), 1))
        pair_means.append(float(np.mean(lbls)))

    def summarize(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "median": round(float(np.median(a)), 4),
            "p10": round(float(np.percentile(a, 10)), 4),
            "p25": round(float(np.percentile(a, 25)), 4),
            "p75": round(float(np.percentile(a, 75)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
        }

    max_ent = math.log2(5)
    o2 = {
        "max_possible_entropy_bits": round(max_ent, 4),
        "abs_entropy_bits": summarize(abs_entropies),
        "abs_frac_entropy_gt_1_5": round(float(np.mean(np.array(abs_entropies) > 1.5)), 4),
        "abs_frac_entropy_gt_1_0": round(float(np.mean(np.array(abs_entropies) > 1.0)), 4),
        "abs_rating_mean": summarize(abs_means),
        "abs_within_item_std": summarize(abs_stds),
        "pair_entropy_bits": summarize(pair_entropies),
        "pair_frac_entropy_gt_1_5": round(float(np.mean(np.array(pair_entropies) > 1.5)), 4),
        "pair_frac_entropy_gt_1_0": round(float(np.mean(np.array(pair_entropies) > 1.0)), 4),
        "pair_p_disagree": summarize(pair_disagrees),
        "pair_tie_fraction": summarize(pair_tie_fracs),
    }
    log(f"O2 abs entropy: mean={o2['abs_entropy_bits']['mean']:.3f} bits "
        f"(median={o2['abs_entropy_bits']['median']:.3f}, >1.5 bits: {o2['abs_frac_entropy_gt_1_5']*100:.1f}%)")
    log(f"O2 pair entropy: mean={o2['pair_entropy_bits']['mean']:.3f} bits "
        f"(median={o2['pair_entropy_bits']['median']:.3f}, >1.5 bits: {o2['pair_frac_entropy_gt_1_5']*100:.1f}%), "
        f"P_disagree mean={o2['pair_p_disagree']['mean']:.3f}")

    # --- O3: Open LM perplexity calibration across full, Tukey similar-quality & high-disagreement subsets ---
    log(f"O3: Computing {LM_ID} conversation perplexity on {len(ds_abs)} absolute items (CPU, 2 threads) ...")
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(LM_ID)
    model = AutoModelForCausalLM.from_pretrained(LM_ID).eval()
    neg_ppls = []
    t_lm = time.time()
    with torch.inference_mode():
        for i, row in enumerate(ds_abs):
            text = f"User: {row['user_query']}\nAssistant: {row['response']}"
            ids = tok(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
            if ids.shape[1] < 2:
                neg_ppls.append(0.0)
            else:
                out = model(ids, labels=ids)
                ppl = float(torch.exp(out.loss).clamp(max=1e4).item())
                neg_ppls.append(-ppl)
            if (i + 1) % 150 == 0 or (i + 1) == len(ds_abs):
                log(f"  O3 LM PPL {i+1}/{len(ds_abs)} ({time.time()-t_lm:.1f}s)")

    h_arr = np.asarray(abs_means, dtype=float)
    m_arr = np.asarray(neg_ppls, dtype=float)
    e_arr = np.asarray(abs_entropies, dtype=float)

    def corr_stats(mask):
        idx = np.where(mask)[0]
        if len(idx) < 5:
            return {"n": int(len(idx)), "spearman": None, "pearson": None}
        sp = spearmanr(h_arr[idx], m_arr[idx])
        pe = pearsonr(h_arr[idx], m_arr[idx])
        return {
            "n": int(len(idx)),
            "spearman": round(float(sp.statistic), 4),
            "spearman_p": round(float(sp.pvalue), 5),
            "pearson": round(float(pe.statistic), 4),
            "pearson_p": round(float(pe.pvalue), 5),
        }

    # Full set
    full_corr = corr_stats(np.ones(len(h_arr), dtype=bool))

    # Tukey fences per query (or global) as in Section 4.3
    q1, q3 = np.percentile(h_arr, [25, 75])
    iqr = q3 - q1
    tukey_results = {}
    for k in (3.0, 2.5, 2.0, 1.5, 1.0, 0.5):
        lo, hi = q1 - k * iqr, q3 + k * iqr
        tukey_results[f"k={k}"] = corr_stats((h_arr >= lo) & (h_arr <= hi))

    # High-disagreement subsets: top p% highest entropy (as in Section 4.3: 100%, 50%, 30%, 20%, 16%, 10%)
    disagree_results = {}
    order = np.argsort(e_arr)[::-1]
    for pct in (100, 75, 50, 30, 20, 16, 10):
        n_keep = max(10, int(round(len(e_arr) * pct / 100.0)))
        mask = np.zeros(len(e_arr), dtype=bool)
        mask[order[:n_keep]] = True
        disagree_results[f"top_{pct}pct"] = corr_stats(mask)

    o3 = {
        "lm_model": LM_ID,
        "full": full_corr,
        "tukey_similar_quality": tukey_results,
        "high_disagreement_entropy": disagree_results,
    }
    log(f"O3 full: spearman={full_corr['spearman']} pearson={full_corr['pearson']}")
    log(f"O3 Tukey k=0.5: {tukey_results['k=0.5']} | High-disagree top 16%: {disagree_results['top_16pct']}")

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "o1_dataset_counts": o1,
        "o2_human_heterogeneity": o2,
        "o3_lm_calibration": o3,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    log("ALL ARTIFICIAL HIVEMIND CPU CHECKS FINISHED!")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["prefetch", "run"], required=True)
    args = p.parse_args()
    if args.stage == "prefetch":
        prefetch()
    else:
        run_eval()


if __name__ == "__main__":
    main()
