#!/usr/bin/env python3
"""Offline CPU verification for KM-ARL and KM-ADD (arXiv:2605.18798, ICML 2026).

Runs unmodified upstream functions from /work (metrics.py, statistic_tools.py, save_dataset_Gauss.py)
and writes all structured results to /logs/kmarl_summary.json.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

sys.path.insert(0, "/work")
from metrics import calc_naive_ADD, calc_naive_ARL
from save_dataset_Gauss import generate_gaussian_LLRs
from statistic_tools import (
    LLRs_to_CLLRs,
    calc_KME,
    calc_KME_ADD,
    calc_all_logGSRstatistics_v2,
    first_flip,
)

LOGS = Path("/logs")
LOGS.mkdir(parents=True, exist_ok=True)
OUT = LOGS / "kmarl_summary.json"

THRESH_ARL = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.2, 4.5, 4.6, 4.8, 5.0, 5.5]
THRESH_ADD = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def audit_wisdm_table2() -> dict:
    """O1: Verify all 9 Table 2 (p. 37) statistics on bundled WISDM_labeled_common.pkl."""
    pkl_path = Path("/work/dataset/WISDM_labeled_common.pkl")
    with pkl_path.open("rb") as f:
        data = pickle.load(f)
    keys = list(data.keys())
    seqs = data["feature_sequences"]
    cps = data["changepoints"]
    durs = data["durations"]

    n_seq = len(seqs)
    lengths = [len(s) for s in seqs]
    n_frames = int(sum(lengths))
    # Count positive labels: if 'labels' present use it directly; else derive from changepoints
    if "labels" in data:
        labels_list = data["labels"]
        pos_frames = int(sum(int(np.sum(np.asarray(l) > 0)) for l in labels_list))
        n_all_pos = int(sum(1 for l in labels_list if np.all(np.asarray(l) > 0)))
        n_all_neg = int(sum(1 for l in labels_list if np.all(np.asarray(l) == 0)))
        n_mixed = n_seq - n_all_pos - n_all_neg
    else:
        # changepoint == 0 => 100% positive; changepoint == inf or >= dur => 0% positive; 0 < cp < dur => mixed
        n_all_pos, n_all_neg, n_mixed, pos_frames = 0, 0, 0, 0
        for cp, L in zip(cps, lengths):
            if cp == 0:
                n_all_pos += 1
                pos_frames += L
            elif math.isinf(float(cp)) or cp >= L:
                n_all_neg += 1
            else:
                n_mixed += 1
                pos_frames += int(L - int(cp))

    pos_ratio = round(pos_frames / n_frames, 4)
    mean_len = round(float(np.mean(lengths)), 2)
    min_len = int(min(lengths))
    max_len = int(max(lengths))

    pub = {
        "n_sequences": 83,
        "n_frames": 5435,
        "n_100pct_pos": 37,
        "n_0pct_pos": 17,
        "n_mixed": 29,
        "positive_frame_ratio": 0.741,
        "mean_length": 65.5,
        "min_length": 1,
        "max_length": 565,
    }
    got = {
        "n_sequences": n_seq,
        "n_frames": n_frames,
        "n_100pct_pos": n_all_pos,
        "n_0pct_pos": n_all_neg,
        "n_mixed": n_mixed,
        "positive_frame_ratio": pos_ratio,
        "mean_length": mean_len,
        "min_length": min_len,
        "max_length": max_len,
    }
    log(f"O1 WISDM keys={keys} got={got}")
    return {"keys": keys, "published": pub, "obtained": got}


def simulate_gsr_batch(n: int, duration: int, cps: torch.Tensor, sigma: float, batch_size: int = 200) -> torch.Tensor:
    """Compute log-GSR statistics [n, duration] using unmodified upstream functions."""
    out = torch.empty((n, duration), dtype=torch.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b = end - start
        cp_b = cps[start:end].clone()
        cp_int = torch.where(torch.isinf(cp_b), torch.full_like(cp_b, duration), cp_b).long()
        llrs = generate_gaussian_LLRs(
            batch_size=b,
            duration=duration,
            changepoint=cp_int,
            mu1=0.0,
            mu2=0.1,
            sigma1=sigma,
            sigma2=sigma,
            flag_output_raw_data=False,
        )
        cllrs = LLRs_to_CLLRs(llrs)
        out[start:end] = calc_all_logGSRstatistics_v2(cllrs, omega=0.0)
    return out


def sim_true_arl(sigma: float, n_gt: int = 2000, seed: int = 42) -> dict:
    """Simulate long-horizon True ARL for all 14 GSR thresholds."""
    torch.manual_seed(seed)
    # Pre-change only (changepoint = duration), length 5000 (>> max ARL ~440)
    dur = 5000
    cps = torch.full((n_gt,), float("inf"))
    # Process in chunks to keep memory modest
    preds_by_thr = {thr: [] for thr in THRESH_ARL}
    chunk = 250
    for start in range(0, n_gt, chunk):
        b = min(chunk, n_gt - start)
        gsr = simulate_gsr_batch(b, dur, cps[start : start + b], sigma=sigma, batch_size=b)
        for thr in THRESH_ARL:
            p = first_flip(gsr, torch.full((b, dur), thr), eps=0.0).numpy()
            preds_by_thr[thr].append(p)
    res = {}
    for thr in THRESH_ARL:
        arr = np.concatenate(preds_by_thr[thr])
        valid = arr[arr >= 0]
        res[str(thr)] = {
            "true_arl": round(float(np.mean(valid)), 2),
            "sem": round(float(np.std(valid, ddof=1) / math.sqrt(len(valid))), 2),
            "hit_rate": round(len(valid) / len(arr), 4),
        }
    return res


def run_fig2_arl(sigma: float, label: str, true_arl: dict, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    """Evaluate Fig. 2(a)-(d) regimes on N=1,000 sequences across 3 seeds."""
    regimes = [
        ("fig2a_T1000_p0.1", 1000, 0.1, 0.0),
        ("fig2b_T1000_p0.9", 1000, 0.9, 0.0),
        ("fig2c_T100_1000_p0.9", 1000, 0.9, 0.9),
        ("fig2d_T30_300_p0.9", 300, 0.9, 0.9),
    ]
    n_seq = 1000
    out = {"sigma": sigma, "variance": round(sigma * sigma, 4), "true_arl": true_arl, "regimes": {}}
    for rname, org_dur, p_cp, max_sub_frac in regimes:
        per_seed = []
        for seed in seeds:
            torch.manual_seed(1000 + seed)
            np.random.seed(1000 + seed)
            dummy_dur = int(1000 / p_cp)
            cps_full = torch.randint(0, dummy_dur, size=[n_seq]).float()
            cps_full = torch.where(cps_full >= 1000, torch.tensor(float("inf")), cps_full)
            gsr_full = simulate_gsr_batch(n_seq, org_dur, cps_full, sigma=sigma, batch_size=250)

            durs = np.array([org_dur - int(max_sub_frac * org_dur * np.random.rand()) for _ in range(n_seq)])
            cps_arr = np.array([
                np.inf if (math.isinf(float(cps_full[i])) or float(cps_full[i]) >= durs[i]) else float(cps_full[i])
                for i in range(n_seq)
            ])

            rows = {}
            errs = {"kme": [], "lb": [], "nai": []}
            mapes = {"kme": [], "lb": [], "nai": []}
            for thr in THRESH_ARL:
                preds = np.empty(n_seq, dtype=np.float64)
                for i in range(n_seq):
                    d_i = int(durs[i])
                    it_stat = gsr_full[i : i + 1, :d_i]
                    preds[i] = first_flip(it_stat, torch.full((1, d_i), thr), eps=0.0).item()

                nai, nai_se, _ = calc_naive_ARL(preds, cps_arr, flag_less_biased=False, flag_verbose=False)
                lb, lb_se, _ = calc_naive_ARL(preds, cps_arr, flag_less_biased=True, flag_verbose=False)
                kme, kme_se, _ = calc_KME(preds, cps_arr, duration=None, duration_array=durs, flag_verbose=False)
                gt = true_arl[str(thr)]["true_arl"]
                rows[str(thr)] = {
                    "gt": gt,
                    "kme": None if np.isnan(kme) else round(float(kme), 2),
                    "lb": None if np.isnan(lb) else round(float(lb), 2),
                    "nai": None if np.isnan(nai) else round(float(nai), 2),
                }
                # Compare within non-extrapolation region (gt <= org_dur)
                if gt <= org_dur:
                    for key, val in (("kme", kme), ("lb", lb), ("nai", nai)):
                        if not np.isnan(val):
                            errs[key].append(abs(float(val) - gt))
                            mapes[key].append(abs(float(val) - gt) / max(gt, 1e-6) * 100.0)

            summary_seed = {
                "seed": seed,
                "mae": {k: round(float(np.mean(v)), 2) if v else None for k, v in errs.items()},
                "mape_pct": {k: round(float(np.mean(v)), 2) if v else None for k, v in mapes.items()},
                "at_thr_5.5": rows["5.5"],
                "at_thr_5.0": rows["5.0"],
            }
            per_seed.append(summary_seed)
            log(f"O2 [{label}] {rname} seed={seed}: MAE={summary_seed['mae']} | thr=5.5 {rows['5.5']}")

        out["regimes"][rname] = {
            "per_seed": per_seed,
            "mean_mae": {
                k: round(float(np.mean([s["mae"][k] for s in per_seed if s["mae"][k] is not None])), 2)
                for k in ("kme", "lb", "nai")
            },
            "mean_mape_pct": {
                k: round(float(np.mean([s["mape_pct"][k] for s in per_seed if s["mape_pct"][k] is not None])), 2)
                for k in ("kme", "lb", "nai")
            },
            "kme_beats_lb_all_seeds": all(s["mae"]["kme"] < s["mae"]["lb"] for s in per_seed),
            "kme_beats_nai_all_seeds": all(s["mae"]["kme"] < s["mae"]["nai"] for s in per_seed),
        }
    return out


def run_fig3_add(sigma: float, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    """O3: Evaluate Fig. 3(a)-(c) ADD on N=10,000 sequences across 3 seeds."""
    # Ground-truth True ADD (changepoint=0, duration=200 >> max ADD ~36)
    torch.manual_seed(42)
    n_gt = 4000
    dur_gt = 250
    gsr_gt = simulate_gsr_batch(n_gt, dur_gt, torch.zeros(n_gt), sigma=sigma, batch_size=500)
    true_add = {}
    for thr in THRESH_ADD:
        p = first_flip(gsr_gt, torch.full((n_gt, dur_gt), thr), eps=0.0).numpy()
        valid = p[p >= 0]
        true_add[str(thr)] = round(float(np.mean(valid)), 2)
    log(f"O3 True ADD (sigma={sigma}): {true_add}")

    regimes = [
        ("fig3a_T100_p0.25", 100, 0.25, 0.0),
        ("fig3b_T100_p0.001", 100, 0.001, 0.0),
        ("fig3c_T10_100_p0.001", 100, 0.001, 0.9),
    ]
    n_seq = 10000
    out = {"sigma": sigma, "true_add": true_add, "regimes": {}}
    for rname, org_dur, p_geo, max_sub_frac in regimes:
        per_seed = []
        for seed in seeds:
            torch.manual_seed(2000 + seed)
            np.random.seed(2000 + seed)
            m = torch.distributions.geometric.Geometric(torch.tensor([p_geo] * n_seq))
            cps_full = m.sample().float()
            cps_full = torch.where(cps_full >= org_dur, torch.tensor(float("inf")), cps_full)
            gsr_full = simulate_gsr_batch(n_seq, org_dur, cps_full, sigma=sigma, batch_size=500)

            durs = np.array([org_dur - int(max_sub_frac * org_dur * np.random.rand()) for _ in range(n_seq)])
            cps_arr = np.array([
                np.inf if (math.isinf(float(cps_full[i])) or float(cps_full[i]) >= durs[i]) else float(cps_full[i])
                for i in range(n_seq)
            ])

            rows = {}
            errs = {"kme": [], "lb": []}
            for thr in THRESH_ADD:
                preds = np.empty(n_seq, dtype=np.float64)
                for i in range(n_seq):
                    d_i = int(durs[i])
                    preds[i] = first_flip(gsr_full[i : i + 1, :d_i], torch.full((1, d_i), thr), eps=0.0).item()
                lb, _, _ = calc_naive_ADD(preds, cps_arr, flag_verbose=False)
                kme, _, _ = calc_KME_ADD(preds, cps_arr, duration=None, duration_array=durs, flag_verbose=False)
                gt = true_add[str(thr)]
                rows[str(thr)] = {
                    "gt": gt,
                    "kme": None if np.isnan(kme) else round(float(kme), 2),
                    "lb": None if np.isnan(lb) else round(float(lb), 2),
                }
                if not np.isnan(kme) and not np.isnan(lb):
                    errs["kme"].append(abs(float(kme) - gt))
                    errs["lb"].append(abs(float(lb) - gt))

            s_rec = {
                "seed": seed,
                "mae": {k: round(float(np.mean(v)), 3) for k, v in errs.items()},
                "at_thr_20": rows["20.0"],
                "at_thr_15": rows["15.0"],
            }
            per_seed.append(s_rec)
            log(f"O3 {rname} seed={seed}: MAE={s_rec['mae']} | thr=20 {rows['20.0']}")

        out["regimes"][rname] = {
            "per_seed": per_seed,
            "mean_mae": {
                k: round(float(np.mean([s["mae"][k] for s in per_seed])), 3)
                for k in ("kme", "lb")
            },
            "kme_beats_lb_all_seeds": all(s["mae"]["kme"] < s["mae"]["lb"] for s in per_seed),
        }
    return out


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    summary = {
        "paper": "2605.18798",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
    }

    log("=== O1: WISDM Table 2 audit ===")
    summary["o1_wisdm_table2"] = audit_wisdm_table2()
    OUT.write_text(json.dumps(summary, indent=2))

    log("=== O2: True ARL & Fig. 2 with code sigma=0.1 (var=0.01) ===")
    gt_code = sim_true_arl(sigma=0.1, n_gt=2000, seed=42)
    log(f"True ARL (sigma=0.1, var=0.01) @ thr=5.5: {gt_code['5.5']}")
    summary["o2_code_sigma_0.1"] = run_fig2_arl(sigma=0.1, label="code_sigma=0.1", true_arl=gt_code)
    OUT.write_text(json.dumps(summary, indent=2))

    log("=== O2-check: True ARL & Fig. 2 with paper text variance=0.1 (sigma=sqrt(0.1)) ===")
    sigma_paper = math.sqrt(0.1)
    gt_paper = sim_true_arl(sigma=sigma_paper, n_gt=2000, seed=42)
    log(f"True ARL (sigma=sqrt(0.1), var=0.1) @ thr=5.5: {gt_paper['5.5']}")
    summary["o2_paper_var_0.1"] = run_fig2_arl(sigma=sigma_paper, label="paper_var=0.1", true_arl=gt_paper, seeds=(0,))
    OUT.write_text(json.dumps(summary, indent=2))

    log("=== O3: Fig. 3 ADD with code sigma=0.1 (var=0.01) ===")
    summary["o3_add_sigma_0.1"] = run_fig3_add(sigma=0.1)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(summary, indent=2))
    log(f"ALL DONE in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
