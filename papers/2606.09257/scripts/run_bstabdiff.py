"""Reproduce BSTabDiff Table 2 (tuned & default) and Table A3.1 (GO-BS & GO-BS-FC) on ASU HDLSS datasets."""

import argparse
import bz2
import gc
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "/work")

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.simplefilter("ignore")

import numpy as np
import pandas as pd
import psutil
import torch
from scipy.io import loadmat
from sklearn.datasets import load_svmlight_file
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from bstabdiff import BSTabDiff

DATA_DIR = Path("/tmp/datasets")
GLOBAL_SEED = 42
CV_SEED = 0
N_SPLITS = 5
N_REPEATS = 5

FILES = {
    "COL": "colon.mat",
    "LNG": "lung.mat",
    "GLI": "GLI_85.mat",
    "SMK": "SMK_CAN_187.mat",
    "AML": "ALLAML.mat",
    "PRS": "Prostate_GE.mat",
    "ARC": "arcene.mat",
    "TOX": "TOX_171.mat",
}

# Table A16.1 (default no-tuning, no-permutation)
# n_syn: COL uses 200 in BSTabDiff_Colon_default_config.ipynb / SmokeTest; LNG/GLI use len(Xtr) (None).
DEFAULT_M = {
    "COL": 32,
    "LNG": 64,
    "GLI": 128,
    "SMK": 192,
    "AML": 64,
    "PRS": 64,
    "ARC": 64,
    "TOX": 32,
}
DEFAULT_NSYN = {
    "COL": 200,
    "LNG": None,
    "GLI": None,
    "SMK": None,
    "AML": None,
    "PRS": None,
    "ARC": None,
    "TOX": None,
}

# Table A16.2 + exact high-precision values from BSTabDiff_CarbonTracking.ipynb
TUNED_PARAMS = {
    "COL": dict(M=8, prior_type="flow", prior_epochs=300, prior_batch=64, prior_lr=3.2931446587915556e-03, ema_decay=0.9925524818123974, n_syn=64),
    "LNG": dict(M=8, prior_type="diffusion", prior_epochs=1200, prior_batch=128, prior_lr=5.8095129501182766e-05, ema_decay=0.9997542452283767, n_syn=200),
    "GLI": dict(M=8, prior_type="diffusion", prior_epochs=800, prior_batch=32, prior_lr=3.138571708275628e-04, ema_decay=0.9910930012968403, n_syn=64),
    "SMK": dict(M=8, prior_type="diffusion", prior_epochs=1200, prior_batch=32, prior_lr=1.459493893378754e-04, ema_decay=0.9995275220921749, n_syn=256),
    "AML": dict(M=8, prior_type="flow", prior_epochs=1600, prior_batch=32, prior_lr=4.9452480563480705e-03, ema_decay=0.9928183740289842, n_syn=128),
    "PRS": dict(M=16, prior_type="diffusion", prior_epochs=1200, prior_batch=64, prior_lr=2.5615330390421176e-04, ema_decay=0.9982816164147802, n_syn=256),
    "ARC": dict(M=8, prior_type="diffusion", prior_epochs=1200, prior_batch=16, prior_lr=1.6478907059217304e-04, ema_decay=0.998970675192287, n_syn=200),
    "TOX": dict(M=16, prior_type="diffusion", prior_epochs=300, prior_batch=64, prior_lr=5.81932245081814e-04, ema_decay=0.9990556532314717, n_syn=64),
}

# Table A16.3 (GO-BS-only hyperparameters)
GOBS_PARAMS = {
    "COL": dict(gobs_num_clusters=3, gobs_metric="correlation", gobs_bins=24, gobs_top_k=16, gobs_refine_order=False, gobs_direction_select=False, gobs_refine_passes=3, gobs_boundary_refine_passes=5, gobs_boundary_window=16, gobs_lambda_cross=2.3989, gobs_gamma_balance=5.19e-06),
    "GLI": dict(gobs_num_clusters=3, gobs_metric="manhattan", gobs_bins=32, gobs_top_k=32, gobs_refine_order=True, gobs_direction_select=False, gobs_refine_passes=1, gobs_boundary_refine_passes=0, gobs_boundary_window=24, gobs_lambda_cross=2.4373, gobs_gamma_balance=9.27e-06),
    "LNG": dict(gobs_num_clusters=3, gobs_metric="cosine", gobs_bins=32, gobs_top_k=16, gobs_refine_order=True, gobs_direction_select=False, gobs_refine_passes=1, gobs_boundary_refine_passes=5, gobs_boundary_window=16, gobs_lambda_cross=1.1691, gobs_gamma_balance=2.65e-08),
    "PRS": dict(gobs_num_clusters=3, gobs_metric="kl_divergence", gobs_bins=24, gobs_top_k=16, gobs_refine_order=True, gobs_direction_select=True, gobs_refine_passes=0, gobs_boundary_refine_passes=5, gobs_boundary_window=12, gobs_lambda_cross=0.1892, gobs_gamma_balance=3.78e-05),
    "SMK": dict(gobs_num_clusters=7, gobs_metric="correlation", gobs_bins=64, gobs_top_k=64, gobs_refine_order=True, gobs_direction_select=True, gobs_refine_passes=2, gobs_boundary_refine_passes=5, gobs_boundary_window=12, gobs_lambda_cross=0.3032, gobs_gamma_balance=2.68e-07),
    "TOX": dict(gobs_num_clusters=4, gobs_metric="correlation", gobs_bins=48, gobs_top_k=64, gobs_refine_order=False, gobs_direction_select=False, gobs_refine_passes=1, gobs_boundary_refine_passes=3, gobs_boundary_window=16, gobs_lambda_cross=2.3373, gobs_gamma_balance=3.25e-08),
    "AML": dict(gobs_num_clusters=3, gobs_metric="correlation", gobs_bins=16, gobs_top_k=16, gobs_refine_order=False, gobs_direction_select=True, gobs_refine_passes=2, gobs_boundary_refine_passes=8, gobs_boundary_window=8, gobs_lambda_cross=0.1607, gobs_gamma_balance=1.86e-05),
    "ARC": dict(gobs_num_clusters=7, gobs_metric="cosine", gobs_bins=48, gobs_top_k=32, gobs_refine_order=True, gobs_direction_select=False, gobs_refine_passes=2, gobs_boundary_refine_passes=5, gobs_boundary_window=12, gobs_lambda_cross=2.7504, gobs_gamma_balance=7.58e-04),
}

PUBLISHED = {
    "tuned": {
        "COL": (83.21, 9.81), "LNG": (94.48, 4.51), "GLI": (84.94, 7.64), "SMK": (69.39, 6.07),
        "AML": (95.56, 8.31), "PRS": (88.40, 9.71), "ARC": (85.30, 6.05), "TOX": (89.36, 7.14),
    },
    "default": {
        "COL": (83.26, 12.40), "LNG": (95.96, 2.85), "GLI": (82.35, 8.96), "SMK": (72.08, 5.58),
        "AML": (95.30, 7.45), "PRS": (90.76, 9.25), "ARC": (86.50, 6.24), "TOX": (87.70, 6.20),
    },
    "gobs": {
        "COL": (82.87, 9.94, 88.78, 9.61), "GLI": (84.94, 7.64, 89.79, 8.76),
        "LNG": (94.20, 4.26, 99.57, 0.40), "PRS": (84.57, 9.78, 81.57, 9.50),
        "SMK": (69.07, 6.10, 70.53, 7.85), "TOX": (89.35, 6.61, 89.76, 3.39),
        "AML": (85.33, 7.82, 89.88, 9.77), "ARC": (85.30, 5.97, 73.37, 7.46),
    },
    "gobsfc": {
        "COL": (83.21, 10.09, 89.35, 9.17), "GLI": (84.94, 7.64, 89.96, 8.08),
        "LNG": (94.58, 4.28, 99.55, 0.42), "PRS": (83.94, 8.46, 81.70, 8.41),
        "SMK": (69.45, 5.65, 71.28, 7.22), "TOX": (89.11, 7.32, 90.01, 3.30),
        "AML": (88.38, 7.68, 94.69, 6.89), "ARC": (84.70, 6.96, 77.14, 7.03),
    },
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_dataset(name: str, encode_mode: str = "sorted"):
    if name == "COL":
        with bz2.open(DATA_DIR / "colon-cancer.bz2", "rb") as f:
            X, y_raw = load_svmlight_file(f)
        X = X.toarray().astype(np.float32)
        y_raw = np.asarray(y_raw).ravel()
    else:
        d = loadmat(DATA_DIR / FILES[name])
        X = np.asarray(d["X"], dtype=np.float32)
        y_raw = np.asarray(d["Y"]).ravel()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if encode_mode == "sorted":
        _, y = np.unique(y_raw, return_inverse=True)
    else:
        y, _ = pd.factorize(y_raw)
    return X, np.asarray(y, dtype=int)


def make_lr():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(max_iter=10000, class_weight="balanced", solver="lbfgs", n_jobs=None)),
    ])


def evaluate_dataset(name: str, mode: str, device: str, encode_mode: str, n_syn_override: int | None = None):
    X, y = load_dataset(name, encode_mode=encode_mode)
    n_classes = len(np.unique(y))

    if mode == "default":
        cfg = dict(
            M=DEFAULT_M[name],
            prior_type="diffusion",
            prior_epochs=10000,
            prior_batch=128,
            prior_lr=1e-3,
            ema_decay=0.999,
            use_gobs=False,
            use_gobs_fc=False,
        )
        n_syn = DEFAULT_NSYN[name] if n_syn_override is None else n_syn_override
    elif mode == "tuned":
        tp = dict(TUNED_PARAMS[name])
        n_syn = tp.pop("n_syn") if n_syn_override is None else n_syn_override
        cfg = dict(**tp, use_gobs=False, use_gobs_fc=False)
    elif mode in ("gobs", "gobsfc"):
        tp = dict(TUNED_PARAMS[name])
        n_syn = tp.pop("n_syn") if n_syn_override is None else n_syn_override
        gp = dict(GOBS_PARAMS[name])
        cfg = dict(
            **tp,
            **gp,
            use_gobs=True,
            use_gobs_fc=(mode == "gobsfc"),
            gobs_use_cpu_kmeans=(device == "cpu"),
        )
    else:
        raise ValueError(mode)

    set_seed(GLOBAL_SEED)
    rng = check_random_state(CV_SEED)
    rkf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=CV_SEED)

    tstr_acc, tstr_auc, trtr_acc, trtr_auc = [], [], [], []
    nan_fracs = []
    t0 = time.perf_counter()

    print(f"\n=== [{mode.upper()}] {name} | X={X.shape} classes={n_classes} device={device} n_syn={n_syn} ===", flush=True)
    for fold_id, (tr, te) in enumerate(rkf.split(X, y), start=1):
        Xtr, ytr = X[tr], y[tr]
        Xte, yte = X[te], y[te]
        fold_seed = int(rng.randint(0, 2**31 - 1))
        n_syn_fold = len(Xtr) if n_syn is None else int(n_syn)

        model = BSTabDiff(
            feature_specs=None,
            blocks=None,
            permute_features=False,
            device=device,
            random_state=fold_seed,
            verbose_every=0,
            save_dir=None,
            save_name=f"bstabdiff_{name.lower()}_{mode}",
            save_best=True,
            use_ema=True,
            **cfg,
        )
        model.fit(Xtr, ytr)
        X_syn, R_syn, y_syn = model.sample(n_samples=n_syn_fold, return_mask=True)
        nan_fracs.append(float(np.isnan(X_syn).mean()))

        clf_t = make_lr()
        clf_t.fit(X_syn, y_syn)
        proba_t = clf_t.predict_proba(Xte)
        if n_classes == 2:
            pred_t = (proba_t[:, 1] >= 0.5).astype(int)
            auc_t = roc_auc_score(yte, proba_t[:, 1])
        else:
            pred_t = proba_t.argmax(axis=1)
            auc_t = roc_auc_score(yte, proba_t, multi_class="ovr", average="macro")
        tstr_acc.append(accuracy_score(yte, pred_t))
        tstr_auc.append(auc_t)

        clf_r = make_lr()
        clf_r.fit(Xtr, ytr)
        proba_r = clf_r.predict_proba(Xte)
        if n_classes == 2:
            pred_r = (proba_r[:, 1] >= 0.5).astype(int)
            auc_r = roc_auc_score(yte, proba_r[:, 1])
        else:
            pred_r = proba_r.argmax(axis=1)
            auc_r = roc_auc_score(yte, proba_r, multi_class="ovr", average="macro")
        trtr_acc.append(accuracy_score(yte, pred_r))
        trtr_auc.append(auc_r)

        if fold_id in (1, 5, 10, 15, 20, 25):
            dt = time.perf_counter() - t0
            print(
                f"  Fold {fold_id:02d}/25 ({dt:6.1f}s) | TSTR ACC={tstr_acc[-1]:.4f} AUC={tstr_auc[-1]:.4f} | "
                f"TRTR ACC={trtr_acc[-1]:.4f} AUC={trtr_auc[-1]:.4f}",
                flush=True,
            )

        del model, clf_t, clf_r
        gc.collect()

    elapsed = time.perf_counter() - t0
    rss_gib = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    res = {
        "dataset": name,
        "mode": mode,
        "device": device,
        "encode_mode": encode_mode,
        "n_syn": n_syn,
        "tstr_acc_mean": float(np.mean(tstr_acc) * 100),
        "tstr_acc_std": float(np.std(tstr_acc) * 100),
        "tstr_auc_mean": float(np.mean(tstr_auc) * 100),
        "tstr_auc_std": float(np.std(tstr_auc) * 100),
        "trtr_acc_mean": float(np.mean(trtr_acc) * 100),
        "trtr_acc_std": float(np.std(trtr_acc) * 100),
        "trtr_auc_mean": float(np.mean(trtr_auc) * 100),
        "trtr_auc_std": float(np.std(trtr_auc) * 100),
        "nan_frac_mean": float(np.mean(nan_fracs)),
        "elapsed_sec": round(elapsed, 2),
        "rss_gib": round(rss_gib, 3),
    }
    pub = PUBLISHED[mode][name]
    delta_acc = res["tstr_acc_mean"] - pub[0]
    res["pub_acc"] = pub[0]
    res["pub_acc_std"] = pub[1]
    res["delta_acc"] = round(delta_acc, 4)
    if len(pub) == 4:
        res["pub_auc"] = pub[2]
        res["pub_auc_std"] = pub[3]
        res["delta_auc"] = round(res["tstr_auc_mean"] - pub[2], 4)
        print(
            f"--> {name} [{mode}] DONE in {elapsed:.1f}s (RSS {rss_gib:.2f} GiB) | "
            f"TSTR Acc {res['tstr_acc_mean']:.2f}±{res['tstr_acc_std']:.2f} vs {pub[0]:.2f} ({delta_acc:+.2f} pp) | "
            f"TSTR AUC {res['tstr_auc_mean']:.2f}±{res['tstr_auc_std']:.2f} vs {pub[2]:.2f} ({res['delta_auc']:+.2f} pp)",
            flush=True,
        )
    else:
        print(
            f"--> {name} [{mode}] DONE in {elapsed:.1f}s (RSS {rss_gib:.2f} GiB) | "
            f"TSTR Acc {res['tstr_acc_mean']:.2f}±{res['tstr_acc_std']:.2f} vs {pub[0]:.2f} ({delta_acc:+.2f} pp) | "
            f"TSTR AUC {res['tstr_auc_mean']:.2f}±{res['tstr_auc_std']:.2f}",
            flush=True,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["tuned", "default", "gobs", "gobsfc"])
    ap.add_argument("--datasets", nargs="+", default=["COL"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encode-mode", default="sorted", choices=["sorted", "factorize"])
    ap.add_argument("--n-syn", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    results = []
    out_path = Path(args.out)
    for ds in args.datasets:
        r = evaluate_dataset(ds, args.mode, args.device, args.encode_mode, args.n_syn)
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
