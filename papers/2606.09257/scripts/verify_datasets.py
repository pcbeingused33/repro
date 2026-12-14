"""Verify the 8 ASU HDLSS .mat datasets against published TRTR Acc/AUC (Table 2 & Table A3.1)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("/tmp/datasets")

DATASETS = {
    "COL": {"file": "colon.mat", "n": 62, "m": 2000, "trtr_acc": 86.13, "trtr_acc_std": 8.56, "trtr_auc": 87.45, "trtr_auc_std": 10.56},
    "LNG": {"file": "lung.mat", "n": 203, "m": 3312, "trtr_acc": 96.54, "trtr_acc_std": 2.43, "trtr_auc": 99.56, "trtr_auc_std": 0.44},
    "GLI": {"file": "GLI_85.mat", "n": 85, "m": 22283, "trtr_acc": 89.88, "trtr_acc_std": 6.96, "trtr_auc": 93.42, "trtr_auc_std": 7.64},
    "SMK": {"file": "SMK_CAN_187.mat", "n": 187, "m": 19993, "trtr_acc": 72.34, "trtr_acc_std": 7.81, "trtr_auc": 79.13, "trtr_auc_std": 6.09},
    "AML": {"file": "ALLAML.mat", "n": 72, "m": 7129, "trtr_acc": 98.04, "trtr_acc_std": 3.15, "trtr_auc": 99.56, "trtr_auc_std": 0.87},
    "PRS": {"file": "Prostate_GE.mat", "n": 102, "m": 5966, "trtr_acc": 91.76, "trtr_acc_std": 5.34, "trtr_auc": 94.91, "trtr_auc_std": 4.40},
    "ARC": {"file": "arcene.mat", "n": 200, "m": 10000, "trtr_acc": 86.70, "trtr_acc_std": 6.19, "trtr_auc": 91.91, "trtr_auc_std": 4.68},
    "TOX": {"file": "TOX_171.mat", "n": 171, "m": 5748, "trtr_acc": 94.38, "trtr_acc_std": 4.22, "trtr_auc": 99.50, "trtr_auc_std": 0.96},
}


def load_asu_mat(path: Path, encode_mode: str = "sorted"):
    d = loadmat(path)
    X = np.asarray(d["X"], dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y_raw = np.asarray(d["Y"]).ravel()
    if encode_mode == "sorted":
        _, y = np.unique(y_raw, return_inverse=True)
    elif encode_mode == "factorize":
        y, _ = pd.factorize(y_raw)
    else:
        raise ValueError(encode_mode)
    return X, np.asarray(y, dtype=int), np.unique(y_raw).tolist()


def eval_trtr(X, y):
    rkf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    n_classes = len(np.unique(y))
    accs, aucs = [], []
    for tr, te in rkf.split(X, y):
        clf = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(max_iter=10000, class_weight="balanced", solver="lbfgs", n_jobs=None)),
        ])
        clf.fit(X[tr], y[tr])
        proba = clf.predict_proba(X[te])
        if n_classes == 2:
            pred = (proba[:, 1] >= 0.5).astype(int)
            auc = roc_auc_score(y[te], proba[:, 1])
        else:
            pred = proba.argmax(axis=1)
            auc = roc_auc_score(y[te], proba, multi_class="ovr", average="macro")
        accs.append(accuracy_score(y[te], pred))
        aucs.append(auc)
    return (
        float(np.mean(accs) * 100),
        float(np.std(accs) * 100),
        float(np.mean(aucs) * 100),
        float(np.std(aucs) * 100),
    )


def main():
    summary = {}
    print(f"{'Data':4s} {'Shape':14s} {'RawY':16s} {'Mode':9s} {'TRTR Acc (obt vs pub)':28s} {'TRTR AUC (obt vs pub)':28s}")
    print("-" * 108)
    for name, cfg in DATASETS.items():
        path = DATA_DIR / cfg["file"]
        summary[name] = {}
        for mode in ("sorted", "factorize"):
            X, y, raw_u = load_asu_mat(path, encode_mode=mode)
            assert X.shape == (cfg["n"], cfg["m"]), f"{name}: got {X.shape}, expected {(cfg['n'], cfg['m'])}"
            acc_m, acc_s, auc_m, auc_s = eval_trtr(X, y)
            d_acc = acc_m - cfg["trtr_acc"]
            d_auc = auc_m - cfg["trtr_auc"]
            summary[name][mode] = {
                "shape": list(X.shape),
                "raw_classes": raw_u,
                "acc_mean": round(acc_m, 4),
                "acc_std": round(acc_s, 4),
                "auc_mean": round(auc_m, 4),
                "auc_std": round(auc_s, 4),
                "delta_acc": round(d_acc, 4),
                "delta_auc": round(d_auc, 4),
            }
            print(
                f"{name:4s} {str(X.shape):14s} {str(raw_u):16s} {mode:9s} "
                f"{acc_m:5.2f}±{acc_s:4.2f} vs {cfg['trtr_acc']:5.2f} ({d_acc:+5.2f})   "
                f"{auc_m:5.2f}±{auc_s:4.2f} vs {cfg['trtr_auc']:5.2f} ({d_auc:+5.2f})"
            )
    Path("/logs/verify_datasets.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved /logs/verify_datasets.json")


if __name__ == "__main__":
    main()
