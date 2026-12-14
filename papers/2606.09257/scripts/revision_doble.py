"""Revisión doble independiente (Claude) del R4 de BSTabDiff en ARC y TOX.

Independiente de run_bstabdiff.py: llama a fit_block_subunit_generator directamente, como los
cuadernos de los autores (no al wrapper BSTabDiff), y replica el consumo de `rng` de
eval_5x5_tstr_foldwise_gen (incluidas las extracciones del C2ST) para que las semillas por fold
sean las mismas que tendrían los autores. Guarda métricas por fold y cotas (umbral oráculo).
"""
import json
import sys
import time

sys.path.insert(0, "/work")

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from bstabdiff.bstabdiff_gobs import FeatureSpec, fit_block_subunit_generator

torch.set_num_threads(2)

# Tabla A16.2 (p. 56) con la precisión completa de BSTabDiff_CarbonTracking.ipynb
CFG = {
    "ARC": dict(file="arcene.mat", n_syn=200, max_folds=10,
                p=dict(M=8, prior_type="diffusion", prior_epochs=1200, prior_batch=16,
                       prior_lr=1.6478907059217304e-04, ema_decay=0.998970675192287)),
    "TOX": dict(file="TOX_171.mat", n_syn=64, max_folds=25,
                p=dict(M=16, prior_type="diffusion", prior_epochs=300, prior_batch=64,
                       prior_lr=5.81932245081814e-04, ema_decay=0.9990556532314717)),
}


def lr():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=10000, class_weight="balanced", solver="lbfgs"))])


def oracle_acc(y, s):
    """Máxima accuracy binaria alcanzable con cualquier umbral elegido mirando el test."""
    best = 0.0
    for thr in np.concatenate([[-np.inf], np.unique(s), [np.inf]]):
        best = max(best, accuracy_score(y, (s >= thr).astype(int)))
    return best


def run(name):
    c = CFG[name]
    d = loadmat(f"/tmp/datasets/{c['file']}")
    X = np.nan_to_num(np.asarray(d["X"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.unique(np.asarray(d["Y"]).ravel(), return_inverse=True)[1].astype(int)
    K = len(np.unique(y))
    specs = [FeatureSpec(name=f"f{j}", kind="continuous") for j in range(X.shape[1])]
    rng = check_random_state(0)
    rkf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    rows = []
    t0 = time.perf_counter()
    print(f"=== {name} X={X.shape} clases={np.bincount(y).tolist()} n_syn={c['n_syn']}", flush=True)
    for fold, (tr, te) in enumerate(rkf.split(X, y), 1):
        if fold > c["max_folds"]:
            break
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        fold_seed = int(rng.randint(0, 2**31 - 1))
        gen = fit_block_subunit_generator(
            X=Xtr, feature_specs=specs, y=ytr, blocks=None, permute_features=False, device="cpu",
            seed=fold_seed, verbose_every=0, save_dir=None, save_best=True, use_ema=True,
            use_gobs=False, **c["p"])
        Xs, _, ys = gen.sample(n=c["n_syn"])
        Xs = np.nan_to_num(np.asarray(Xs, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ys = np.asarray(ys).astype(int)
        # mismas extracciones de rng que el C2ST del cuaderno (mantiene la secuencia de semillas)
        n_mix = min(len(Xtr), len(Xs))
        rng.choice(len(Xtr), size=n_mix, replace=False)
        rng.choice(len(Xs), size=n_mix, replace=False)
        rng.permutation(2 * n_mix)

        r = dict(fold=fold, seed=fold_seed, syn_counts=np.bincount(ys, minlength=K).tolist())
        for tag, (Xa, ya) in {"tstr": (Xs, ys), "trtr": (Xtr, ytr)}.items():
            clf = lr().fit(Xa, ya)
            P = clf.predict_proba(Xte)
            if K == 2:
                s = P[:, 1]
                pred = (s >= 0.5).astype(int)
                r[f"{tag}_auc"] = roc_auc_score(yte, s)
                r[f"{tag}_oracle_acc"] = oracle_acc(yte, s)
            else:
                pred = P.argmax(1)
                r[f"{tag}_auc"] = roc_auc_score(yte, P, multi_class="ovr", average="macro", labels=np.arange(K))
            r[f"{tag}_acc"] = accuracy_score(yte, pred)
            r[f"{tag}_bacc"] = balanced_accuracy_score(yte, pred)
        # variante NO descrita en el artículo: escalador ajustado en el train real
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=10000, class_weight="balanced").fit(sc.transform(Xs), ys)
        r["tstr_acc_realscaler"] = accuracy_score(yte, clf.predict(sc.transform(Xte)))
        rows.append(r)
        print(f"  fold {fold:02d} ({time.perf_counter()-t0:5.0f}s) TSTR acc={r['tstr_acc']:.3f} auc={r['tstr_auc']:.3f}"
              f" oracle={r.get('tstr_oracle_acc', float('nan')):.3f} realsc={r['tstr_acc_realscaler']:.3f}"
              f" | TRTR acc={r['trtr_acc']:.3f} auc={r['trtr_auc']:.3f}", flush=True)
    keys = [k for k in rows[0] if k not in ("fold", "seed", "syn_counts")]
    summ = {k: [round(float(np.mean([r[k] for r in rows]) * 100), 2), round(float(np.std([r[k] for r in rows]) * 100), 2)]
            for k in keys}
    print(f"--> {name} ({len(rows)} folds): " + " | ".join(f"{k}={v[0]:.2f}±{v[1]:.2f}" for k, v in summ.items()), flush=True)
    return dict(dataset=name, folds=len(rows), n_syn=c["n_syn"], resumen=summ, por_fold=rows,
                seg=round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    out = []
    for name in sys.argv[1:]:
        out.append(run(name))
        with open("/logs/revision_doble.json", "w") as f:
            json.dump(out, f, indent=1)
