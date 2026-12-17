#!/usr/bin/env python3
"""Colab L4 driver for scLDM (arXiv:2511.02986, Chan Zuckerberg Initiative).
Runs unmodified experiments/scripts/inference.py at default test_batch_size=128 on L4 (24 GB):
  O3: pytest tests/
  O1: Dentate Gyrus NB & Gauss generation (each run outputs BOTH unconditional and conditional
      in obs['dataset'] per scldm/_utils.py:232-239) -> Table 2 metrics (W2, MMD2 RBF, 1-NN, Prec, Rec)
      in HVG log1p space and HVG PCA-30/PCA-50 (global + per-cluster for conditional).
  O2: Dentate Gyrus NB VAE reconstruction (--config-name inference.yaml) -> Table 1 metrics (MSE, PCC).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

SRC = Path("/content/src")
WORK = Path("/content/work")
ART = WORK / "scldm_artifacts"
OUT = WORK / "scldm_summary.json"

sys.path.insert(0, str(SRC / "src"))
from scldm.evaluations import wasserstein
from scldm.mmd import mix_rbf_mmd2


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_summary(summary: dict) -> None:
    OUT.write_text(json.dumps(summary, indent=2))


def to_dense_f32(x) -> np.ndarray:
    if sp.issparse(x):
        return x.toarray().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def compute_1nn_acc(real_z: np.ndarray, gen_z: np.ndarray) -> float:
    x = np.vstack([real_z, gen_z])
    y = np.concatenate([np.ones(len(real_z), dtype=int), np.zeros(len(gen_z), dtype=int)])
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(x)
    idx = nn.kneighbors(x, return_distance=False)[:, 1]
    return float(np.mean(y[idx] == y))


def compute_prec_rec(real_z: np.ndarray, gen_z: np.ndarray, k: int = 3) -> tuple[float, float]:
    k_eff = min(k, len(real_z) - 1, len(gen_z) - 1)
    if k_eff < 1:
        return float("nan"), float("nan")
    nn_r = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(real_z)
    r_radii = nn_r.kneighbors(real_z, return_distance=True)[0][:, k_eff]
    nn_g = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(gen_z)
    g_radii = nn_g.kneighbors(gen_z, return_distance=True)[0][:, k_eff]
    d_gr = torch.cdist(torch.from_numpy(gen_z), torch.from_numpy(real_z)).numpy()
    prec = float(np.mean(np.any(d_gr <= r_radii[None, :], axis=1)))
    rec = float(np.mean(np.any(d_gr.T <= g_radii[None, :], axis=1)))
    return prec, rec


def metrics_from_matrices(r_mat: np.ndarray, g_mat: np.ndarray, n_pcs: int | None) -> dict:
    n = min(len(r_mat), len(g_mat))
    rng = np.random.default_rng(42)
    r_idx = rng.choice(len(r_mat), n, replace=False) if len(r_mat) > n else np.arange(n)
    g_idx = rng.choice(len(g_mat), n, replace=False) if len(g_mat) > n else np.arange(n)
    rm, gm = r_mat[r_idx], g_mat[g_idx]

    if n_pcs is not None:
        k_pc = min(n_pcs, n - 1, rm.shape[1])
        pca = PCA(n_components=k_pc, random_state=42)
        rz = pca.fit_transform(rm).astype(np.float32)
        gz = pca.transform(gm).astype(np.float32)
    else:
        rz, gz = rm.astype(np.float32), gm.astype(np.float32)

    rt, gt = torch.from_numpy(rz), torch.from_numpy(gz)
    w2 = float(wasserstein(rt, gt, method="emd", power=2))
    sigmas = [0.01, 0.1, 1.0, 10.0, 100.0]
    mmd2_multi = float(mix_rbf_mmd2(rt, gt, sigma_list=sigmas, biased=False).item())
    d_med = float(torch.median(torch.cdist(rt, gt)).item())
    mmd2_med = float(mix_rbf_mmd2(rt, gt, sigma_list=[max(d_med, 1e-3)], biased=False).item())
    nn1 = compute_1nn_acc(rz, gz)
    prec, rec = compute_prec_rec(rz, gz, k=3)
    return {
        "n_cells": int(n),
        "dim": int(rz.shape[1]),
        "W2": round(w2, 4),
        "MMD2_RBF_multi": round(mmd2_multi, 5),
        "MMD2_RBF_med": round(mmd2_med, 5),
        "1-NN": round(nn1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
    }


def eval_pair(real_ad: ad.AnnData, gen_ad: ad.AnnData, hvg_genes: list[str], per_cluster: bool = False) -> dict:
    common = [g for g in hvg_genes if g in real_ad.var_names and g in gen_ad.var_names]
    r_sub = real_ad[:, common].copy()
    g_sub = gen_ad[:, common].copy()
    sc.pp.normalize_total(r_sub, target_sum=1e4)
    sc.pp.log1p(r_sub)
    sc.pp.normalize_total(g_sub, target_sum=1e4)
    sc.pp.log1p(g_sub)
    r_mat = to_dense_f32(r_sub.X)
    g_mat = to_dense_f32(g_sub.X)

    res = {
        "hvg_pca30": metrics_from_matrices(r_mat, g_mat, n_pcs=30),
        "hvg_pca50": metrics_from_matrices(r_mat, g_mat, n_pcs=50),
        "hvg_raw_log1p": metrics_from_matrices(r_mat, g_mat, n_pcs=None),
    }
    if per_cluster and "clusters" in real_ad.obs and "clusters" in gen_ad.obs:
        cl_r = real_ad.obs["clusters"].astype(str).values
        cl_g = gen_ad.obs["clusters"].astype(str).values
        per_cl_pca30 = []
        per_cl_raw = []
        for cl in sorted(set(cl_r) & set(cl_g)):
            mr = r_mat[cl_r == cl]
            mg = g_mat[cl_g == cl]
            if len(mr) >= 10 and len(mg) >= 10:
                per_cl_pca30.append(metrics_from_matrices(mr, mg, n_pcs=min(30, len(mr) - 1)))
                per_cl_raw.append(metrics_from_matrices(mr, mg, n_pcs=None))
        if per_cl_pca30:
            res["per_cluster_mean_pca30"] = {
                "n_clusters": len(per_cl_pca30),
                **{k: round(float(np.mean([d[k] for d in per_cl_pca30])), 4) for k in ("W2", "MMD2_RBF_multi", "MMD2_RBF_med", "1-NN", "Precision", "Recall")},
            }
        if per_cl_raw:
            res["per_cluster_mean_raw_log1p"] = {
                "n_clusters": len(per_cl_raw),
                **{k: round(float(np.mean([d[k] for d in per_cl_raw])), 4) for k in ("W2", "MMD2_RBF_multi", "MMD2_RBF_med", "1-NN", "Precision", "Recall")},
            }
    return res


def run_hydra(tag: str, config_name: str, ckpt: Path, cfg_yaml: Path, out_dir: Path, extra: list[str]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC / "src")
    env["WANDB_MODE"] = "disabled"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable, str(SRC / "experiments/scripts/inference.py"),
        "--config-name", config_name,
        f"paths.base_data_path={ART / 'datasets'}",
        f"paths.base_release_path={ART}",
        f"paths.base_repo_path={SRC}",
        "datamodule.dataset=dentate_gyrus",
        "datamodule.datamodule.num_workers=2",
        "datamodule.datamodule.persistent_workers=false",
        "datamodule.datamodule.prefetch_factor=2",
        "datamodule.datamodule.test_batch_size=64",
        f"datamodule.datamodule.train_adata_path={ART / 'datasets/dentategyrus_train.h5ad'}",
        f"datamodule.datamodule.test_adata_path={ART / 'datasets/dentategyrus_test.h5ad'}",
        f"ckpt_file={ckpt}",
        f"config_file={cfg_yaml}",
        f"inference_path={out_dir}",
        f"hydra.run.dir={WORK / ('hydra_' + tag)}",
        "training.logger={}",
        *extra,
    ]
    log(f"=== Running {tag} ===")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(SRC / "experiments"), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line.rstrip("\n"))
        if len(tail) > 25:
            tail.pop(0)
    rc = proc.wait()
    dt = round(time.time() - t0, 1)
    h5s = sorted(out_dir.glob("*.h5ad"))
    log(f"DONE {tag}: rc={rc} elapsed={dt}s outputs={[p.name for p in h5s]}")
    return {"rc": rc, "elapsed_s": dt, "outputs": [str(p) for p in h5s], "tail": tail[-12:]}


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    summary: dict = {
        "paper": "2511.02986",
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
    }
    save_summary(summary)

    # O3: pytest
    log("=== O3: Running official pytest suite ===")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC / "src")
    t0 = time.time()
    pt = subprocess.run([sys.executable, "-m", "pytest", "-v", str(SRC / "tests")], cwd=str(SRC), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    pt_lines = pt.stdout.strip().splitlines()
    summary["o3_pytest"] = {"rc": pt.returncode, "elapsed_s": round(time.time() - t0, 2), "summary_line": pt_lines[-1] if pt_lines else ""}
    log(f"O3 pytest: rc={pt.returncode} | {summary['o3_pytest']['summary_line']}")
    save_summary(summary)

    # Compute 2,000 HVGs on train
    train_ad = ad.read_h5ad(ART / "datasets/dentategyrus_train.h5ad")
    test_ad = ad.read_h5ad(ART / "datasets/dentategyrus_test.h5ad")
    tmp_hvg = train_ad.copy()
    sc.pp.normalize_total(tmp_hvg, target_sum=1e4)
    sc.pp.log1p(tmp_hvg)
    sc.pp.highly_variable_genes(tmp_hvg, n_top_genes=2000)
    hvg_genes = list(tmp_hvg.var_names[tmp_hvg.var["highly_variable"].values])
    log(f"Dentate Gyrus train={train_ad.shape} test={test_ad.shape} HVGs={len(hvg_genes)}")

    # O1: NB and Gauss (each single pass outputs both generated_unconditional and generated_conditional)
    summary["o1_generation"] = {}
    for model_key, ckpt_name in [("nb", "dentate_gyrus_negative_binomial"), ("gauss", "dentate_gyrus_gaussian")]:
        r = run_hydra(
            f"o1_{model_key}",
            "generation.yaml",
            ART / f"resubmission/{ckpt_name}.ckpt",
            ART / f"resubmission/{ckpt_name}.yaml",
            WORK / f"out_o1_{model_key}",
            ["datamodule.dataset_params.dentate_gyrus.guidance_weight.clusters=1.0"],
        )
        if r["rc"] == 0 and r["outputs"]:
            comb = ad.read_h5ad(r["outputs"][0])
            log(f"  {model_key} combined shape={comb.shape} datasets={comb.obs['dataset'].value_counts().to_dict()}")
            uncond = comb[comb.obs["dataset"] == "generated_unconditional"].copy()
            cond = comb[comb.obs["dataset"] == "generated_conditional"].copy()
            r["uncond_metrics"] = eval_pair(test_ad, uncond, hvg_genes, per_cluster=False)
            r["cond_metrics"] = eval_pair(test_ad, cond, hvg_genes, per_cluster=True)
            log(f"  {model_key} UNCOND raw={r['uncond_metrics']['hvg_raw_log1p']} pca30={r['uncond_metrics']['hvg_pca30']}")
            log(f"  {model_key} COND per_cl_raw={r['cond_metrics'].get('per_cluster_mean_raw_log1p')} pca30={r['cond_metrics'].get('per_cluster_mean_pca30')}")
        summary["o1_generation"][model_key] = r
        save_summary(summary)

    # O2: NB VAE reconstruction
    r2 = run_hydra(
        "o2_nb_recon",
        "inference.yaml",
        ART / "resubmission/dentate_gyrus_negative_binomial.ckpt",
        ART / "resubmission/dentate_gyrus_negative_binomial.yaml",
        WORK / "out_o2_nb_recon",
        [],
    )
    if r2["rc"] == 0 and r2["outputs"]:
        rec_ad = ad.read_h5ad(r2["outputs"][0])
        common = test_ad.var_names.intersection(rec_ad.var_names)
        n = min(test_ad.n_obs, rec_ad.n_obs)
        t_ad = test_ad[:n, common].copy()
        p_ad = rec_ad[:n, common].copy()
        sc.pp.normalize_total(t_ad, target_sum=1e4); sc.pp.log1p(t_ad)
        sc.pp.normalize_total(p_ad, target_sum=1e4); sc.pp.log1p(p_ad)
        xt_l = to_dense_f32(t_ad.X)
        xr_l = to_dense_f32(p_ad.X)
        mse_log1p = float(np.mean((xt_l - xr_l) ** 2))
        pccs = [float(np.corrcoef(xt_l[i], xr_l[i])[0, 1]) for i in range(n) if xt_l[i].std() > 1e-8 and xr_l[i].std() > 1e-8]
        r2["recon_metrics"] = {
            "n_cells": int(n),
            "n_genes": int(len(common)),
            "MSE_log1p": round(mse_log1p, 5),
            "PCC_log1p_mean": round(float(np.mean(pccs)), 4) if pccs else None,
        }
        log(f"  O2 recon: {r2['recon_metrics']}")
    summary["o2_reconstruction"] = r2
    save_summary(summary)
    log("ALL 2511.02986 COLAB L4 EXPERIMENTS FINISHED!")


if __name__ == "__main__":
    main()
