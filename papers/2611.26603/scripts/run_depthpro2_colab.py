#!/usr/bin/env python3
"""Evaluate Apple Depth Pro 2 (H+ and S) on DIODE full val (771 imgs) + 3 ETH3D DSLR scenes on Colab GPU."""
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

SRC = Path("/content/depthpro2_src")
WORK = Path("/content/work")
OUT = WORK / "out"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    log("CMD: " + " ".join(cmd))
    return subprocess.run(cmd, check=check)


def stage_setup() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    run(["nvidia-smi"], check=False)
    run(["apt-get", "update", "-qq"], check=False)
    run(["apt-get", "install", "-y", "-qq", "p7zip-full"], check=False)
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "timm>=1.0.27,<1.1", "pillow>=11.3", "pillow-heif",
        "huggingface-hub>=1.0", "click", "av>=14.1",
    ])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(SRC)])
    run([
        sys.executable, "-c",
        "import torch, depth_pro_2; "
        "print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), "
        "'bf16:', torch.cuda.is_bf16_supported())",
    ])


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"Downloading {url} -> {dest} ...")
    run(["curl", "-fsSL", "-o", str(dest), url])
    log(f"Downloaded {dest.name} ({dest.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")


def prepare_diode() -> list[dict]:
    diode_dir = WORK / "diode"
    val_dir = diode_dir / "val"
    if not val_dir.exists():
        tgz = WORK / "val.tar.gz"
        download_file("http://diode-dataset.s3.amazonaws.com/val.tar.gz", tgz)
        diode_dir.mkdir(parents=True, exist_ok=True)
        log("Extracting DIODE val.tar.gz ...")
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(diode_dir)
        tgz.unlink(missing_ok=True)
    items = []
    for png in sorted(val_dir.rglob("*.png")):
        stem = str(png)[:-4]
        dp = Path(stem + "_depth.npy")
        mp = Path(stem + "_depth_mask.npy")
        if dp.exists() and mp.exists():
            split = "indoor" if "/indoors/" in str(png) else "outdoor"
            items.append({
                "img": str(png),
                "depth": str(dp),
                "mask": str(mp),
                "split": split,
                "f_px": 886.81,  # official DIODE fx at 1024x768
            })
    log(f"Prepared DIODE full val: {len(items)} images (indoor={sum(x['split']=='indoor' for x in items)}, outdoor={sum(x['split']=='outdoor' for x in items)})")
    return items


def parse_eth3d_cameras(cam_file: Path) -> dict[int, tuple[int, int, float, float, float, float]]:
    cams = {}
    for line in cam_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cid = int(parts[0])
        w, h = int(parts[2]), int(parts[3])
        fx, fy, cx, cy = map(float, parts[4:8])
        cams[cid] = (w, h, fx, fy, cx, cy)
    return cams


def parse_eth3d_images(img_file: Path) -> dict[str, int]:
    mapping = {}
    lines = [l.strip() for l in img_file.read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        cid = int(parts[8])
        name = parts[9]
        mapping[name] = cid
    return mapping


def prepare_eth3d(scenes: list[str]) -> list[dict]:
    eth_dir = WORK / "eth3d"
    eth_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for sc in scenes:
        sc_dir = eth_dir / sc
        if not (sc_dir / "ground_truth_depth").exists():
            u_img = f"https://www.eth3d.net/data/{sc}_dslr_jpg.7z"
            u_dep = f"https://www.eth3d.net/data/{sc}_dslr_depth.7z"
            z1 = eth_dir / f"{sc}_img.7z"
            z2 = eth_dir / f"{sc}_dep.7z"
            download_file(u_img, z1)
            download_file(u_dep, z2)
            run(["7z", "x", "-y", f"-o{eth_dir}", str(z1)])
            run(["7z", "x", "-y", f"-o{eth_dir}", str(z2)])
            z1.unlink(missing_ok=True)
            z2.unlink(missing_ok=True)
        cal_dir = sc_dir / "dslr_calibration_jpg"
        cams = parse_eth3d_cameras(cal_dir / "cameras.txt")
        img_to_cid = parse_eth3d_images(cal_dir / "images.txt")
        img_by_name = {p.name: p for p in (sc_dir / "images").rglob("*") if p.is_file()}
        dep_by_name = {p.name: p for p in (sc_dir / "ground_truth_depth").rglob("*") if p.is_file()}
        for rel_name, cid in sorted(img_to_cid.items()):
            base = Path(rel_name).name
            img_p = img_by_name.get(base)
            dep_p = dep_by_name.get(base)
            if img_p is not None and dep_p is not None:
                w, h, fx, fy, cx, cy = cams[cid]
                if dep_p.stat().st_size == w * h * 4:
                    items.append({
                        "scene": sc,
                        "img": str(img_p),
                        "depth": str(dep_p),
                        "w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                    })
    log(f"Prepared ETH3D ({scenes}): {len(items)} images")
    return items


def trimmed_inv_depth_affine_delta1(pred_z: np.ndarray, gt_z: np.ndarray, valid: np.ndarray) -> float:
    """Appendix F.3: per-frame scale & shift in inverse-depth space via 80% trimmed least squares."""
    p = pred_z[valid].astype(np.float64)
    g = gt_z[valid].astype(np.float64)
    if len(p) < 20:
        return float("nan")
    # Subsample up to 50k pixels deterministically for fast exact trimmed least squares
    if len(p) > 50000:
        step = len(p) // 50000
        p = p[::step]
        g = g[::step]
    inv_p = 1.0 / np.clip(p, 1e-6, 1e6)
    inv_g = 1.0 / np.clip(g, 1e-6, 1e6)
    # 2-pass trimmed OLS keeping 80% smallest squared residuals
    A = np.stack([inv_p, np.ones_like(inv_p)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, inv_g, rcond=None)
    for _ in range(3):
        res2 = (A @ coef - inv_g) ** 2
        thr = np.quantile(res2, 0.80)
        keep = res2 <= thr
        if keep.sum() < 10:
            break
        coef, _, _, _ = np.linalg.lstsq(A[keep], inv_g[keep], rcond=None)
    aligned_inv = np.clip(coef[0] * inv_p + coef[1], 1e-6, 1e6)
    aligned_z = 1.0 / aligned_inv
    ratio = np.maximum(aligned_z / g, g / aligned_z)
    return float(np.mean(ratio < 1.25) * 100.0)


def metric_stats(pred_z: np.ndarray, gt_z: np.ndarray, valid: np.ndarray, max_depth: float = 500.0) -> tuple[float, float]:
    p = pred_z[valid].astype(np.float64)
    g = gt_z[valid].astype(np.float64)
    if len(p) == 0:
        return float("nan"), float("nan")
    # Clamp inf/sky predictions to dataset max_depth (per Table 8 caption); delta1 counts sky as miss
    p_fin = np.where(np.isfinite(p) & (p > 0), np.minimum(p, max_depth), max_depth)
    ratio = np.maximum(p_fin / g, g / p_fin)
    d1 = float(np.mean(ratio < 1.25) * 100.0)
    absrel = float(np.mean(np.abs(p_fin - g) / g))
    return d1, absrel


def resize_nn(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    if arr.shape == (th, tw):
        return arr
    from PIL import Image
    return np.asarray(Image.fromarray(arr.astype(np.float32)).resize((tw, th), Image.NEAREST))


def eval_model(model_name: str, diode_items: list[dict], eth3d_items: list[dict]) -> dict:
    import torch
    from PIL import Image
    from depth_pro_2 import create_model_and_transforms

    # Use native bf16 only on Ampere+ (sm_80+); T4 (sm_75) uses fp16 per README
    cc_major, _ = torch.cuda.get_device_capability(0)
    precision = torch.bfloat16 if cc_major >= 8 else torch.float16
    log(f"=== Loading {model_name} (precision={precision}) ===")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # Pre-download checkpoints with resumable curl --retry so Apple CDN hiccups never abort
    from depth_pro_2.model import PRESETS
    cfg = PRESETS[model_name]
    hub_ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    hub_ckpt_dir.mkdir(parents=True, exist_ok=True)
    for uri in (cfg.checkpoint_uri, cfg.fov_checkpoint_uri):
        if uri and str(uri).startswith("http"):
            dest = hub_ckpt_dir / str(uri).rsplit("/", 1)[-1]
            if not dest.exists() or dest.stat().st_size < 10_000_000:
                log(f"Resumable download {uri} -> {dest}")
                run(["curl", "-fSL", "-C", "-", "--retry", "8", "--retry-delay", "5", "--retry-all-errors", "-o", str(dest), str(uri)])

    t_load = time.time()
    model, transform = create_model_and_transforms(model_name, device=torch.device("cuda"), precision=precision)
    model.eval()
    load_sec = time.time() - t_load
    log(f"Loaded {model_name} in {load_sec:.1f}s")

    # 1) DIODE full val (771 images)
    diode_gt_d1, diode_gt_corr_d1, diode_pred_d1, diode_rel_d1 = [], [], [], []
    diode_gt_absrel, diode_gt_corr_absrel, diode_pred_absrel = [], [], []
    diode_in_gt_corr_d1, diode_out_gt_corr_d1 = [], []
    diode_in_pred_d1, diode_out_pred_d1 = [], []
    f_preds = []
    lat_ms = []
    F_DIODE_CORR = 1322.5  # diode-devkit#20 corrected square-pixel focal (42.3° x 32.4° FOV at 1024x768)

    t0_all = time.time()
    for i, item in enumerate(diode_items, 1):
        img = np.asarray(Image.open(item["img"]).convert("RGB"))
        gt = np.load(item["depth"]).squeeze().astype(np.float32)
        mask = np.load(item["mask"]).squeeze() > 0.5
        valid = mask & np.isfinite(gt) & (gt > 0.0)

        x = transform(img).cuda()
        torch.cuda.synchronize()
        ts = time.time()
        with torch.no_grad():
            pred = model.infer(x, f_px=None)
        torch.cuda.synchronize()
        lat_ms.append((time.time() - ts) * 1000.0)

        inv_d = pred["inverse_depth"].float().cpu().numpy()
        d_pred = pred["depth"].float().cpu().numpy()
        f_pred = float(pred["focallength_px"].float().cpu().item())
        w = x.shape[-1]
        d_gt_devkit = np.where(inv_d > 0, item["f_px"] / (w * np.where(inv_d > 0, inv_d, 1.0)), np.inf)
        d_gt_corr = np.where(inv_d > 0, F_DIODE_CORR / (w * np.where(inv_d > 0, inv_d, 1.0)), np.inf)

        d_gt_devkit = resize_nn(d_gt_devkit, gt.shape)
        d_gt_corr = resize_nn(d_gt_corr, gt.shape)
        d_pred = resize_nn(d_pred, gt.shape)

        g_d1, g_ar = metric_stats(d_gt_devkit, gt, valid)
        gc_d1, gc_ar = metric_stats(d_gt_corr, gt, valid)
        p_d1, p_ar = metric_stats(d_pred, gt, valid)
        r_d1 = trimmed_inv_depth_affine_delta1(d_gt_corr, gt, valid)

        diode_gt_d1.append(g_d1)
        diode_gt_corr_d1.append(gc_d1)
        diode_pred_d1.append(p_d1)
        diode_rel_d1.append(r_d1)
        diode_gt_absrel.append(g_ar)
        diode_gt_corr_absrel.append(gc_ar)
        diode_pred_absrel.append(p_ar)
        f_preds.append(f_pred)
        if item["split"] == "indoor":
            diode_in_gt_corr_d1.append(gc_d1)
            diode_in_pred_d1.append(p_d1)
        else:
            diode_out_gt_corr_d1.append(gc_d1)
            diode_out_pred_d1.append(p_d1)

        if i % 100 == 0 or i == len(diode_items):
            log(f"[{model_name} DIODE] {i}/{len(diode_items)} | GT(1322) d1={np.nanmean(diode_gt_corr_d1):.2f}% | GT(887) d1={np.nanmean(diode_gt_d1):.2f}% | Pred d1={np.nanmean(diode_pred_d1):.2f}% | Rel d1={np.nanmean(diode_rel_d1):.2f}% | med_f={np.median(f_preds):.1f}px | med_lat={np.median(lat_ms):.1f}ms")

    diode_elapsed = time.time() - t0_all

    # 2) ETH3D DSLR scenes (ray-depth -> optical-axis z-depth!)
    eth_gt_d1, eth_pred_d1, eth_gt_ar, eth_pred_ar, eth_rel_d1 = [], [], [], [], []
    t0_eth = time.time()
    for i, item in enumerate(eth3d_items, 1):
        img = np.asarray(Image.open(item["img"]).convert("RGB"))
        H, W = item["h"], item["w"]
        ray = np.fromfile(item["depth"], dtype=np.float32).reshape(H, W)
        # Convert Euclidean ray depth to optical-axis z depth
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
        norm = np.sqrt(1.0 + ((uu - item["cx"]) / item["fx"]) ** 2 + ((vv - item["cy"]) / item["fy"]) ** 2)
        gt_z = ray / norm
        valid = np.isfinite(ray) & (ray > 0.0) & (gt_z > 0.0) & (gt_z < 500.0)

        # Downscale huge 6K ETH3D DSLR images to max side 1536 (preserving aspect ratio, scaling fx!) so T4 doesn't OOM at 6000x4000
        ih, iw = img.shape[:2]
        scale = 1.0
        if max(ih, iw) > 1536:
            scale = 1536.0 / max(ih, iw)
            nw, nh = int(round(iw * scale)), int(round(ih * scale))
            img_in = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        else:
            img_in = img
            nw = iw
        fx_in = item["fx"] * scale

        x = transform(img_in).cuda()
        with torch.no_grad():
            pred = model.infer(x, f_px=None)
        inv_d = pred["inverse_depth"].float().cpu().numpy()
        d_pred = pred["depth"].float().cpu().numpy()
        d_gt_f = np.where(inv_d > 0, fx_in / (x.shape[-1] * np.where(inv_d > 0, inv_d, 1.0)), np.inf)

        d_gt_f = resize_nn(d_gt_f, (H, W))
        d_pred = resize_nn(d_pred, (H, W))

        g_d1, g_ar = metric_stats(d_gt_f, gt_z, valid)
        p_d1, p_ar = metric_stats(d_pred, gt_z, valid)
        r_d1 = trimmed_inv_depth_affine_delta1(d_gt_f, gt_z, valid)
        eth_gt_d1.append(g_d1)
        eth_pred_d1.append(p_d1)
        eth_gt_ar.append(g_ar)
        eth_pred_ar.append(p_ar)
        eth_rel_d1.append(r_d1)
        if i % 25 == 0 or i == len(eth3d_items):
            log(f"[{model_name} ETH3D] {i}/{len(eth3d_items)} | GT d1={np.nanmean(eth_gt_d1):.2f}% AR={np.nanmean(eth_gt_ar):.3f} | Pred d1={np.nanmean(eth_pred_d1):.2f}% AR={np.nanmean(eth_pred_ar):.3f}")

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "precision": str(precision),
        "load_sec": round(load_sec, 2),
        "peak_vram_gb": peak_vram_gb,
        "diode_full": {
            "n_images": len(diode_items),
            "elapsed_sec": round(diode_elapsed, 1),
            "median_latency_ms": round(float(np.median(lat_ms)), 2),
            "metric_delta1_gt_corr1322_pct": round(float(np.nanmean(diode_gt_corr_d1)), 3),
            "metric_delta1_gt_devkit887_pct": round(float(np.nanmean(diode_gt_d1)), 3),
            "metric_delta1_pred_pct": round(float(np.nanmean(diode_pred_d1)), 3),
            "absrel_gt_corr1322": round(float(np.nanmean(diode_gt_corr_absrel)), 4),
            "absrel_pred": round(float(np.nanmean(diode_pred_absrel)), 4),
            "relative_delta1_pct": round(float(np.nanmean(diode_rel_d1)), 3),
            "indoor_delta1_gt_corr1322_pct": round(float(np.nanmean(diode_in_gt_corr_d1)), 3),
            "outdoor_delta1_gt_corr1322_pct": round(float(np.nanmean(diode_out_gt_corr_d1)), 3),
            "indoor_delta1_pred_pct": round(float(np.nanmean(diode_in_pred_d1)), 3),
            "outdoor_delta1_pred_pct": round(float(np.nanmean(diode_out_pred_d1)), 3),
            "median_f_pred_px": round(float(np.median(f_preds)), 2),
            "mean_f_pred_px": round(float(np.mean(f_preds)), 2),
            "focal_within_25pct_corr1322": round(float(np.mean(np.abs(np.array(f_preds) - F_DIODE_CORR) / F_DIODE_CORR <= 0.25) * 100.0), 2),
            "focal_within_25pct_devkit887": round(float(np.mean(np.abs(np.array(f_preds) - 886.81) / 886.81 <= 0.25) * 100.0), 2),
        },
        "eth3d_3scenes": {
            "n_images": len(eth3d_items),
            "elapsed_sec": round(time.time() - t0_eth, 1),
            "metric_delta1_gt_pct": round(float(np.nanmean(eth_gt_d1)), 3),
            "metric_delta1_pred_pct": round(float(np.nanmean(eth_pred_d1)), 3),
            "absrel_gt": round(float(np.nanmean(eth_gt_ar)), 4),
            "absrel_pred": round(float(np.nanmean(eth_pred_ar)), 4),
            "relative_delta1_pct": round(float(np.nanmean(eth_rel_d1)), 3),
        },
    }


def stage_run() -> None:
    import torch

    diode_items = prepare_diode()
    eth3d_items = prepare_eth3d(["courtyard", "office", "terrace"])

    res_s = eval_model("depthpro2-s", diode_items, eth3d_items)
    res_h = eval_model("depthpro2-h", diode_items, eth3d_items)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "models": {
            "depthpro2-s": res_s,
            "depthpro2-h": res_h,
        },
        "published_ref": {
            "diode_h+_gt_d1": 74.2,
            "diode_h+_pred_d1": 69.2,
            "diode_h+_rel_d1": 83.0,
            "diode_s_gt_d1": 56.6,
            "diode_s_pred_d1": 56.4,
            "eth3d_all13_h+_gt_d1": 97.8,
            "eth3d_all13_h+_pred_d1": 91.8,
            "eth3d_all13_h+_gt_absrel": 0.093,
            "eth3d_all13_h+_pred_absrel": 0.116,
            "eth3d_all13_s_gt_d1": 77.8,
            "eth3d_all13_s_pred_d1": 74.1,
        },
    }
    out_p = OUT / "depthpro2_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("FINAL SUMMARY:\n" + json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["setup", "run", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("setup", "all"):
        stage_setup()
    if args.stage in ("run", "all"):
        stage_run()


if __name__ == "__main__":
    main()
