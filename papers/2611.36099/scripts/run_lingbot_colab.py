#!/usr/bin/env python3
"""Run LingBot-Map 2.0 official VBR benchmark (colosseo_train0, diag_train0) on Colab L4."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SRC = Path("/content/lingbot_src")
WORK = Path("/content/work")
VBR_ROOT = WORK / "vbr_aligned"
CKPT_DIR = WORK / "ckpt"
BENCH_OUT = WORK / "bench_out"
CFG_DIR = WORK / "cfgs"
SCENES = ["colosseo_train0", "diag_train0"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log("CMD: " + " ".join(cmd))
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check)


def stage_setup() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    run(["nvidia-smi"], check=False)
    # Install package dependencies without downgrading Colab CUDA torch
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "einops", "flashinfer-python", "huggingface_hub>=0.25",
        "safetensors>=0.4.3", "scipy>=1.11", "PyYAML>=6",
        "opencv-python-headless", "matplotlib",
    ])
    # Install open3d if available for cp313; benchmark pose-only does not require open3d at runtime
    rc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open3d>=0.19"]).returncode
    if rc != 0:
        log("open3d wheel unavailable on this Python; continuing (pose-only VBR does not need open3d)")
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(SRC)])
    run([
        sys.executable, "-c",
        "import torch, flashinfer, lingbot_map2; "
        "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), "
        "'bf16:', torch.cuda.is_bf16_supported(), 'gpu:', torch.cuda.get_device_name(0), "
        "'flashinfer:', flashinfer.__version__)",
    ])


def download_checkpoint() -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("Downloading robbyant/lingbot-map-v2-base-streaming (model.safetensors + config.json)...")
    ckpt = Path(hf_hub_download(
        repo_id="robbyant/lingbot-map-v2-base-streaming",
        filename="model.safetensors",
        local_dir=str(CKPT_DIR),
    ))
    cfg = Path(hf_hub_download(
        repo_id="robbyant/lingbot-map-v2-base-streaming",
        filename="config.json",
        local_dir=str(CKPT_DIR),
    ))
    hf_hub_download(
        repo_id="robbyant/lingbot-map-v2-base-streaming",
        filename="SHA256SUMS",
        local_dir=str(CKPT_DIR),
    )
    log(f"Checkpoint ready in {time.time()-t0:.1f}s: {ckpt} ({ckpt.stat().st_size/1e9:.2f} GB)")
    return ckpt, cfg


def prepare_vbr_scene(scene: str) -> None:
    from huggingface_hub import hf_hub_download

    rgb_target = VBR_ROOT / f"{scene}_processed_aligned" / "rgb"
    gt_target = VBR_ROOT / "processed_gt" / f"{scene}_gt.txt"
    if rgb_target.exists() and gt_target.exists():
        log(f"Scene {scene} already prepared.")
        return

    raw_extract = WORK / "vbr_raw"
    raw_extract.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"Downloading {scene}.tar.gz from Junyi42/vbr_processed...")
    tgz = Path(hf_hub_download(
        repo_id="Junyi42/vbr_processed",
        repo_type="dataset",
        filename=f"{scene}.tar.gz",
        local_dir=str(WORK / "downloads"),
    ))
    log(f"Downloaded {tgz.name} ({tgz.stat().st_size/1e9:.2f} GB) in {time.time()-t0:.1f}s; extracting...")
    t1 = time.time()
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(path=raw_extract)
    tgz.unlink(missing_ok=True)
    # Remove any HF hub blob cache copy if created outside local_dir
    log(f"Extracted {scene} in {time.time()-t1:.1f}s; locating rgb/ and gt.txt...")

    # Locate gt txt and rgb png directory flexibly
    gt_matches = list(raw_extract.rglob(f"{scene}_gt.txt"))
    if not gt_matches:
        gt_matches = [p for p in raw_extract.rglob("*gt*.txt") if scene in str(p)]
    if not gt_matches:
        raise FileNotFoundError(f"Could not find GT file for {scene} under {raw_extract}")
    gt_src = gt_matches[0]

    # Locate directory containing .png frames for this scene
    scene_root = gt_src.parent
    png_dirs = sorted({p.parent for p in scene_root.rglob("*.png")})
    if not png_dirs:
        png_dirs = sorted({p.parent for p in raw_extract.rglob("*.png") if scene in str(p)})
    if not png_dirs:
        raise FileNotFoundError(f"Could not find PNG directory for {scene} under {raw_extract}")
    # Pick directory with the most PNGs
    rgb_src = max(png_dirs, key=lambda d: len(list(d.glob("*.png"))))
    n_png = len(list(rgb_src.glob("*.png")))
    log(f"Found {scene}: rgb={rgb_src} ({n_png} pngs), gt={gt_src}")

    (VBR_ROOT / f"{scene}_processed_aligned").mkdir(parents=True, exist_ok=True)
    (VBR_ROOT / "processed_gt").mkdir(parents=True, exist_ok=True)
    if rgb_target.exists() or rgb_target.is_symlink():
        rgb_target.unlink()
    os.symlink(rgb_src, rgb_target)
    if gt_target.exists() or gt_target.is_symlink():
        gt_target.unlink()
    os.symlink(gt_src, gt_target)


def write_configs(ckpt: Path, cfg: Path, scenes: list[str], compile_flag: bool = True) -> Path:
    (CFG_DIR / "datasets").mkdir(parents=True, exist_ok=True)
    (CFG_DIR / "methods").mkdir(parents=True, exist_ok=True)
    (CFG_DIR / "vbr.yaml").write_text(
        f"workspace: {BENCH_OUT}\n"
        f"datasets:\n  - vbr\n"
        f"methods:\n  - lingbot_map2\n",
        encoding="utf-8",
    )
    scenes_yaml = "\n".join(f"  - {s}" for s in scenes)
    (CFG_DIR / "datasets" / "vbr.yaml").write_text(
        f"protocol: vbr_trajectory\n"
        f"input_scope: full_stream\n"
        f"raw_data_root: {VBR_ROOT}\n"
        f"scenes:\n{scenes_yaml}\n",
        encoding="utf-8",
    )
    (CFG_DIR / "methods" / "lingbot_map2.yaml").write_text(
        f"model: GCRStream\n"
        f"_mode: online\n"
        f"_checkpoint: {ckpt}\n"
        f"_config: {cfg}\n"
        f"_device: cuda:0\n"
        f"_compile: {'true' if compile_flag else 'false'}\n"
        f"_depth: false\n",
        encoding="utf-8",
    )
    return CFG_DIR / "vbr.yaml"


def stage_run() -> None:
    ckpt, cfg = download_checkpoint()
    for s in SCENES:
        prepare_vbr_scene(s)

    base_cfg = write_configs(ckpt, cfg, SCENES, compile_flag=True)
    bench_dir = SRC / "benchmark"

    log("=== Running official prepare.py --check-only ===")
    run([sys.executable, "prepare.py", "--config", str(base_cfg), "--check-only"], cwd=bench_dir)

    log("=== Running official prepare.py ===")
    run([sys.executable, "prepare.py", "--config", str(base_cfg)], cwd=bench_dir)

    log("=== Running official run.py ===")
    t0 = time.time()
    rc = run([sys.executable, "run.py", "--config", str(base_cfg)], cwd=bench_dir, check=False).returncode
    if rc != 0:
        log("run.py with _compile=true failed; retrying with _compile=false")
        base_cfg = write_configs(ckpt, cfg, SCENES, compile_flag=False)
        run([sys.executable, "run.py", "--config", str(base_cfg)], cwd=bench_dir)
    run_sec = time.time() - t0
    log(f"Official run.py finished in {run_sec:.1f}s")

    log("=== Running official evaluate.py --plot-trajectory ===")
    run([sys.executable, "evaluate.py", "--config", str(base_cfg), "--plot-trajectory"], cwd=bench_dir)

    # Collect summary JSON
    out_summary = WORK / "lingbot_summary.json"
    scores = {}
    for p in sorted(BENCH_OUT.rglob("*.json")):
        if p.name in ("summary.json", "COMPLETE.json") or "scores" in p.parts:
            rel = str(p.relative_to(BENCH_OUT))
            try:
                scores[rel] = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                scores[rel] = {"read_error": repr(e)}
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0]
    import torch
    import flashinfer

    payload = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "flashinfer": flashinfer.__version__,
        "run_wall_sec": round(run_sec, 2),
        "scenes": SCENES,
        "artifacts": scores,
    }
    out_summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Saved summary to {out_summary}")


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
