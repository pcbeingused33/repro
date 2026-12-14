#!/usr/bin/env python3
"""Run PaddleOCR-VL-1.8 inference on OmniDocBench v1.6 on Colab GPU.

Produces:
  /content/work/out/preds_deform_true/<stem>.md
  /content/work/out/preds_deform_false_50/<stem>.md
  /content/work/out/infer_stats.json
  /content/work/out/selected_pages.json
"""
import argparse
import collections
import gc
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/content/work")
DATA_DIR = WORK / "omnidocbench_data"
OUT_DIR = WORK / "out"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    log("CMD: " + " ".join(cmd))
    return subprocess.run(cmd, check=check)


def get_gpu_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return -1.0


def stage_setup() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Use isolated venv so paddlepaddle-gpu CUDA/NCCL libs never clash with Colab system torch
    os.environ["PADDLE_PDX_MODEL_SOURCE"] = "huggingface"
    run(["nvidia-smi"], check=False)
    log(f"Python: {sys.version}")
    uv = shutil.which("uv")
    if uv:
        rc = subprocess.run([
            uv, "pip", "install", "--python", sys.executable, "-q",
            "paddlepaddle-gpu==3.3.1",
            "--index-url", "https://www.paddlepaddle.org.cn/packages/stable/cu130/",
            "--extra-index-url", "https://pypi.org/simple",
            "--index-strategy", "unsafe-best-match",
        ]).returncode
    else:
        rc = 1
    if rc != 0:
        rc = subprocess.run([
            sys.executable, "-m", "pip", "install", "-q",
            "paddlepaddle-gpu==3.3.1",
            "-i", "https://www.paddlepaddle.org.cn/packages/stable/cu130/",
        ]).returncode
    if rc != 0:
        log("cu130 wheel install failed, falling back to cu126 paddlepaddle-gpu==3.2.1")
        run([
            sys.executable, "-m", "pip", "install", "-q",
            "paddlepaddle-gpu==3.2.1",
            "-i", "https://www.paddlepaddle.org.cn/packages/stable/cu126/",
        ])
    if uv:
        run([
            uv, "pip", "install", "--python", sys.executable, "-q",
            "paddleocr[doc-parser]>=3.8.0,<3.9.0",
            "huggingface_hub>=0.25",
        ])
    else:
        run([
            sys.executable, "-m", "pip", "install", "-q", "-U",
            "paddleocr[doc-parser]>=3.8.0,<3.9.0",
            "huggingface_hub>=0.25",
        ])
    # Verify Paddle + PaddleOCR import cleanly in isolated venv
    subprocess.run(
        [
            sys.executable, "-c",
            "import os; os.environ['PADDLE_PDX_MODEL_SOURCE']='huggingface'; "
            "import paddle, paddleocr; "
            "print('paddle:', paddle.__version__, 'cuda:', paddle.is_compiled_with_cuda(), "
            "'gpu_count:', paddle.device.cuda.device_count(), 'paddleocr:', paddleocr.__version__)",
        ],
        check=True,
    )


def download_dataset() -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("Downloading opendatalab/OmniDocBench (OmniDocBench.json + images/*)...")
    snapshot_download(
        repo_id="opendatalab/OmniDocBench",
        repo_type="dataset",
        local_dir=str(DATA_DIR),
        allow_patterns=["OmniDocBench.json", "images/*"],
    )
    gt_json = DATA_DIR / "OmniDocBench.json"
    img_dir = DATA_DIR / "images"
    n_imgs = len(list(img_dir.glob("*")))
    log(f"Downloaded OmniDocBench in {time.time()-t0:.1f}s: gt={gt_json.exists()}, images={n_imgs}")
    return gt_json, img_dir


def build_stratified_order(gt_json: Path, img_dir: Path, seed: int = 42) -> list[dict]:
    data = json.loads(gt_json.read_text(encoding="utf-8"))
    by_src: dict[str, list[dict]] = collections.defaultdict(list)
    missing = 0
    for idx, entry in enumerate(data):
        pi = entry.get("page_info", {})
        img_name = pi.get("image_path", "")
        img_path = img_dir / img_name
        if not img_path.exists():
            # Some entries may have nested or basename
            img_path = img_dir / os.path.basename(img_name)
        if not img_path.exists():
            missing += 1
            continue
        src = (pi.get("page_attribute") or {}).get("data_source", "unknown")
        by_src[src].append({
            "gt_idx": idx,
            "image_path": str(img_path),
            "image_name": os.path.basename(img_name),
            "stem": Path(os.path.basename(img_name)).stem,
            "data_source": src,
        })
    rng = random.Random(seed)
    for src in sorted(by_src.keys()):
        rng.shuffle(by_src[src])
    # Round-robin proportional interleave so any prefix N is stratified across data_source
    total = sum(len(v) for v in by_src.values())
    ordered: list[dict] = []
    # Quota-based proportional ordering using largest-remainder per step
    counts = {k: len(v) for k, v in by_src.items()}
    taken = {k: 0 for k in by_src}
    keys = sorted(by_src.keys())
    while len(ordered) < total:
        best_k = None
        best_deficit = -1e9
        n_next = len(ordered) + 1
        for k in keys:
            if taken[k] >= counts[k]:
                continue
            target = (counts[k] / total) * n_next
            deficit = target - taken[k]
            if deficit > best_deficit:
                best_deficit = deficit
                best_k = k
        ordered.append(by_src[best_k][taken[best_k]])
        taken[best_k] += 1
    log(f"Loaded {total} valid pages from {len(data)} GT entries (missing={missing}); sources={counts}")
    return ordered


def extract_markdown_from_result(res) -> str:
    # PaddleOCR-VL result object provides .markdown (dict with 'markdown_texts') or save_to_markdown
    md = getattr(res, "markdown", None)
    if isinstance(md, dict) and "markdown_texts" in md:
        return str(md["markdown_texts"])
    if isinstance(md, str):
        return md
    # Fallback via temp directory save_to_markdown
    tmp = WORK / "_tmp_md"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("*.md"):
        f.unlink()
    res.save_to_markdown(save_path=str(tmp))
    mds = sorted(tmp.glob("*.md"))
    if mds:
        return mds[0].read_text(encoding="utf-8", errors="replace")
    return ""


def run_pages(pipeline, pages: list[dict], out_dir: Path, label: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    times: list[float] = []
    failures: list[dict] = []
    empty_count = 0
    peak_vram_mb = get_gpu_vram_mb()
    t_all = time.time()
    for i, item in enumerate(pages, 1):
        md_path = out_dir / f"{item['stem']}.md"
        if md_path.exists() and md_path.stat().st_size > 0:
            continue
        t0 = time.time()
        try:
            outputs = list(pipeline.predict(item["image_path"]))
            parts = [extract_markdown_from_result(r) for r in outputs]
            text = "\n\n".join(p for p in parts if p)
            md_path.write_text(text, encoding="utf-8")
            if not text.strip():
                empty_count += 1
            dt = time.time() - t0
            times.append(dt)
        except Exception as e:
            dt = time.time() - t0
            failures.append({"image": item["image_name"], "error": repr(e)})
            md_path.write_text("", encoding="utf-8")
        if i <= 10 or i % 25 == 0 or i == len(pages):
            vram = get_gpu_vram_mb()
            if vram > peak_vram_mb:
                peak_vram_mb = vram
            avg = (sum(times) / len(times)) if times else 0.0
            eta = avg * (len(pages) - i)
            log(f"[{label}] {i}/{len(pages)} done | avg={avg:.2f}s/p | eta={eta/60:.1f}m | vram={vram:.0f}MB | fails={len(failures)} | empty={empty_count}")
    elapsed = time.time() - t_all
    return {
        "label": label,
        "num_pages": len(pages),
        "processed_new": len(times),
        "elapsed_sec": round(elapsed, 2),
        "avg_sec_per_page": round(sum(times) / len(times), 4) if times else None,
        "throughput_pages_per_sec": round(len(times) / elapsed, 4) if elapsed > 0 and times else None,
        "peak_vram_mb": peak_vram_mb,
        "num_failures": len(failures),
        "failures": failures[:20],
        "empty_count": empty_count,
    }


def stage_run(max_minutes: float) -> None:
    gt_json, img_dir = download_dataset()
    ordered = build_stratified_order(gt_json, img_dir, seed=42)

    import paddle
    from paddleocr import PaddleOCRVL

    log("Loading PaddleOCRVL(pipeline_version='v1.8', use_layout_deform=True)...")
    t_load = time.time()
    pipe_true = PaddleOCRVL(
        pipeline_version="v1.8",
        use_layout_deform=True,
        use_chart_recognition=False,
        use_seal_recognition=False,
    )
    load_sec = time.time() - t_load
    log(f"Loaded v1.8 pipeline in {load_sec:.1f}s (vram={get_gpu_vram_mb():.0f}MB)")

    # 10-page probe first
    pred_true_dir = OUT_DIR / "preds_deform_true"
    probe_stats = run_pages(pipe_true, ordered[:10], pred_true_dir, "probe_10")
    avg_s = probe_stats["avg_sec_per_page"] or 3.0
    proj_full_min = (avg_s * len(ordered)) / 60.0
    log(f"Probe avg={avg_s:.2f}s/page -> projected full {len(ordered)} pages = {proj_full_min:.1f} min (budget={max_minutes} min)")

    if proj_full_min <= max_minutes:
        target_n = len(ordered)
        scope = "full_1651"
    else:
        # Fit nicely inside budget leaving room for 50-page O2 ablation
        avail_sec = max(600.0, (max_minutes - 5.0) * 60.0)
        est_n = int(avail_sec / max(avg_s, 0.5))
        if est_n >= 300:
            target_n = 300
        elif est_n >= 200:
            target_n = 200
        else:
            target_n = max(100, est_n)
        scope = f"stratified_{target_n}"
    log(f"Selected O1 scope: {scope} ({target_n} pages)")

    selected = ordered[:target_n]
    o1_stats = run_pages(pipe_true, selected, pred_true_dir, f"o1_{scope}")

    # Release pipe_true and load pipe_false for O2 (50-page ablation)
    del pipe_true
    gc.collect()
    try:
        paddle.device.cuda.empty_cache()
    except Exception:
        pass

    log("Loading PaddleOCRVL(pipeline_version='v1.8', use_layout_deform=False) for O2 (50 pages)...")
    pipe_false = PaddleOCRVL(
        pipeline_version="v1.8",
        use_layout_deform=False,
        use_chart_recognition=False,
        use_seal_recognition=False,
    )
    pred_false_dir = OUT_DIR / "preds_deform_false_50"
    o2_pages = selected[:50]
    o2_stats = run_pages(pipe_false, o2_pages, pred_false_dir, "o2_deform_false_50")

    # Save metadata
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0]
    import paddleocr

    summary = {
        "gpu": gpu_name,
        "python": sys.version.split()[0],
        "paddle_version": paddle.__version__,
        "paddleocr_version": paddleocr.__version__,
        "load_sec": round(load_sec, 2),
        "scope": scope,
        "total_dataset_pages": len(ordered),
        "o1_num_pages": len(selected),
        "o2_num_pages": len(o2_pages),
        "probe_stats": probe_stats,
        "o1_stats": o1_stats,
        "o2_stats": o2_stats,
    }
    (OUT_DIR / "infer_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "selected_pages.json").write_text(
        json.dumps(
            {
                "o1_stems": [x["stem"] for x in selected],
                "o1_images": [x["image_name"] for x in selected],
                "o1_sources": dict(collections.Counter(x["data_source"] for x in selected)),
                "o2_stems": [x["stem"] for x in o2_pages],
                "o2_images": [x["image_name"] for x in o2_pages],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log("Done! Summary: " + json.dumps({k: summary[k] for k in ["gpu", "scope", "o1_num_pages", "o2_num_pages"]}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["setup", "run", "all"], default="all")
    ap.add_argument("--max-minutes", type=float, default=35.0)
    args = ap.parse_args()
    if args.stage in ("setup", "all"):
        stage_setup()
    if args.stage in ("run", "all"):
        stage_run(args.max_minutes)


if __name__ == "__main__":
    main()
