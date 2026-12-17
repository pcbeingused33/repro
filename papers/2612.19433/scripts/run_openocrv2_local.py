#!/usr/bin/env python3
"""Offline local GPU reproduction of OpenOCRv2 (arXiv:2612.19433) on ICDAR Series & CC-OCR."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel


EVAL_ROOT = Path("/tmp/OpenOCRv2-Eval")
BENCH_DIR = EVAL_ROOT / "benchmarks"
LOGS_DIR = Path("/logs")
REPO_ID = "Yesianrohn/OpenOCRv2"


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def load_done_keys(path: Path) -> set[tuple[str, str]]:
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                done.add((str(row["benchmark_id"]), str(row["sample_id"])))
            except Exception:
                continue
    return done


def run_variant(
    variant: str,
    det: torch.nn.Module,
    rec: torch.nn.Module,
    samples: list[dict],
    device: str,
) -> dict:
    preds_path = Path(f"/tmp/preds_{variant}.jsonl")
    scores_path = LOGS_DIR / f"scores_{variant}.json"
    done = load_done_keys(preds_path)
    print(
        f"\n=== Running OpenOCRv2-{variant.upper()} on {len(samples)} samples (already done: {len(done)}) ===",
        flush=True,
    )

    t0 = time.time()
    n_run = 0
    infer_ms_sum = 0.0
    by_bench = {"icdar_series": 0, "cc_ocr": 0}

    with preds_path.open("a", encoding="utf-8", newline="\n") as out:
        for idx, item in enumerate(samples, 1):
            b_id = str(item["benchmark_id"])
            s_id = str(item["sample_id"])
            if (b_id, s_id) in done:
                continue
            img_path = BENCH_DIR / item["image_path"]
            with Image.open(img_path) as src:
                image = np.asarray(src.convert("RGB"))

            if device == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                result = det.ocr(image, rec)
            if device == "cuda":
                torch.cuda.synchronize()
            infer_ms_sum += (time.perf_counter() - ts) * 1000.0
            n_run += 1
            by_bench[b_id] = by_bench.get(b_id, 0) + 1

            pred_text = "\n".join(result.get("text", []))
            row = {
                "benchmark_id": b_id,
                "sample_id": s_id,
                "model_name": f"OpenOCRv2-{variant.upper()}",
                "prediction": pred_text,
            }
            if b_id == "icdar_series":
                regions = []
                for reg in result.get("regions", []):
                    poly = reg["polygon"].reshape(-1, 2).tolist()
                    regions.append(
                        {
                            "polygon": [[float(x), float(y)] for x, y in poly],
                            "text": str(reg.get("text", "")),
                        }
                    )
                row["regions"] = regions
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

            if n_run % 250 == 0 or idx == len(samples):
                out.flush()
                avg_ms = infer_ms_sum / max(1, n_run)
                print(
                    f"  [{variant}] {idx}/{len(samples)} done | avg_infer={avg_ms:.1f} ms/img | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    elapsed = round(time.time() - t0, 2)
    mean_ms = round(infer_ms_sum / max(1, n_run), 2) if n_run > 0 else None

    print(f"[{variant}] Scoring with official evaluation/evaluate.py...", flush=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_ROOT / "evaluation" / "evaluate.py"),
            "--data-root",
            str(BENCH_DIR),
            "--benchmark",
            "icdar_series",
            "--benchmark",
            "cc_ocr",
            "--predictions",
            str(preds_path),
            "--output",
            str(scores_path),
        ],
        cwd=str(EVAL_ROOT),
        capture_output=True,
        text=True,
    )
    (LOGS_DIR / f"evaluate_{variant}.out").write_text(
        proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    )
    print(f"[{variant}] evaluate.py rc={proc.returncode}", flush=True)
    if proc.returncode != 0:
        print(proc.stdout[-1000:], proc.stderr[-1000:], flush=True)

    scores = json.loads(scores_path.read_text()) if scores_path.exists() else None
    return {
        "variant": variant,
        "samples_total": len(samples),
        "samples_timed": n_run,
        "mean_infer_ms_per_image": mean_ms,
        "elapsed_s": elapsed,
        "evaluate_rc": proc.returncode,
        "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=str, default="ctc,ar")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[env] device={device}, torch={torch.__version__}", flush=True)
    det = AutoModel.from_pretrained(
        REPO_ID, subfolder="det", trust_remote_code=True, local_files_only=True
    ).to(device).eval()
    rec_ctc = AutoModel.from_pretrained(
        REPO_ID, subfolder="rec_ctc", trust_remote_code=True, local_files_only=True
    ).to(device).eval()
    rec_ar = AutoModel.from_pretrained(
        REPO_ID, subfolder="rec_ar", trust_remote_code=True, local_files_only=True
    ).to(device).eval()

    params = {
        "det": count_params(det),
        "det_m": round(count_params(det) / 1e6, 2),
        "rec_ar": count_params(rec_ar),
        "rec_ar_m": round(count_params(rec_ar) / 1e6, 2),
        "rec_ctc": count_params(rec_ctc),
        "rec_ctc_m": round(count_params(rec_ctc) / 1e6, 2),
    }
    print(f"[O2 params] {params}", flush=True)

    inputs_path = BENCH_DIR / "inputs.jsonl"
    samples = []
    with inputs_path.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item["benchmark_id"] in {"icdar_series", "cc_ocr"}:
                samples.append(item)
    print(f"[inputs] Loaded {len(samples)} samples from {inputs_path}", flush=True)

    summary = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "o2_params": params,
        "results": {},
    }

    rec_map = {"ctc": rec_ctc, "ar": rec_ar}
    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        res = run_variant(v, det, rec_map[v], samples, device)
        summary["results"][v] = res
        (LOGS_DIR / "openocrv2_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n[DONE] Saved /logs/openocrv2_summary.json", flush=True)


if __name__ == "__main__":
    main()
