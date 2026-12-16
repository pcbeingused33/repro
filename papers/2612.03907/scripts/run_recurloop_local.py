#!/usr/bin/env python3
"""Offline GPU evaluation driver for Recurloop (arXiv:2612.03907) on local RTX 5060 Ti (8 GB BF16).
Supports resuming from already-completed per-task JSON files in /logs."""
import json
import os
import subprocess
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

LOGS = Path("/logs")
LOGS.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = LOGS / "recurloop_summary.json"
PY = "/work/.venv/bin/python"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(label: str, cmd: list[str], out_json: Path | None = None):
    if out_json and out_json.exists():
        try:
            existing = json.loads(out_json.read_text())
            if existing and any(k in existing for k in ("tasks", "score", "accuracy", "results", "correct")):
                log(f"=== SKIP {label} (already completed in {out_json.name}) ===")
                return {"rc": 0, "elapsed_s": 0.0, "resumed": True, "result": existing}
        except Exception:
            pass
    log(f"=== {label} ===")
    log("CMD: " + " ".join(cmd))
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd="/work", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    dt = round(time.time() - t0, 1)
    log(f"DONE {label}: rc={rc} elapsed={dt}s")
    data = None
    if out_json and out_json.exists():
        try:
            data = json.loads(out_json.read_text())
        except Exception as e:
            data = {"parse_error": str(e)}
    return {"rc": rc, "elapsed_s": dt, "result": data, "tail": lines[-15:]}


def main():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    log(f"Device: {gpu} (sm_{cap[0]}{cap[1]}) | torch={torch.__version__}")

    if SUMMARY_PATH.exists():
        try:
            summary = json.loads(SUMMARY_PATH.read_text())
        except Exception:
            summary = {"runs": {}}
    else:
        summary = {"runs": {}}

    summary.update({
        "gpu": gpu,
        "compute_cap": f"{cap[0]}.{cap[1]}",
        "torch": torch.__version__,
        "published_ref": json.loads(Path("/work/evaluation/paper_results.json").read_text()),
    })
    summary.setdefault("runs", {})
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    # 1. Offline paper table verification (if not already rc=0)
    if summary["runs"].get("paper_check_1.3B", {}).get("rc") != 0:
        summary["runs"]["paper_check_1.3B"] = run_cmd(
            "paper_check_1.3B",
            [PY, "-m", "evaluation.paper", "--suite", "public-base", "--scale", "1.3B"],
        )
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    # 2. O1: Recurloop-1.3B Multiple-Choice benchmarks (openbookqa, winogrande; arc_challenge 25-shot exceeds 8 GB VRAM on RTX 5060 Ti)
    for task in ("openbookqa", "winogrande"):
        out_f = LOGS / f"eval_1.3B_{task}.json"
        res = run_cmd(
            f"1.3B_{task}",
            [PY, "-m", "evaluation.public_eval", "--model", "zgcagi/Recurloop-1.3B", "--task", task, "--output", str(out_f)],
            out_f,
        )
        if not (res.get("resumed") and summary["runs"].get(f"1.3B_{task}", {}).get("rc") == 0):
            summary["runs"][f"1.3B_{task}"] = res
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    # 3. O2: Scaling on MATH-500 (113M -> 400M -> 1.3B) + GSM8K (1.3B)
    for scale, repo, task in [
        ("113M", "zgcagi/Recurloop-113M", "math500"),
        ("400M", "zgcagi/Recurloop-400M", "math500"),
        ("1.3B", "zgcagi/Recurloop-1.3B", "math500"),
        ("1.3B", "zgcagi/Recurloop-1.3B", "gsm8k"),
    ]:
        out_f = LOGS / f"eval_{scale}_{task}.json"
        res = run_cmd(
            f"{scale}_{task}",
            [PY, "-m", "evaluation.public_eval", "--model", repo, "--task", task, "--output", str(out_f)],
            out_f,
        )
        if not (res.get("resumed") and summary["runs"].get(f"{scale}_{task}", {}).get("rc") == 0):
            summary["runs"][f"{scale}_{task}"] = res
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    log("ALL RECURLOOP LOCAL GPU EXPERIMENTS FINISHED!")


if __name__ == "__main__":
    main()
