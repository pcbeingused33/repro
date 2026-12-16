#!/usr/bin/env python3
"""Colab T4 driver for remaining Recurloop (arXiv:2612.03907) tasks:
1.3B arc_challenge (25-shot, needs >8 GB VRAM), 400M math500, 1.3B math500, 1.3B gsm8k."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch

SRC = Path("/content/src")
WORK = Path("/content/work")
OUT = WORK / "recurloop_colab_summary.json"

TASKS = [
    ("1.3B_arc_challenge", "zgcagi/Recurloop-1.3B", "arc_challenge", 52.30, 2.5),
    ("400M_math500", "zgcagi/Recurloop-400M", "math500", 17.60, 3.0),
    ("1.3B_math500", "zgcagi/Recurloop-1.3B", "math500", 41.20, 3.0),
    ("1.3B_gsm8k", "zgcagi/Recurloop-1.3B", "gsm8k", 73.24, 3.0),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_task(label: str, repo: str, task: str, pub: float, tol: float) -> dict:
    out_f = WORK / f"eval_{label}.json"
    cmd = [
        sys.executable, "-m", "evaluation.public_eval",
        "--model", repo, "--task", task, "--output", str(out_f),
    ]
    log(f"=== {label} (published={pub}%, tol=+-{tol}pp) ===")
    log("CMD: " + " ".join(cmd))
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(SRC), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line.rstrip("\n"))
        if len(tail) > 25:
            tail.pop(0)
    rc = proc.wait()
    dt = round(time.time() - t0, 1)
    data = json.loads(out_f.read_text()) if out_f.exists() else None
    acc = data["tasks"][task]["accuracy"] if data and "tasks" in data and task in data["tasks"] else None
    delta = round(acc - pub, 2) if acc is not None else None
    log(f"DONE {label}: rc={rc} elapsed={dt}s acc={acc}% (paper={pub}%, delta={delta}pp)")
    return {
        "rc": rc,
        "elapsed_s": dt,
        "published_pct": pub,
        "tolerance_pp": tol,
        "accuracy": acc,
        "delta_pp": delta,
        "within_tolerance": (abs(delta) <= tol) if delta is not None else None,
        "result": data,
        "tail": tail[-10:],
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    log(f"GPU: {gpu_name} ({vram_gb} GB) | torch={torch.__version__}")
    summary = {
        "paper": "2612.03907",
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "torch": torch.__version__,
        "runs": {},
    }
    OUT.write_text(json.dumps(summary, indent=2))

    for label, repo, task, pub, tol in TASKS:
        summary["runs"][label] = run_task(label, repo, task, pub, tol)
        OUT.write_text(json.dumps(summary, indent=2))

    log("ALL RECURLOOP COLAB TASKS FINISHED!")


if __name__ == "__main__":
    main()
