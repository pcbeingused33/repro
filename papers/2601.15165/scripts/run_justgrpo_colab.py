#!/usr/bin/env python3
"""Colab A100 driver for JustGRPO (arXiv:2601.15165) running unmodified LeapLabTHU/JustGRPO eval.py."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import torch

SRC = Path("/content/src")
WORK = Path("/content/work")
EVAL_OUT = WORK / "EvalResult"
SUMMARY_PATH = WORK / "justgrpo_summary.json"

BENCHMARKS = [
    ("math500", "nzl-thu/LLaDA-Instruct-JustGRPO-Math500", 45.1, 2.0, 500),
    ("mbpp", "nzl-thu/LLaDA-Instruct-JustGRPO-Code", 52.4, 2.0, 500),
    ("gsm8k", "nzl-thu/LLaDA-Instruct-JustGRPO-GSM8K", 89.1, 1.5, 1319),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_benchmark(task: str, ckpt: str, pub: float, tol: float, expected_n: int, port: int) -> dict:
    log(f"=== Running {task} with {ckpt} (published={pub}%, tol=+-{tol}pp) ===")
    cmd = [
        "torchrun",
        "--nproc-per-node=1",
        f"--master_port={port}",
        "eval.py",
        "--task", task,
        "--ckpt_path", ckpt,
        "--output", str(EVAL_OUT),
        "--batch_size", "1",
        "--gen_length", "256",
        "--steps", "256",
        "--block_length", "32",
        "--seed", "113",
    ]
    log("CMD: " + " ".join(cmd))
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, cwd=str(SRC), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line.rstrip("\n"))
        if len(tail) > 40:
            tail.pop(0)
    rc = proc.wait()
    dt = round(time.time() - t0, 1)

    eval_json_path = EVAL_OUT / f"{task}-len256-blk32-step256" / "evaluation_log.json"
    eval_data = None
    if eval_json_path.exists():
        eval_data = json.loads(eval_json_path.read_text())

    score_pct = None
    if eval_data:
        if "accuracy" in eval_data and eval_data["accuracy"] is not None:
            score_pct = round(float(eval_data["accuracy"]) * 100.0, 2)
        elif "pass@1" in eval_data and eval_data["pass@1"] is not None:
            score_pct = round(float(eval_data["pass@1"]) * 100.0, 2)

    delta_pp = round(score_pct - pub, 2) if score_pct is not None else None
    log(f"DONE {task}: rc={rc} elapsed={dt}s score={score_pct}% (paper={pub}%, delta={delta_pp}pp)")
    return {
        "task": task,
        "ckpt_path": ckpt,
        "expected_n": expected_n,
        "published_pct": pub,
        "tolerance_pp": tol,
        "rc": rc,
        "elapsed_s": dt,
        "score_pct": score_pct,
        "delta_pp": delta_pp,
        "within_tolerance": (abs(delta_pp) <= tol) if delta_pp is not None else None,
        "evaluation_log": eval_data,
        "tail": tail[-15:],
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    log(f"GPU: {gpu_name} ({vram_gb} GB) | torch={torch.__version__}")

    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text())
        summary["gpu_resumed"] = gpu_name
        summary["vram_gb_resumed"] = vram_gb
        summary["torch_resumed"] = torch.__version__
        summary.setdefault("benchmarks", {})
        log(f"Loaded existing summary with benchmarks: {list(summary['benchmarks'].keys())}")
    else:
        summary = {
            "paper": "2601.15165",
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "torch": torch.__version__,
            "benchmarks": {},
        }
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    for i, (task, ckpt, pub, tol, expected_n) in enumerate(BENCHMARKS):
        existing = summary["benchmarks"].get(task)
        if existing and existing.get("rc") == 0 and existing.get("score_pct") is not None:
            log(f"=== SKIP {task} (already completed: score={existing.get('score_pct')}%) ===")
            continue
        res = run_benchmark(task, ckpt, pub, tol, expected_n, port=29510 + i)
        summary["benchmarks"][task] = res
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    log("ALL JUSTGRPO BENCHMARKS FINISHED!")


if __name__ == "__main__":
    main()
