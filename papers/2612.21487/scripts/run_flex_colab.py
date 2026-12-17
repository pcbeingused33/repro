#!/usr/bin/env python3
"""Colab L4 driver for FLEx: Thanks for Failing (arXiv:2612.21487, Meta FAIR).
Runs unmodified scripts/core/run_eval.py on Qwen/Qwen3-4B:
  O1: IFBench (300 tasks, seed=42, k=8, temp=0.7, max_tokens=4096, max_model_len=32768, rope=2.0)
      across all 3 engine-matched arms:
        - O1a: flex8 (--flex_lambda 0.8 --flex_alpha 1e-5)  [paper: 46.00%]
        - O1b: pass8 --force_flex_engine                     [paper: 44.00%]
        - O1c: rev8  --force_flex_engine                     [paper: 36.83%]
  O2: AIME 2025 (30 problems x 5 seeds 42..46, max_tokens=16384, max_model_len=163840, rope=4.0)
      if max_model_len=163840 fits in 22 GB L4 KV cache.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

SRC = Path("/content/src")
WORK = Path("/content/work")
MODELS_DIR = WORK / "models"
RESULTS_ROOT = WORK / "results"
OUT = WORK / "flex_summary.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_summary(summary: dict) -> None:
    OUT.write_text(json.dumps(summary, indent=2))


def run_arm(tag: str, eval_name: str, mode: str, seed: int, extra_args: list[str], model_dir: Path) -> dict:
    env = dict(os.environ)
    env["FLEX_ROOT"] = str(SRC)
    env["MODELS_DIR"] = str(MODELS_DIR)
    env["RESULTS_ROOT"] = str(RESULTS_ROOT)
    env["IFBENCH_DIR"] = str(SRC / "IFBench")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONHASHSEED"] = "0"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"

    cmd = [
        sys.executable,
        str(SRC / "scripts/core/run_eval.py"),
        "--model", str(model_dir),
        "--model_name", "Qwen3-4B",
        "--eval", eval_name,
        "--temp", "0.7",
        "--k", "8",
        "--seed", str(seed),
        "--mode", mode,
        "--tp", "1",
        *extra_args,
    ]
    log(f"=== Running {tag}: {' '.join(cmd)} ===")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, cwd=str(SRC), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line.rstrip("\n"))
        if len(tail) > 30:
            tail.pop(0)
    rc = proc.wait()
    dt = round(time.time() - t0, 1)

    # Locate newest summary.json under RESULTS_ROOT/Qwen3-4B/<eval_name>
    eval_root = RESULTS_ROOT / "Qwen3-4B" / eval_name
    summaries = sorted(eval_root.rglob("summary.json"), key=lambda p: p.stat().st_mtime) if eval_root.exists() else []
    summary_data = None
    summary_path = None
    if summaries:
        summary_path = str(summaries[-1])
        try:
            summary_data = json.loads(summaries[-1].read_text())
        except Exception:
            summary_data = None

    log(f"DONE {tag}: rc={rc} elapsed={dt}s summary_path={summary_path} summary={summary_data}")
    return {
        "tag": tag,
        "eval": eval_name,
        "mode": mode,
        "seed": seed,
        "rc": rc,
        "elapsed_s": dt,
        "summary_path": summary_path,
        "summary": summary_data,
        "tail": tail[-15:],
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    log(f"GPU: {gpu_name} ({vram_gb} GB) | torch={torch.__version__} cuda={torch.version.cuda}")

    summary: dict = json.loads(OUT.read_text()) if OUT.exists() else {
        "paper": "2612.21487",
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "o1_ifbench": {},
        "o2_aime25": {},
    }
    save_summary(summary)

    model_dir = MODELS_DIR / "Qwen3-4B"
    if not (model_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        log("=== Downloading Qwen/Qwen3-4B ===")
        t0 = time.time()
        snapshot_download("Qwen/Qwen3-4B", local_dir=str(model_dir))
        log(f"Downloaded Qwen/Qwen3-4B in {time.time() - t0:.1f}s")

    # O1: IFBench (300 tasks, seed=42, exact REPRODUCE.md flags)
    ifbench_common = ["--max_model_len", "32768", "--max_tokens", "4096", "--rope_scaling_factor", "2.0"]
    o1_arms = [
        ("o1a_flex8", "flex8", ["--flex_lambda", "0.8", "--flex_alpha", "1e-5", *ifbench_common], 46.00),
        ("o1b_pass8", "pass8", ["--force_flex_engine", *ifbench_common], 44.00),
        ("o1c_rev8", "rev8", ["--force_flex_engine", *ifbench_common], 36.83),
    ]
    for key, mode, extra, pub in o1_arms:
        if summary["o1_ifbench"].get(key, {}).get("rc") == 0:
            log(f"=== SKIP {key} (already completed) ===")
            continue
        res = run_arm(key, "ifbench_test", mode, 42, extra, model_dir)
        res["published_pct"] = pub
        res["tolerance_pp"] = 4.0
        summary["o1_ifbench"][key] = res
        save_summary(summary)

    # O2: AIME 2025 (attempt seed=42 flex8 first to verify 163840 KV cache fits on 22 GB L4)
    aime_common = ["--max_model_len", "163840", "--max_tokens", "16384", "--rope_scaling_factor", "4.0"]
    probe = run_arm("o2_probe_flex8_s42", "aime25", "flex8", 42, ["--flex_lambda", "0.8", "--flex_alpha", "0.001", *aime_common], model_dir)
    summary["o2_aime25"]["flex8_s42"] = probe
    save_summary(summary)
    if probe["rc"] == 0:
        for seed in (43, 44, 45, 46):
            r = run_arm(f"o2_flex8_s{seed}", "aime25", "flex8", seed, ["--flex_lambda", "0.8", "--flex_alpha", "0.001", *aime_common], model_dir)
            summary["o2_aime25"][f"flex8_s{seed}"] = r
            save_summary(summary)
        for seed in (42, 43, 44, 45, 46):
            r = run_arm(f"o2_pass8_s{seed}", "aime25", "pass8", seed, ["--force_flex_engine", *aime_common], model_dir)
            summary["o2_aime25"][f"pass8_s{seed}"] = r
            save_summary(summary)
        for seed in (42, 43, 44, 45, 46):
            r = run_arm(f"o2_rev8_s{seed}", "aime25", "rev8", seed, ["--force_flex_engine", *aime_common], model_dir)
            summary["o2_aime25"][f"rev8_s{seed}"] = r
            save_summary(summary)
    else:
        log("O2 AIME25 probe did not succeed (likely max_model_len=163840 KV cache > 22 GB L4); stopping cleanly after O1.")

    log("ALL 2612.21487 COLAB L4 EXPERIMENTS FINISHED!")


if __name__ == "__main__":
    main()
