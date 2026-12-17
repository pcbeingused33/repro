#!/usr/bin/env python3
"""Colab L4 driver for ScreenSpot-Efficiency (arXiv:2611.41659).
Runs unmodified official run_test.py against local vllm serve configured with exact
models.json serve_args for:
  O3: run_test.py --check-inputs (9,160 tasks)
  O1: gui_owl_2B_instruct (mPLUG/GUI-Owl-1.5-2B-Instruct, native) on full SS-E (--runs 1)
  O2: gui_owl_4B_instruct (mPLUG/GUI-Owl-1.5-4B-Instruct, native) on full SS-E (--runs 1)
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

SRC = Path("/content/src")
WORK = Path("/content/work")
DATA_DIR = WORK / "sse_data"
CKPT_ROOT = WORK / "ckpts"
OUT = WORK / "sse_summary.json"

MODELS_TO_RUN = [
    ("O1_gui_owl_2B", "gui_owl_2B_instruct", "native", {"Acc-S": 21.8, "Acc": 15.0, "Time": 1.16, "H-GATE": 30.4, "ref_gpu": "RTX 3090 (Table 3)"}),
    ("O2_gui_owl_4B", "gui_owl_4B_instruct", "native", {"Acc-S": 21.8, "Acc": 14.6, "Time": 0.49, "H-GATE": 34.9, "ref_gpu": "H200 (Table 2)"}),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_summary(summary: dict) -> None:
    OUT.write_text(json.dumps(summary, indent=2))


def load_model_config(model: str, mode: str) -> dict:
    configs = json.loads((SRC / "models.json").read_text())
    for c in configs:
        if c["model"] == model and c["mode"] == mode:
            return c
    raise ValueError(f"Config not found for {model} / {mode}")


def wait_for_vllm(url: str, proc: subprocess.Popen, timeout_s: int = 420) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)


def summarize_jsonl(jsonl_path: Path) -> dict:
    if not jsonl_path.exists():
        return {"n_records": 0}
    n = 0
    correct = 0
    spatial = 0
    lat_sum = 0.0
    within_human = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n += 1
            if rec.get("correct"):
                correct += 1
                if rec.get("latency_ms", 1e18) <= rec.get("human_mean_ms", 0):
                    within_human += 1
            if rec.get("spatial_correct"):
                spatial += 1
            lat_sum += float(rec.get("latency_ms", 0.0))
    if n == 0:
        return {"n_records": 0}
    return {
        "n_records": n,
        "acc_pct": round(100.0 * correct / n, 3),
        "acc_s_pct": round(100.0 * spatial / n, 3),
        "mean_latency_s": round((lat_sum / n) / 1000.0, 4),
        "acc_at_human_pct": round(100.0 * within_human / n, 3),
    }


def run_one_model(key: str, model: str, mode: str, paper_ref: dict, summary: dict) -> dict:
    cfg = load_model_config(model, mode)
    ckpt_repo = cfg["checkpoint"]
    ckpt_dir = CKPT_ROOT / model
    log(f"=== {key}: Downloading {ckpt_repo} -> {ckpt_dir} ===")
    t_dl = time.time()
    snapshot_download(repo_id=ckpt_repo, local_dir=str(ckpt_dir))
    log(f"Downloaded {ckpt_repo} in {time.time() - t_dl:.1f}s")

    extras = [
        v.replace("{code}", str(SRC)).replace("{checkpoint}", str(ckpt_dir.resolve()))
        for v in cfg["serve_args"]
    ]
    vllm_bin = str(Path(sys.executable).parent / "vllm")
    vllm_cmd = [
        vllm_bin, "serve", str(ckpt_dir.resolve()),
        "--host", "127.0.0.1",
        "--port", "8000",
        "--served-model-name", model,
        "--tensor-parallel-size", "1",
        "--max-num-seqs", "1",
        "--gpu-memory-utilization", "0.88",
        *extras,
    ]
    vllm_log = WORK / f"vllm_{model}.log"
    log("Starting vLLM: " + " ".join(vllm_cmd))
    with vllm_log.open("w") as vf:
        srv = subprocess.Popen(
            vllm_cmd, cwd=str(SRC), stdout=vf, stderr=subprocess.STDOUT, start_new_session=True
        )

    out_jsonl = WORK / f"{model}_sse.jsonl"
    if out_jsonl.exists():
        out_jsonl.unlink()

    try:
        if not wait_for_vllm("http://127.0.0.1:8000/v1/models", srv, timeout_s=480):
            tail = vllm_log.read_text(errors="replace").splitlines()[-30:]
            raise RuntimeError(f"vLLM failed to start for {model}:\n" + "\n".join(tail))
        log(f"vLLM ready for {model}!")

        client_cmd = [
            sys.executable, "-u", str(SRC / "run_test.py"),
            "--benchmark", "sse",
            "--data-dir", str(DATA_DIR),
            "--model", model,
            "--mode", mode,
            "--checkpoint", str(ckpt_dir.resolve()),
            "--endpoint", "http://127.0.0.1:8000/v1",
            "--served-model-name", model,
            "--runs", "1",
            "--output", str(out_jsonl),
        ]
        log("Running client: " + " ".join(client_cmd))
        t0 = time.time()
        client_log = WORK / f"client_{model}.log"
        stdout_lines: list[str] = []
        with client_log.open("w") as cf:
            cproc = subprocess.Popen(
                client_cmd, cwd=str(SRC), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            last_hb = time.time()
            # Background heartbeat while run_test.py streams JSONL
            while cproc.poll() is None:
                if time.time() - last_hb >= 60:
                    prog = summarize_jsonl(out_jsonl)
                    el = round(time.time() - t0, 1)
                    log(f"[{key}] progress: {prog.get('n_records', 0)}/9160 | Acc-S={prog.get('acc_s_pct')}% Acc={prog.get('acc_pct')}% lat={prog.get('mean_latency_s')}s | {el}s")
                    summary["runs"][key] = {
                        "status": "running",
                        "model": model,
                        "checkpoint": ckpt_repo,
                        "paper_ref": paper_ref,
                        "elapsed_s": el,
                        "progress": prog,
                    }
                    save_summary(summary)
                    last_hb = time.time()
                time.sleep(2)
            assert cproc.stdout is not None
            rem = cproc.stdout.read()
            cf.write(rem)
            stdout_lines = rem.strip().splitlines()
            rc = cproc.wait()
        dt = round(time.time() - t0, 1)
        prog = summarize_jsonl(out_jsonl)
        official_metrics = []
        for l in stdout_lines:
            l = l.strip()
            if l.startswith("{") and l.endswith("}"):
                try:
                    official_metrics.append(json.loads(l))
                except Exception:
                    pass
        log(f"DONE {key}: rc={rc} elapsed={dt}s prog={prog} official={official_metrics}")
        return {
            "status": "done" if rc == 0 else f"failed_rc_{rc}",
            "rc": rc,
            "model": model,
            "checkpoint": ckpt_repo,
            "paper_ref": paper_ref,
            "elapsed_s": dt,
            "jsonl_summary": prog,
            "official_run_test_output": official_metrics,
            "tail": stdout_lines[-10:],
        }
    finally:
        stop_proc(srv)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        torch.cuda.empty_cache()


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    log(f"GPU: {gpu_name} ({vram_gb} GB) | torch={torch.__version__}")

    summary: dict = {
        "paper": "2611.41659",
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "torch": torch.__version__,
        "o3_check_inputs": None,
        "runs": {},
    }
    save_summary(summary)

    log("=== Downloading DDAI-D/ScreenSpot-Efficiency dataset snapshot ===")
    t_ds = time.time()
    snapshot_download(
        repo_id="DDAI-D/ScreenSpot-Efficiency",
        repo_type="dataset",
        local_dir=str(DATA_DIR),
    )
    log(f"Dataset ready in {time.time() - t_ds:.1f}s")

    log("=== O3: run_test.py --check-inputs ===")
    chk = subprocess.run(
        [sys.executable, str(SRC / "run_test.py"), "--check-inputs", "--benchmark", "sse", "--data-dir", str(DATA_DIR)],
        cwd=str(SRC), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    log(f"check-inputs rc={chk.returncode}: {chk.stdout.strip()}")
    summary["o3_check_inputs"] = {"rc": chk.returncode, "output": chk.stdout.strip()}
    save_summary(summary)

    for key, model, mode, paper_ref in MODELS_TO_RUN:
        try:
            res = run_one_model(key, model, mode, paper_ref, summary)
            summary["runs"][key] = res
            save_summary(summary)
        except Exception as e:
            log(f"ERROR in {key}: {e}")
            summary["runs"][key] = {"status": "error", "error": str(e), "model": model, "paper_ref": paper_ref}
            save_summary(summary)

    log("ALL 2611.41659 RUNS FINISHED!")


if __name__ == "__main__":
    main()
