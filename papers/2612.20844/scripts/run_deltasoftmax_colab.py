#!/usr/bin/env python3
"""Colab GPU runner for Delta-Softmax Attention (arXiv:2612.20844) O1 & O2."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


SRC_DIR = Path("/content/src")
LOGS_DIR = Path("/content/logs")


def run_cmd(cmd: list[str], log_name: str, env_extra: dict | None = None) -> tuple[int, str, float]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(SRC_DIR),
        capture_output=True,
        text=True,
        env=env,
    )
    elapsed = round(time.time() - t0, 2)
    combined = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (LOGS_DIR / log_name).write_text(combined)
    print(f"[{log_name}] rc={proc.returncode} ({elapsed}s)", flush=True)
    return proc.returncode, proc.stdout, elapsed


def parse_last_json(text: str):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except Exception:
        return None


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU is required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    print(f"[env] GPU={gpu_name} ({vram_gb} GB), torch={torch.__version__}", flush=True)

    summary = {
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "o2_pytest": {},
        "o2_smoke": {},
        "o2_generate": {},
        "o1_profile_262k": {},
    }

    def save() -> None:
        (LOGS_DIR / "deltasoftmax_summary.json").write_text(json.dumps(summary, indent=2))

    # O2a: pytest -q
    rc, out, dt = run_cmd([sys.executable, "-m", "pytest", "-q"], "o2_pytest.out")
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    summary["o2_pytest"] = {
        "returncode": rc,
        "elapsed_s": dt,
        "summary_line": lines[-1] if lines else "",
    }
    save()

    # O2b: --mode smoke on CUDA
    rc, out, dt = run_cmd(
        [sys.executable, "scripts/demo_qwen35_9b_deltasoftmax.py", "--mode", "smoke", "--device", "cuda"],
        "o2_smoke.out",
    )
    summary["o2_smoke"] = {
        "returncode": rc,
        "elapsed_s": dt,
        "report": parse_last_json(out),
    }
    save()

    # O2c: --mode generate --pool-mb 640 --max-new-tokens 128
    rc, out, dt = run_cmd(
        [
            sys.executable,
            "scripts/demo_qwen35_9b_deltasoftmax.py",
            "--mode",
            "generate",
            "--device",
            "cuda",
            "--pool-mb",
            "640",
            "--max-new-tokens",
            "128",
        ],
        "o2_generate_640mb.out",
    )
    parts = out.split("--- Active Memory Telemetry ---")
    reply_text = parts[0].strip() if parts else ""
    telemetry = parse_last_json(parts[1]) if len(parts) > 1 else None
    summary["o2_generate"] = {
        "returncode": rc,
        "elapsed_s": dt,
        "reply_chars": len(reply_text),
        "reply_preview": reply_text[:400],
        "telemetry": telemetry,
    }
    save()

    # O1: profile-262k
    regimes = [
        ("o1a_640mb", "640"),
        ("o1b_2048mb", "2048"),
    ]
    if vram_gb >= 32.0:
        regimes.append(("o1c_unlim", "0"))
    else:
        summary["o1_profile_262k"]["o1c_unlim"] = {
            "skipped": True,
            "reason": f"GPU VRAM {vram_gb} GB < 32 GB threshold for unlimited 262K regime",
        }
        save()

    for key, pool_mb in regimes:
        print(f"\n=== Running {key} (pool_mb={pool_mb}) ===", flush=True)
        rc, out, dt = run_cmd(
            [
                sys.executable,
                "scripts/demo_qwen35_9b_deltasoftmax.py",
                "--mode",
                "profile-262k",
                "--device",
                "cuda",
                "--pool-mb",
                pool_mb,
                "--kv-dtype",
                "bf16",
                "--lengths",
                "4096,16384,32768,65536,131072,196608,262144",
            ],
            f"{key}.out",
        )
        parsed = parse_last_json(out)
        summary["o1_profile_262k"][key] = {
            "returncode": rc,
            "elapsed_s": dt,
            "pool_mb": float(pool_mb),
            "result": parsed,
        }
        if parsed:
            p262 = parsed["points"][-1]
            print(
                f"  [{key}] slope={parsed['marginal_bytes_per_tok']} B/tok, "
                f"active_slope={parsed['marginal_active_bytes_per_tok']} B/tok, "
                f"262K alloc={p262['allocated_state_mb']} MB, "
                f"active={p262['active_state_mb']} MB, "
                f"decode={p262['decode_tok_per_s']} tok/s",
                flush=True,
            )
        save()

    print("\n[DONE] Saved /content/logs/deltasoftmax_summary.json", flush=True)


if __name__ == "__main__":
    main()
