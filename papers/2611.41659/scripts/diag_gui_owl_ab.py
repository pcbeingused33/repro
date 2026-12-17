#!/usr/bin/env python3
"""Diagnostic A/B test on live vLLM server for ScreenSpot-Efficiency (2611.41659).
Tests unmodified GUI-Owl native prompt on the first N single-point SS-E samples with
sequential=False, isolating the effect of video_test.py's unconditional
`sequential = family in SEQUENTIAL` (<FINAL> wrapper).
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/content/src")

import video_test
from family import make_agent
from run_test import Service
from hf_samples import read_hf_samples


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "gui_owl_2B_instruct"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(f"/content/work/diag_{model}_noseq.json")

    configs = json.loads(Path("/content/src/models.json").read_text())
    cfg = next(c for c in configs if c["model"] == model and c["mode"] == "native")
    agent = make_agent(cfg, checkpoint=Path(f"/content/work/ckpts/{model}"), static=False)
    request = Service("http://127.0.0.1:8000/v1", model, cfg)

    samples = read_hf_samples(Path("/content/work/sse_data"))
    orig_eval = video_test.evaluate_video
    results = []
    t0 = time.time()
    for sample in samples:
        task = video_test.VideoTask(sample.annotation, sample_id=sample.id)
        if task.behavior not in ("point", "window_point"):
            continue
        old_seq = video_test.SEQUENTIAL
        try:
            video_test.SEQUENTIAL = set()
            rec = orig_eval(sample, agent, request, cfg)
        finally:
            video_test.SEQUENTIAL = old_seq
        rec["behavior"] = task.behavior
        results.append(rec)
        if len(results) % 5 == 0:
            sp = sum(1 for r in results if r["spatial_correct"])
            co = sum(1 for r in results if r["correct"])
            lat = sum(r["latency_ms"] for r in results) / len(results) / 1000.0
            print(f"[{len(results)}/{limit}] single no-<FINAL>: Acc-S={100*sp/len(results):.1f}% Acc={100*co/len(results):.1f}% lat={lat:.2f}s", flush=True)
        if len(results) >= limit:
            break

    summary = {
        "model": model,
        "n_single_point": len(results),
        "elapsed_s": round(time.time() - t0, 1),
        "acc_s_pct": round(100.0 * sum(r["spatial_correct"] for r in results) / max(1, len(results)), 2),
        "acc_pct": round(100.0 * sum(r["correct"] for r in results) / max(1, len(results)), 2),
        "mean_lat_s": round(sum(r["latency_ms"] for r in results) / max(1, len(results)) / 1000.0, 3),
        "req_statuses": dict(Counter(req["status"] for r in results for req in r["requests"])),
        "verdicts": dict(Counter(r["verdict"] for r in results)),
        "sample_answers": [
            {"id": r["sample_id"], "verdict": r["verdict"], "lat_ms": round(r["latency_ms"], 1), "ans0": r["requests"][0]["answer"][:180]}
            for r in results[:10]
        ],
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print("DONE_DIAG", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
