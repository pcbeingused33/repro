#!/usr/bin/env python3
"""Evaluate published Hugging Face Valen-Decision-1.5 releases on frozen public JevBench.

Uses the repository's official `evaluation.jevbench.dataset`, `_upstream.scoring.score_task`,
and `evaluation.jevbench.metrics.summarize_run` unchanged, substituting only the HF release
loader (`AutoModel.from_pretrained(..., trust_remote_code=True)`) used in
`evaluation.visualdecisionbench.evaluate` because `evaluation.jevbench.evaluate` requires
a local training `checkpoint.pt` rather than published HF safetensors.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModel

from evaluation.jevbench._upstream.scoring import score_task
from evaluation.jevbench.dataset import (
    DEFAULT_FILES,
    REVISION,
    load_dataset,
    probabilities,
    to_record,
    write_json,
)
from evaluation.jevbench.metrics import summarize_run
from valen.evaluation.inference import answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn-implementation", default="sdpa")
    args = parser.parse_args()

    tasks, data_manifest = load_dataset(args.dataset, DEFAULT_FILES)
    args.output.mkdir(parents=True, exist_ok=True)

    load_started = time.perf_counter()
    model = AutoModel.from_pretrained(
        Path(args.model),
        trust_remote_code=True,
        dtype="auto",
        attn_implementation=args.attn_implementation,
        local_files_only=True,
    ).to(args.device).eval()
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    load_seconds = time.perf_counter() - load_started

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    compiler = model.make_compiler(media_root=args.dataset, execution="shared_state")

    def synchronize() -> None:
        if args.device.startswith("cuda"):
            torch.cuda.synchronize(args.device)

    records = []
    started = time.perf_counter()
    with torch.inference_mode(), (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for idx, task in enumerate(tasks, 1):
            t0 = time.perf_counter()
            row = {
                "task_id": task.id,
                "family": task.family,
                "split": task.split,
                "group": task.group,
                "tier": data_manifest["tiers"][task.id],
                "type": task.question["type"],
                "model": args.model_name,
                "cost_usd": None,
                "cost_basis": "unmeasured_local_gpu",
                "probs_source": "native",
            }
            try:
                synchronize()
                rec = to_record(task)
                compiled = compiler.compile({"request": rec["request"], "assets": []})
                logits_list = (
                    model.forward_state(compiled)
                    if compiled.inputs is not None
                    else [model(q) for q in compiled.questions]
                )
                synchronize()
                answers = {}
                for q, vals in zip(compiled.questions, logits_list, strict=True):
                    spec = SimpleNamespace(kind=q.kind, keys=q.keys, descriptions=q.descriptions)
                    answers[q.qid] = answer(spec, vals)
                native = probabilities(task, {"answers": answers})
                row.update(
                    score_task(native, task),
                    ok=True,
                    status="ok",
                    latency_s=time.perf_counter() - t0,
                    probs_as_returned=native,
                )
            except Exception as exc:
                row.update(
                    ok=False,
                    status="failed",
                    valid=False,
                    strict_valid=False,
                    renormalized=False,
                    correct=False,
                    predicted=None,
                    probs=None,
                    latency_s=time.perf_counter() - t0,
                    error=f"{type(exc).__name__}: {exc}",
                )
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            records.append(row)
            if idx % 50 == 0 or idx == len(tasks):
                print(
                    json.dumps(
                        {
                            "event": "jevbench_progress",
                            "model": args.model_name,
                            "attempted": idx,
                            "planned": len(tasks),
                            "failures": sum(not r["ok"] for r in records),
                        }
                    ),
                    flush=True,
                )

    report = summarize_run(tasks, records, data_manifest["tiers"])
    report.update(
        model=args.model_name,
        benchmark_revision=REVISION,
        dataset_sha256=data_manifest["canonical_sha256"],
        hardware=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "cpu",
        load_seconds=load_seconds,
        session_evaluation_seconds=time.perf_counter() - started,
        attention=args.attn_implementation,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None,
    )
    write_json(args.output / "metrics.json", report)
    print(
        json.dumps(
            {
                "event": "jevbench_complete",
                "model": args.model_name,
                "accuracy": report.get("accuracy"),
                "brier": report.get("brier_score", report.get("brier")),
                "nll": report.get("nll"),
                "output": str(args.output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
