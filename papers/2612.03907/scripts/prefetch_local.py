#!/usr/bin/env python3
"""Prefetch official Recurloop checkpoints & public HF datasets into shared /cache (run with caja --red)."""
import json
import sys
import time
from pathlib import Path
from huggingface_hub import snapshot_download
from datasets import load_dataset

MODELS = [
    ("113M", "zgcagi/Recurloop-113M"),
    ("400M", "zgcagi/Recurloop-400M"),
    ("1.3B", "zgcagi/Recurloop-1.3B"),
]

# Read exact pinned revisions from repo's checkpoints.json
ckpts = json.loads(Path("/work/recurloop/checkpoints.json").read_text())

for scale, repo in MODELS:
    rev = ckpts[scale]["revision"]
    t0 = time.time()
    print(f"[prefetch] Downloading {repo}@{rev[:10]} ...", flush=True)
    snapshot_download(
        repo,
        revision=rev,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "provenance.json"],
    )
    print(f"[prefetch] Done {scale} in {time.time()-t0:.1f}s", flush=True)

print("[prefetch] Downloading HF benchmark datasets ...", flush=True)
for name, cfg, split in [
    ("allenai/openbookqa", "main", "test"),
    ("allenai/ai2_arc", "ARC-Challenge", "test"),
    ("allenai/ai2_arc", "ARC-Challenge", "train"),
    ("allenai/winogrande", "winogrande_xl", "validation"),
    ("allenai/winogrande", "winogrande_xl", "train_xl"),
    ("HuggingFaceH4/MATH-500", None, "test"),
    ("openai/gsm8k", "main", "test"),
]:
    t0 = time.time()
    try:
        if cfg is not None:
            load_dataset(name, cfg, split=split)
        else:
            load_dataset(name, split=split)
        print(f"[prefetch] Dataset {name} ({cfg}/{split}) OK in {time.time()-t0:.1f}s", flush=True)
    except Exception as e:
        print(f"[prefetch] WARN {name} ({cfg}/{split}): {e}", flush=True)

print("[prefetch] ALL PREFETCH COMPLETE!", flush=True)
