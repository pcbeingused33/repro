#!/usr/bin/env python3
"""ICDAR Series only, AR+CTC, with the word adapter YesianRohn posted in OpenOCRv2#3."""
import json, re, subprocess, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

ROOT = Path("/tmp/OpenOCRv2-Eval")
BENCH = ROOT / "benchmarks"
REPO = "Yesianrohn/OpenOCRv2"
WORD_LEVEL = {"icdar2013", "icdar2015", "hiertext"}


def icdar_regions(result, subset):
    regions = []
    for r in result["regions"]:
        text = r["text"].strip()
        if not text:
            continue
        quad = np.asarray(r["quad"], dtype=np.float64)
        spans = list(re.finditer(r"\S+", text))
        if subset not in WORD_LEVEL or len(spans) == 1:
            regions.append({"polygon": quad.tolist(), "text": text})
            continue
        tl, tr, br, bl = quad
        w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        if h >= 1.5 * w:
            tl, tr, br, bl = tr, br, bl, tl
        for m in spans:
            a, b = m.start() / len(text), m.end() / len(text)
            word = np.stack([tl + a * (tr - tl), tl + b * (tr - tl),
                             bl + b * (br - bl), bl + a * (br - bl)])
            regions.append({"polygon": word.tolist(), "text": m.group()})
    return regions


def load(sub):
    return AutoModel.from_pretrained(REPO, subfolder=sub, trust_remote_code=True,
                                     local_files_only=True).to("cuda").eval()


det = load("det")
with (BENCH / "inputs.jsonl").open(encoding="utf-8-sig") as f:
    items = [i for i in map(json.loads, filter(str.strip, f)) if i["benchmark_id"] == "icdar_series"]
for v in ("ar", "ctc"):
    rec = load(f"rec_{v}")
    preds = Path(f"/logs/preds_icdar_words_{v}.jsonl")  # kept in logs/, not tmp/
    with preds.open("w", encoding="utf-8") as out:
        for n, item in enumerate(items, 1):
            with Image.open(BENCH / item["image_path"]) as src:
                image = np.asarray(src.convert("RGB"))
            with torch.inference_mode():
                result = det.ocr(image, rec)
            out.write(json.dumps({
                "benchmark_id": "icdar_series", "sample_id": str(item["sample_id"]),
                "model_name": f"OpenOCRv2-{v.upper()}", "prediction": "\n".join(result.get("text", [])),
                "regions": icdar_regions(result, item["subset"]),
            }, ensure_ascii=False) + "\n")
            if n % 250 == 0:
                print(v, n, len(items), flush=True)
    subprocess.run([sys.executable, str(ROOT / "evaluation/evaluate.py"), "--data-root", str(BENCH),
                    "--benchmark", "icdar_series", "--predictions", str(preds),
                    "--output", f"/logs/scores_icdar_words_{v}.json"], cwd=ROOT, check=True)
