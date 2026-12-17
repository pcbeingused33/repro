#!/usr/bin/env python3
"""Diagnostic script: proportional whitespace word-splitting on word-level ICDAR Series tasks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


WORD_LEVEL_SUBSETS = {"icdar2013", "icdar2015", "hiertext"}


def split_region_words(reg: dict) -> list[dict]:
    text = reg["text"]
    words = text.split()
    if len(words) <= 1:
        return [reg]
    pts = reg["polygon"]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    total_len = len(text)
    if total_len == 0:
        return [reg]
    out = []
    pos = 0
    for w in words:
        idx = text.find(w, pos)
        if idx < 0:
            idx = pos
        f0 = idx / total_len
        f1 = (idx + len(w)) / total_len
        pos = idx + len(w)
        if x1 - x0 >= y1 - y0:
            wx0 = x0 + f0 * (x1 - x0)
            wx1 = x0 + f1 * (x1 - x0)
            poly = [[wx0, y0], [wx1, y0], [wx1, y1], [wx0, y1]]
        else:
            wy0 = y0 + f0 * (y1 - y0)
            wy1 = y0 + f1 * (y1 - y0)
            poly = [[x0, wy0], [x1, wy0], [x1, wy1], [x0, wy1]]
        out.append({"polygon": poly, "text": w})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, default=Path("/tmp/OpenOCRv2-Eval"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-preds", type=Path, required=True)
    parser.add_argument("--output-scores", type=Path, required=True)
    args = parser.parse_args()

    bench_dir = args.eval_root / "benchmarks"
    sub_of = {}
    with (bench_dir / "inputs.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            it = json.loads(line)
            if it["benchmark_id"] == "icdar_series":
                sub_of[str(it["sample_id"])] = it["subset"]

    with args.predictions.open(encoding="utf-8") as fin, args.output_preds.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            row = json.loads(line)
            if row["benchmark_id"] != "icdar_series":
                continue
            if sub_of.get(str(row["sample_id"]), "") in WORD_LEVEL_SUBSETS:
                new_regs = []
                for r in row["regions"]:
                    new_regs.extend(split_region_words(r))
                row["regions"] = new_regs
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    subprocess.run(
        [
            sys.executable,
            str(args.eval_root / "evaluation" / "evaluate.py"),
            "--data-root",
            str(bench_dir),
            "--benchmark",
            "icdar_series",
            "--predictions",
            str(args.output_preds),
            "--output",
            str(args.output_scores),
        ],
        cwd=str(args.eval_root),
        check=True,
    )


if __name__ == "__main__":
    main()
