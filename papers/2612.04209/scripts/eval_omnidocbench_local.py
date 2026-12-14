#!/usr/bin/env python3
"""Evaluate PaddleOCR-VL-1.8 OmniDocBench v1.6 markdown predictions offline using official omnidocbench-eval."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

WORK = Path("/work")
OMNI = WORK / "OmniDocBench"
LOGS = Path("/logs")
TMP = Path("/tmp")


def filter_gt_for_stems(gt_path: Path, stems: set[str], out_path: Path) -> int:
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    kept = []
    for entry in data:
        img_name = os.path.basename(entry.get("page_info", {}).get("image_path", ""))
        if Path(img_name).stem in stems:
            kept.append(entry)
    out_path.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
    return len(kept)


def run_eval_subset(gt_subset: Path, pred_dir: Path, run_name: str, out_json: Path) -> dict:
    cfg_path = TMP / f"cfg_{run_name}.yaml"
    res_dir = TMP / f"res_{run_name}"
    res_dir.mkdir(parents=True, exist_ok=True)
    # Note: Formula CDM requires TeX Live 2025 + ImageMagick 7 + Ghostscript; run Edit_dist, TEDS (incl. TEDS-S) offline in Python
    cfg_text = f"""end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    display_formula:
      metric:
      - Edit_dist
    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: 4
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {gt_subset}
    prediction:
      data_path: {pred_dir}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 180
    match_timeout_sec: 300
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""
    cfg_path.write_text(cfg_text, encoding="utf-8")
    cmd = [sys.executable, str(OMNI / "pdf_validation.py"), "--config", str(cfg_path)]
    print(f"=== Running OmniDocBench eval ({run_name}) ===", flush=True)
    p = subprocess.run(cmd, cwd=str(OMNI), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (LOGS / f"eval_{run_name}.log").write_text(p.stdout, encoding="utf-8")
    print(f"rc={p.returncode}; tail:", flush=True)
    for line in p.stdout.splitlines()[-25:]:
        print(" ", line, flush=True)
    # Collect latest result JSON files produced under OMNI/result
    result_dir = OMNI / "result"
    result_files = sorted(result_dir.glob("*_metric_result.json"), key=lambda x: x.stat().st_mtime)
    metrics = {}
    if result_files:
        latest = result_files[-1]
        metrics = json.loads(latest.read_text(encoding="utf-8"))
        out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"rc": p.returncode, "metrics": metrics}


def main() -> None:
    gt_full = TMP / "OmniDocBench.json"
    pred_root = TMP / "paddleocr_out"
    selected = json.loads((LOGS / "selected_pages.json").read_text(encoding="utf-8"))

    o1_stems = set(selected["o1_stems"])
    o2_stems = set(selected["o2_stems"])

    gt_o1 = TMP / "gt_o1.json"
    gt_o2 = TMP / "gt_o2.json"
    n_o1 = filter_gt_for_stems(gt_full, o1_stems, gt_o1)
    n_o2 = filter_gt_for_stems(gt_full, o2_stems, gt_o2)
    print(f"Filtered GT: O1={n_o1} pages, O2={n_o2} pages", flush=True)

    r_o1 = run_eval_subset(gt_o1, pred_root / "preds_deform_true", "o1_deform_true", LOGS / "metrics_o1_deform_true.json")
    r_o2_t = run_eval_subset(gt_o2, pred_root / "preds_deform_true", "o2_deform_true_50", LOGS / "metrics_o2_deform_true_50.json")
    r_o2_f = run_eval_subset(gt_o2, pred_root / "preds_deform_false_50", "o2_deform_false_50", LOGS / "metrics_o2_deform_false_50.json")

    summary = {
        "n_o1": n_o1,
        "n_o2": n_o2,
        "o1_deform_true": r_o1,
        "o2_deform_true_50": r_o2_t,
        "o2_deform_false_50": r_o2_f,
    }
    (LOGS / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved /logs/eval_summary.json", flush=True)


if __name__ == "__main__":
    main()
