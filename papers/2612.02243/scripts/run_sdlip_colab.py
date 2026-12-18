#!/usr/bin/env python3
"""Colab T4 (15 GB) reproduction for SdLIP (arXiv:2612.02243).

Evaluates official checkpoint `almoonysl/SdLIP-256px-Qwen3-2B-SI` (README claim: 67.4 on VSI-Bench, ~3 FPS)
using the official `deploy/sdlip_vllm` plugin (FP16 on T4) on `nyu-visionx/VSI-Bench` (full test split).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

SRC = Path("/content/src")
WORK = Path("/content/work")
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / "sdlip_summary.json"
PREDS = WORK / "vsibench_preds.jsonl"

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "deploy"))

MODEL_ID = "almoonysl/SdLIP-256px-Qwen3-2B-SI"
NUM_FRAMES = 16


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_summary(d: dict) -> None:
    OUT.write_text(json.dumps(d, indent=2))


def sample_video_frames(video_path: Path, n_frames: int = NUM_FRAMES) -> list[Image.Image]:
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    total = stream.frames
    if not total or total <= 0:
        # First pass: count packets/frames cheaply without converting to PIL
        total = sum(1 for _ in container.decode(video=0))
        container.close()
        container = av.open(str(video_path))
    if total <= 0:
        container.close()
        return [Image.new("RGB", (256, 256))]
    idxs = set(np.linspace(0, total - 1, num=min(n_frames, total), dtype=int).tolist())
    sampled: list[Image.Image] = []
    for i, frame in enumerate(container.decode(video=0)):
        if i in idxs:
            sampled.append(frame.to_image().convert("RGB"))
            if len(sampled) >= len(idxs):
                break
    container.close()
    return sampled or [Image.new("RGB", (256, 256))]


def extract_mcq_letter(text: str) -> str:
    t = text.strip()
    m = re.search(r"\b([A-D])\b", t)
    if m:
        return m.group(1)
    m2 = re.match(r"^\s*([A-D])[\.\)\:\s]", t, re.I)
    if m2:
        return m2.group(1).upper()
    return t[:1].upper()


def extract_number(text: str) -> float | None:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def mra_score(pred: float | None, gt: float) -> float:
    """Official VSI-Bench Mean Relative Accuracy over thresholds C={0.50..0.95 step 0.05}."""
    if pred is None:
        return 0.0
    if abs(gt) < 1e-9:
        return 1.0 if abs(pred) < 1e-9 else 0.0
    rel_err = abs(pred - gt) / abs(gt)
    hits = sum(1 for c in np.arange(0.50, 0.951, 0.05) if rel_err < (1.0 - c))
    return hits / 10.0


def build_prompt(row: dict, n_imgs: int) -> str:
    vision_tags = "".join(["<|vision_start|><|image_pad|><|vision_end|>\n"] * n_imgs)
    q = row["question"]
    opts = row.get("options")
    if opts and isinstance(opts, list) and len(opts) > 0:
        opt_str = "\n".join(opts)
        user_msg = (
            f"{vision_tags}These are frames of a video.\n"
            f"{q}\n{opt_str}\n"
            "Answer with the option's letter from the given choices directly."
        )
    else:
        user_msg = (
            f"{vision_tags}These are frames of a video.\n"
            f"{q}\n"
            "Please answer the question using a single word or phrase (a numerical value)."
        )
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def download_vsibench(vsi_dir: Path) -> list[dict]:
    vsi_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(hf_hub_download("nyu-visionx/VSI-Bench", "test.jsonl", repo_type="dataset", local_dir=str(vsi_dir)))
    for zname in ("arkitscenes.zip", "scannet.zip", "scannetpp.zip"):
        marker = vsi_dir / f".extracted_{zname}"
        if not marker.exists():
            log(f"Downloading & extracting {zname}...")
            zpath = hf_hub_download("nyu-visionx/VSI-Bench", zname, repo_type="dataset", local_dir=str(vsi_dir))
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(vsi_dir)
            marker.write_text("ok")
            try:
                Path(zpath).unlink()
            except OSError:
                pass
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    log(f"Loaded {len(rows)} VSI-Bench test questions.")
    return rows


def find_video(vsi_dir: Path, row: dict) -> Path | None:
    ds = row.get("dataset", "")
    scene = row.get("scene_name", "")
    for cand in [
        vsi_dir / ds / f"{scene}.mp4",
        vsi_dir / f"{ds}_videos" / f"{scene}.mp4",
        vsi_dir / "videos" / ds / f"{scene}.mp4",
        vsi_dir / f"{scene}.mp4",
    ]:
        if cand.exists():
            return cand
    return None


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | torch={torch.__version__}")

    import sdlip_vllm
    sdlip_vllm.register()
    from vllm import LLM, SamplingParams

    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    summary = {
        "model": MODEL_ID,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "dtype": dtype,
        "num_frames": NUM_FRAMES,
        "paper_readme_ref_vsibench": 67.4,
    }
    save_summary(summary)

    log(f"Loading {MODEL_ID} via official sdlip_vllm (dtype={dtype})...")
    t_load = time.time()
    llm = LLM(
        model=MODEL_ID,
        dtype=dtype,
        max_model_len=16384,
        gpu_memory_utilization=0.88,
        limit_mm_per_prompt={"image": NUM_FRAMES},
        enforce_eager=True,
    )
    load_s = time.time() - t_load
    log(f"Loaded {MODEL_ID} in {load_s:.1f}s")

    # O2: smoke single-image latency check
    dummy = Image.new("RGB", (256, 256), color=(120, 140, 160))
    sp = SamplingParams(max_tokens=32, temperature=0.0)
    smoke_prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this image in one word.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    _ = llm.generate([{"prompt": smoke_prompt, "multi_modal_data": {"image": [dummy]}}], sp)
    t0 = time.perf_counter()
    for _ in range(5):
        out = llm.generate([{"prompt": smoke_prompt, "multi_modal_data": {"image": [dummy]}}], sp)
    fps = 5.0 / (time.perf_counter() - t0)
    summary["o2_load_and_fps"] = {
        "load_s": round(load_s, 1),
        "smoke_text": out[0].outputs[0].text.strip(),
        "single_image_fps": round(fps, 2),
    }
    log(f"O2 smoke OK: fps={fps:.2f}, output={out[0].outputs[0].text.strip()!r}")
    save_summary(summary)

    # O1: VSI-Bench full evaluation
    vsi_dir = WORK / "vsibench"
    rows = download_vsibench(vsi_dir)
    # Build video path index once
    video_index: dict[str, Path] = {}
    for p in vsi_dir.rglob("*.mp4"):
        video_index[p.stem] = p
    log(f"Indexed {len(video_index)} mp4 videos.")

    # Group questions by scene_name so each video is decoded only once!
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_scene[r["scene_name"]].append(r)

    cat_scores: dict[str, list[float]] = defaultdict(list)
    total_done = 0
    missing_videos = 0
    t_eval = time.time()

    with PREDS.open("w", encoding="utf-8") as fout:
        for s_idx, (scene, qlist) in enumerate(sorted(by_scene.items()), 1):
            vpath = video_index.get(scene)
            if vpath is None:
                missing_videos += len(qlist)
                continue
            frames = sample_video_frames(vpath, NUM_FRAMES)
            reqs = [
                {
                    "prompt": build_prompt(r, len(frames)),
                    "multi_modal_data": {"image": frames},
                }
                for r in qlist
            ]
            outs = llm.generate(reqs, sp)
            for r, o in zip(qlist, outs):
                pred_text = o.outputs[0].text.strip()
                gt = str(r["ground_truth"]).strip()
                cat = r["question_type"]
                if r.get("options"):
                    pred_ans = extract_mcq_letter(pred_text)
                    score = 1.0 if pred_ans == gt.upper() else 0.0
                else:
                    pred_ans = extract_number(pred_text)
                    score = mra_score(pred_ans, float(gt))
                cat_scores[cat].append(score)
                total_done += 1
                fout.write(json.dumps({
                    "id": r.get("id"), "scene": scene, "type": cat,
                    "gt": gt, "pred_raw": pred_text, "pred": pred_ans, "score": score,
                }) + "\n")
            fout.flush()

            if s_idx % 10 == 0 or s_idx == len(by_scene):
                per_cat = {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(cat_scores.items())}
                avg = round(float(np.mean(list(per_cat.values()))), 2) if per_cat else 0.0
                summary["o1_vsibench"] = {
                    "scenes_done": s_idx,
                    "scenes_total": len(by_scene),
                    "questions_done": total_done,
                    "questions_total": len(rows),
                    "missing_videos": missing_videos,
                    "avg_pct": avg,
                    "per_category": per_cat,
                    "elapsed_s": round(time.time() - t_eval, 1),
                }
                save_summary(summary)
                log(f"Scene {s_idx}/{len(by_scene)} | Q {total_done}/{len(rows)} | VSI-Bench avg={avg:.2f}% | {per_cat}")

    log("ALL SDLIP VSI-BENCH EVALUATIONS FINISHED!")


if __name__ == "__main__":
    main()
