#!/usr/bin/env python3
"""Colab L4 runner for WeMM-Embedding-Omni-0.9B (arXiv:2612.15097).

Stages:
  setup     : install pinned non-torch deps, download text (1.30 GiB) + 4 audio (1.44 GiB), VRAM smoke probe
  audio     : official eval.py on 4 lightweight audio tasks (SpeechCommands, NSynth, CREMA-D, ESC-50)
  longembed : official eval.py on all 6 LongEmbed tasks (O2, BS=1, --max_len 262144)
  text47    : official eval.py on remaining 47/53 MMEB-v3 Text tasks (O1, BS=4 -> fallback BS=1, --max_len 262144)
  mrl       : post-hoc MRL truncation (d=1024, 512, 256) on saved Text embeddings (0 extra GPU passes) + summary JSON
"""

import argparse
import json
import os
import pickle
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import yaml

WORK = Path("/content/wemm_work")
REPO = WORK / "src" / "mmeb_v3_eval"
DATA = Path("/content/data/MMEB-V3")
OUT = Path("/content/out")
MODEL_ID = "tencent/WeMM-Embedding-Omni-0.9B"
V3_REPO = "VLM2Vec/MMEB-V3"
V3_REV = "4a5560b2b64384204b6fea8a82ea986eba51f5aa"

AUDIO_FILES = [
    "audio_tasks/speechcommand-1k.tar",
    "audio_tasks/NSynth.tar",
    "audio_tasks/CREMA-D.tar",
    "audio_tasks/ESC-50.tar",
]
AUDIO_TASKS = ["SpeechCommands", "NSynth", "CREMA-D", "ESC-50"]


def run(cmd, cwd=None, env=None, check=True):
    print(f"\n>>> RUN: {' '.join(map(str, cmd))}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env)
    dt = time.time() - t0
    print(f"<<< EXIT {p.returncode} ({dt:.1f}s)", flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd}")
    return p.returncode


def extract_tar(archive: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tf:
        tf.extractall(dest)


def load_meta() -> dict:
    p = OUT / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_meta(updates: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_meta()
    m.update(updates)
    (OUT / "meta.json").write_text(json.dumps(m, indent=2))


def stage_setup():
    req = REPO / "requirements-omni.txt"
    pkgs = []
    for line in req.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        name = s.split("==")[0].split("<")[0].split(">")[0].strip().lower()
        if name in {"torch", "torchvision", "torchaudio"}:
            continue
        pkgs.append(s)
    run([sys.executable, "-m", "pip", "install", "-q", *pkgs, "flash-linear-attention"])

    # Verify versions + quick VRAM probe loading 0.9B
    probe = f"""
import json, torch, transformers, datasets
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoProcessor

torch.cuda.reset_peak_memory_stats()
mp = snapshot_download({MODEL_ID!r}, local_dir="/content/models/WeMM-Embedding-Omni-0.9B")
cfg = AutoConfig.from_pretrained(mp, trust_remote_code=True, local_files_only=True)
m = AutoModel.from_pretrained(
    mp, trust_remote_code=True, local_files_only=True, config=cfg,
    dtype=torch.bfloat16, attn_implementation="sdpa"
).cuda().eval()
proc = AutoProcessor.from_pretrained(mp, trust_remote_code=True, local_files_only=True, max_token_length=8192)
inp = proc.prepare({{
    "conversations": [{{"from": "human", "value": [{{"type": "text", "text": "Represent this query for retrieval: hello world"}}]}}],
    "media": [],
}})
inp = {{k: v.cuda() if torch.is_tensor(v) else v for k, v in inp.items()}}
with torch.no_grad(), torch.autocast(enabled=True, dtype=torch.bfloat16, device_type="cuda"):
    out = m(**inp, normalize=True).embeddings
peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 3)
import fla
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdr
has_fla = getattr(fla, "__version__", "installed")
info = {{
    "gpu": torch.cuda.get_device_name(0),
    "bf16": torch.cuda.is_bf16_supported(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "datasets": datasets.__version__,
    "fla": has_fla,
    "fla_gdr_active": _fla_gdr is not None,
    "emb_shape": list(out.shape),
    "peak_vram_probe_gb": peak_gb,
    "model_local_path": mp,
}}
print("PROBE_JSON:", json.dumps(info))
with open("{OUT}/probe.json", "w") as f:
    json.dump(info, f, indent=2)
"""
    OUT.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-c", probe])
    save_meta(json.loads((OUT / "probe.json").read_text()))

    # Download data
    from huggingface_hub import hf_hub_download

    DATA.mkdir(parents=True, exist_ok=True)
    text_dir = DATA / "text-tasks"
    if not (text_dir / ".done").exists():
        print("Downloading text_tasks.tar.part-000 (1.30 GiB) ...", flush=True)
        tar_p = Path(hf_hub_download(V3_REPO, "text_tasks/text_tasks.tar.part-000", repo_type="dataset", revision=V3_REV))
        print("Extracting text_tasks ...", flush=True)
        extract_tar(tar_p, DATA)
        (text_dir / ".done").touch()
        try:
            tar_p.resolve().unlink(missing_ok=True)
        except Exception:
            pass

    if os.environ.get("SKIP_AUDIO_DOWNLOAD", "0") != "1":
        audio_dir = DATA / "audio-tasks"
        audio_dir.mkdir(parents=True, exist_ok=True)
        for rel in AUDIO_FILES:
            marker = audio_dir / f".done_{Path(rel).stem}"
            if marker.exists():
                continue
            print(f"Downloading {rel} ...", flush=True)
            tar_p = Path(hf_hub_download(V3_REPO, rel, repo_type="dataset", revision=V3_REV))
            print(f"Extracting {rel} ...", flush=True)
            extract_tar(tar_p, audio_dir)
            marker.touch()
            try:
                tar_p.resolve().unlink(missing_ok=True)
            except Exception:
                pass

    build_yamls()
    run(["df", "-h", "/content"])


def build_yamls():
    cfg_dir = WORK / "cfgs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    full_audio = yaml.safe_load((REPO / "experiments/public/eval/audio.yaml").read_text())
    sub_audio = {k: full_audio[k] for k in AUDIO_TASKS if k in full_audio}
    audio_yaml = cfg_dir / "audio_4tasks.yaml"
    audio_yaml.write_text(yaml.safe_dump(sub_audio, sort_keys=False))

    full_text = yaml.safe_load((REPO / "experiments/public/eval/text.yaml").read_text())
    longembed = {k: v for k, v in full_text.items() if "/LongEmbed/" in k}
    rest_short = {k: v for k, v in full_text.items() if "/LongEmbed/" not in k}
    assert len(longembed) == 6, f"Expected 6 LongEmbed tasks, got {len(longembed)}"
    assert len(rest_short) == 47, f"Expected 47 other text tasks, got {len(rest_short)}"

    le_yaml = cfg_dir / "text_longembed.yaml"
    le_yaml.write_text(yaml.safe_dump(longembed, sort_keys=False))
    rest_yaml = cfg_dir / "text_rest47.yaml"
    rest_yaml.write_text(yaml.safe_dump(rest_short, sort_keys=False))
    return audio_yaml, le_yaml, rest_yaml


def eval_yaml(cfg_path: Path, out_dir: Path, bs: int, max_len: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = load_meta().get("model_local_path") or MODEL_ID
    env = {
        **os.environ,
        "MMEB_V3_DATA_DIR": str(DATA),
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--nproc_per_node=1", "--master_port=29677", "--max_restarts=0",
        "eval.py",
        "--pooling", "last",
        "--normalize", "true",
        "--video_max_frames", "64",
        "--audio_max_seconds", "360",
        "--model_backbone", "wemm_omni",
        "--model_name", model_path,
        "--per_device_eval_batch_size", str(bs),
        "--dataset_config", str(cfg_path),
        "--encode_output_path", str(out_dir),
        "--data_basedir", str(DATA),
    ]
    if max_len is not None:
        cmd += ["--max_len", str(max_len)]
    run(cmd, cwd=REPO, env=env)


def stage_audio():
    audio_yaml, _, _ = build_yamls()
    audio_out = OUT / "audio"
    t0 = time.time()
    eval_yaml(audio_yaml, audio_out, bs=2)
    save_meta({"wall_audio_s": round(time.time() - t0, 1)})
    for pat in ("*_qry", "*_tgt", "*_pred.jsonl"):
        for p in audio_out.rglob(pat):
            p.unlink(missing_ok=True)
    scores = {}
    for sf in sorted(audio_out.rglob("*_score.json")):
        name = str(sf.relative_to(audio_out))[:-len("_score.json")]
        scores[name] = json.loads(sf.read_text())
    (OUT / "audio_4tasks.json").write_text(json.dumps(scores, indent=2))
    print("AUDIO_DONE:", {k: round(v.get("hit@1", 0) * 100, 2) for k, v in scores.items()}, flush=True)


def stage_longembed_fast5():
    _, le_yaml, _ = build_yamls()
    full_le = yaml.safe_load(le_yaml.read_text())
    fast5 = {k: v for k, v in full_le.items() if "narrativeqa" not in k}
    f5_yaml = WORK / "cfgs" / "text_longembed_fast5.yaml"
    f5_yaml.write_text(yaml.safe_dump(fast5, sort_keys=False))
    text_out = OUT / "text"
    t0 = time.time()
    eval_yaml(f5_yaml, text_out, bs=1, max_len=262144)
    save_meta({"wall_longembed_fast5_s": round(time.time() - t0, 1)})


def stage_longembed():
    _, le_yaml, _ = build_yamls()
    text_out = OUT / "text"
    t0 = time.time()
    try:
        eval_yaml(le_yaml, text_out, bs=1, max_len=262144)
    except RuntimeError as exc:
        print(f"LongEmbed max_len=262144 failed ({exc}); resuming remaining tasks with max_len=65536 ...", flush=True)
        save_meta({"longembed_fallback_max_len": 65536})
        eval_yaml(le_yaml, text_out, bs=1, max_len=65536)
    save_meta({"wall_longembed_s": round(time.time() - t0, 1)})
    scores = {}
    for sf in sorted(text_out.rglob("*_score.json")):
        name = str(sf.relative_to(text_out))[:-len("_score.json")]
        if "LongEmbed/" in name:
            scores[name] = json.loads(sf.read_text())
    vals = [v["ndcg@5"] * 100.0 for v in scores.values() if "ndcg@5" in v]
    (OUT / "longembed_6tasks.json").write_text(json.dumps({
        "n": len(vals),
        "ndcg5_mean": round(sum(vals) / len(vals), 4) if vals else None,
        "published_sec41": 60.8,
        "per_task": {k: round(v["ndcg@5"] * 100.0, 4) for k, v in sorted(scores.items())},
    }, indent=2))
    print("LONGEMBED_DONE:", round(sum(vals) / len(vals), 4) if vals else None, flush=True)


def stage_text47():
    import pyarrow.parquet as pq

    _, _, rest_yaml = build_yamls()
    rest_cfg = yaml.safe_load(rest_yaml.read_text())
    # Count candidate docs per task and sort smallest -> largest
    sized = []
    for k, v in rest_cfg.items():
        cf = DATA / str(v["candidate_file"]).strip()
        try:
            if str(cf).endswith(".parquet"):
                n_docs = pq.read_metadata(cf).num_rows
            else:
                with open(cf, "rb") as f:
                    n_docs = sum(1 for _ in f)
        except Exception:
            n_docs = 999999999
        sized.append((n_docs, k, v))
    sized.sort(key=lambda x: (x[0], x[1]))
    print("=== 47 non-LongEmbed Text tasks sorted by corpus size ===", flush=True)
    for n_docs, k, _ in sized:
        print(f"  {n_docs:8d} docs  {k}", flush=True)
    save_meta({"text47_doc_counts": {k: n for n, k, _ in sized}})

    text_out = OUT / "text"
    cfg_dir = WORK / "cfgs"
    budget_sec = int(os.environ.get("TEXT47_BUDGET_SEC", "3000"))  # 50 min cap
    t0 = time.time()

    # Batch tasks in small groups (or singletons for large corpora) so budget check runs between tasks
    completed = 0
    skipped_budget = []
    # Group tiny tasks (< 15000 docs) in chunks of 5 to avoid reloading the model every task; larger tasks 1-by-1
    batches = []
    cur = []
    for n_docs, k, v in sized:
        if n_docs <= 15000:
            cur.append((n_docs, k, v))
            if len(cur) == 5:
                batches.append((16, cur))
                cur = []
        else:
            if cur:
                batches.append((16, cur))
                cur = []
            batches.append((16 if n_docs <= 60000 else 16, [(n_docs, k, v)]))
    if cur:
        batches.append((16, cur))

    for bi, (bs_try, items) in enumerate(batches):
        elapsed = time.time() - t0
        if elapsed > budget_sec:
            skipped_budget.extend([k for _, k, _ in items])
            continue
        sub_cfg = {k: v for _, k, v in items}
        sub_yaml = cfg_dir / f"text_batch_{bi:02d}.yaml"
        sub_yaml.write_text(yaml.safe_dump(sub_cfg, sort_keys=False))
        print(f"\n--- Text batch {bi+1}/{len(batches)} ({len(items)} tasks, elapsed={elapsed/60:.1f}m/{budget_sec/60:.0f}m): {[k for _, k, _ in items]} ---", flush=True)
        ok = False
        for bs in (bs_try, 4, 1):
            try:
                eval_yaml(sub_yaml, text_out, bs=bs, max_len=262144)
                ok = True
                break
            except RuntimeError as exc:
                print(f"Batch {bi} failed with bs={bs} ({exc}); retrying smaller bs ...", flush=True)
        if ok:
            completed += len(items)
        else:
            print(f"WARNING: batch {bi} failed even at bs=1; continuing", flush=True)
    save_meta({
        "wall_text47_s": round(time.time() - t0, 1),
        "text47_completed_in_stage": completed,
        "text47_skipped_budget": skipped_budget,
    })


def stage_mrl():
    sys.path.insert(0, str(REPO))
    import numpy as np
    from src.utils.eval_utils.metrics import RankingMetrics

    text_out = OUT / "text"
    audio_out = OUT / "audio"
    dims = (1024, 512, 256)
    metrics_eval = RankingMetrics(["hit", "ndcg"])
    results = {d: {} for d in dims}

    t0 = time.time()
    score_files = sorted(text_out.rglob("*_score.json"))
    print(f"\nComputing MRL truncation across {len(score_files)} text tasks ...", flush=True)
    for sf in score_files:
        prefix = str(sf)[:-len("_score.json")]
        rel_name = str(Path(prefix).relative_to(text_out))
        qry_p = Path(f"{prefix}_qry")
        tgt_p = Path(f"{prefix}_tgt")
        info_p = Path(f"{prefix}_info.jsonl")
        if not (qry_p.exists() and tgt_p.exists() and info_p.exists()):
            continue
        with open(qry_p, "rb") as f:
            qry_all = pickle.load(f)
        with open(tgt_p, "rb") as f:
            cand_dict = pickle.load(f)
        gt_infos = [json.loads(line) for line in open(info_p)]
        cand_keys = list(cand_dict.keys())
        cand_all = np.stack([cand_dict[k] for k in cand_keys]).astype(np.float32, copy=False)
        qry_all = np.asarray(qry_all, dtype=np.float32)

        for d in dims:
            q = qry_all[:, :d]
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            c = cand_all[:, :d]
            c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
            ndcgs = []
            for start in range(0, len(q), 64):
                scores = q[start:start + 64] @ c.T
                for row_s, info in zip(scores, gt_infos[start:start + 64]):
                    k_top = min(20, len(row_s))
                    part = np.argpartition(-row_s, k_top - 1)[:k_top]
                    order = part[np.argsort(-row_s[part])]
                    pred_names = [cand_keys[i] for i in order]
                    rel_docids = info["label_name"] if isinstance(info["label_name"], list) else [info["label_name"]]
                    rel_scores = info.get("rel_scores", None)
                    m = metrics_eval.evaluate([{
                        "prediction": pred_names,
                        "label": rel_docids,
                        "rel_scores": rel_scores,
                    }])
                    ndcgs.append(m["ndcg@5"])
            results[d][rel_name] = float(np.mean(ndcgs))

        for p in (qry_p, tgt_p, Path(f"{prefix}_pred.jsonl")):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    save_meta({"wall_mrl_s": round(time.time() - t0, 1)})

    mrl_summary = {}
    for d in dims:
        vals = list(results[d].values())
        le_vals = [v for k, v in results[d].items() if "LongEmbed/" in k]
        mrl_summary[str(d)] = {
            "n_tasks": len(vals),
            "text_ndcg5_mean": round(sum(vals) / len(vals) * 100.0, 4) if vals else None,
            "longembed_n": len(le_vals),
            "longembed_ndcg5_mean": round(sum(le_vals) / len(le_vals) * 100.0, 4) if le_vals else None,
            "per_task": {k: round(v * 100.0, 4) for k, v in sorted(results[d].items())},
        }

    audio_scores = {}
    if audio_out.exists():
        for sf in sorted(audio_out.rglob("*_score.json")):
            name = str(sf.relative_to(audio_out))[:-len("_score.json")]
            audio_scores[name] = json.loads(sf.read_text())

    text_scores = {}
    for sf in sorted(text_out.rglob("*_score.json")):
        name = str(sf.relative_to(text_out))[:-len("_score.json")]
        text_scores[name] = json.loads(sf.read_text())

    text_ndcg5 = {k: v["ndcg@5"] * 100.0 for k, v in text_scores.items() if "ndcg@5" in v}
    longembed_ndcg5 = {k: v for k, v in text_ndcg5.items() if "LongEmbed/" in k}
    audio_hit1 = {k: v["hit@1"] * 100.0 for k, v in audio_scores.items() if "hit@1" in v}

    groups = {}
    for k, v in text_ndcg5.items():
        grp = k.split("/")[1] if "/" in k else "other"
        groups.setdefault(grp, []).append(v)
    group_avgs = {g: {"n": len(vs), "ndcg5": round(sum(vs) / len(vs), 4)} for g, vs in sorted(groups.items())}

    out = {
        "model": MODEL_ID,
        "meta": load_meta(),
        "o1_text": {
            "n_tasks": len(text_ndcg5),
            "ndcg5_mean": round(sum(text_ndcg5.values()) / len(text_ndcg5), 4) if text_ndcg5 else None,
            "published_table3": 45.6,
            "by_group": group_avgs,
            "per_task_ndcg5": {k: round(v, 4) for k, v in sorted(text_ndcg5.items())},
        },
        "o2_longembed": {
            "n_tasks": len(longembed_ndcg5),
            "ndcg5_mean": round(sum(longembed_ndcg5.values()) / len(longembed_ndcg5), 4) if longembed_ndcg5 else None,
            "published_sec41": 60.8,
            "per_task_ndcg5": {k: round(v, 4) for k, v in sorted(longembed_ndcg5.items())},
        },
        "o3_audio_4tasks": {
            "n_tasks": len(audio_hit1),
            "hit1_mean_4tasks": round(sum(audio_hit1.values()) / len(audio_hit1), 4) if audio_hit1 else None,
            "per_task_hit1": {k: round(v, 4) for k, v in sorted(audio_hit1.items())},
            "raw": audio_scores,
        },
        "o3_mrl": mrl_summary,
    }
    (OUT / "summary_wemm_0.9b.json").write_text(json.dumps(out, indent=2))
    print("\n================ FINAL SUMMARY ================", flush=True)
    print(json.dumps({
        "o1_text_n": out["o1_text"]["n_tasks"],
        "o1_text_ndcg5": out["o1_text"]["ndcg5_mean"],
        "o1_groups": out["o1_text"]["by_group"],
        "o2_longembed_ndcg5": out["o2_longembed"]["ndcg5_mean"],
        "o3_audio_hit1": out["o3_audio_4tasks"]["per_task_hit1"],
        "o3_mrl": {d: {"text": v["text_ndcg5_mean"], "longembed": v["longembed_ndcg5_mean"]} for d, v in mrl_summary.items()},
    }, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["setup", "audio", "longembed_fast5", "longembed", "text47", "mrl"])
    a = ap.parse_args()
    {
        "setup": stage_setup,
        "audio": stage_audio,
        "longembed_fast5": stage_longembed_fast5,
        "longembed": stage_longembed,
        "text47": stage_text47,
        "mrl": stage_mrl,
    }[a.stage]()


if __name__ == "__main__":
    main()
