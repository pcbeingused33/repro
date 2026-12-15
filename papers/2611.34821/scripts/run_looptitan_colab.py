#!/usr/bin/env python3
"""Colab GPU reproduction for LoopTitan (arXiv:2611.34821).

O2+O3:
1. Reconstruct the exact official DCLM P1/Phase-1 test split (10,009,889 valid labels,
   8,212 docs, 44,371,521 bytes) via official scripts/recipe_data.py from
   docs/evidence/p1-dclm-source.json and pinned Qwen3 tokenizer, verifying test-shard
   SHA-256 digests against docs/evidence/p1-data-manifest.json.
2. Evaluate 10 official NaturalScale HF checkpoints (7 matched-budget chain + 3 unmatched
   compute comparisons) using unmodified `python -m moeloop.evaluate --split test
   --seq-len 4096 --batch-size 4 --device cuda`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

WORK = Path("/content/work")
SRC = Path("/content/src")
OUT = WORK / "looptitan_summary.json"

MODELS = [
    # (short_name, hf_repo, paper_test_bpb, group)
    ("m0_adamw", "NaturalScale/LoopTitan-MoE12-1.3B-A0.2B-AdamW", 0.999533036509, "matched_adamw"),
    ("m4_adamw", "NaturalScale/LoopTitan-Unrolled-1.3B-A0.2B-AdamW", 0.990645370887, "matched_adamw"),
    ("m3_adamw", "NaturalScale/LoopTitan-Looped-1.3B-A0.2B-AdamW", 0.990543902055, "matched_adamw"),
    ("m0_muon", "NaturalScale/LoopTitan-MoE12-1.3B-A0.2B-Muon", 0.974376387577, "matched_muon"),
    ("base_muon", "NaturalScale/LoopTitan-Base-1.3B-A0.2B", 0.970165183317, "matched_muon"),
    ("m4_muon", "NaturalScale/LoopTitan-Unrolled-1.3B-A0.2B-Muon", 0.971042933634, "matched_muon"),
    ("m3_muon", "NaturalScale/LoopTitan-Looped-1.3B-A0.2B-Muon", 0.970676475726, "matched_muon"),
    ("revisit_muon", "NaturalScale/LoopTitan-MoE12-Revisit-1.3B-A0.3B-Muon", 0.962134204380, "unmatched_muon"),
    ("deep_muon", "NaturalScale/LoopTitan-MoE12-Deep-1.3B-A0.3B-Muon", 0.9639, "unmatched_muon"),
    ("2xexp_muon", "NaturalScale/LoopTitan-MoE12-2xExperts-2.6B-A0.2B-Muon", 0.964524735252, "unmatched_muon"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    log("CMD: " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def prepare_official_dclm_test() -> tuple[Path, dict]:
    tok_dir = WORK / "qwen3_p1_tokenizer"
    if not (tok_dir / "tokenizer.json").is_file():
        log("Downloading pinned 4-file Qwen3-30B-A3B tokenizer ...")
        tok_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            "Qwen/Qwen3-30B-A3B",
            revision="ae659febe817e4b3ebd7355f47792725801204c9",
            allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"],
            local_dir=str(tok_dir),
        )

    data_dir = WORK / "dclm_p1_test"
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        t0 = time.time()
        log("Preparing exact official DCLM test split (10M labels) via scripts/recipe_data.py ...")
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{SRC / 'src'}:{env.get('PYTHONPATH', '')}"
        run_cmd(
            [
                sys.executable,
                str(SRC / "scripts/recipe_data.py"),
                "--dclm-source",
                str(SRC / "docs/evidence/p1-dclm-source.json"),
                "--tokenizer",
                str(tok_dir),
                "--train-label-tokens",
                "1",
                "--validation-label-tokens",
                "1",
                "--test-label-tokens",
                "10000000",
                "--shard-tokens",
                "128000000",
                "--output",
                str(data_dir),
            ],
            cwd=SRC,
            env=env,
        )
        log(f"Prepared DCLM test split in {time.time() - t0:.1f}s")

    # Verify SHA-256 of every test shard against docs/evidence/p1-data-manifest.json
    ref_manifest = json.loads((SRC / "docs/evidence/p1-data-manifest.json").read_text())
    got_manifest = json.loads(manifest_path.read_text())
    ref_shards = ref_manifest["sources"][0]["splits"]["test"]
    got_shards = got_manifest["sources"][0]["splits"]["test"]

    exact_matches = 0
    for rs, gs in zip(ref_shards, got_shards):
        if (
            rs["tokens_sha256"] == gs["tokens_sha256"]
            and rs["index_sha256"] == gs["index_sha256"]
            and rs["documents_sha256"] == gs["documents_sha256"]
            and rs["num_documents"] == gs["num_documents"]
            and rs["num_tokens"] == gs["num_tokens"]
        ):
            exact_matches += 1

    verify = {
        "ref_test_shards": len(ref_shards),
        "got_test_shards": len(got_shards),
        "exact_sha256_shard_matches": exact_matches,
        "all_shards_exact_match": (len(ref_shards) == len(got_shards) and exact_matches == len(ref_shards)),
        "got_test_label_tokens": got_manifest["provenance"]["selection"]["actual_label_tokens"]["test"],
        "ref_test_label_tokens": ref_manifest["provenance"]["selection"]["actual_label_tokens"]["test"],
        "got_test_docs": sum(s["num_documents"] for s in got_shards),
        "ref_test_docs": sum(s["num_documents"] for s in ref_shards),
    }
    log(f"Test split SHA-256 verification: {json.dumps(verify)}")
    return manifest_path, verify


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | torch={torch.__version__} cuda={torch.version.cuda}")

    manifest_path, data_verify = prepare_official_dclm_test()

    summary: dict = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "data_verification": data_verify,
        "models": {},
    }
    OUT.write_text(json.dumps(summary, indent=2))

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{SRC / 'src'}:{env.get('PYTHONPATH', '')}"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    eval_dir = WORK / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    for short, repo_id, paper_bpb, group in MODELS:
        log(f"=== Evaluating {short} ({repo_id}) ===")
        ckpt_dir = WORK / "ckpt" / short
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        t_dl = time.time()
        snapshot_download(
            repo_id,
            local_dir=str(ckpt_dir),
            ignore_patterns=["assets/*", "*.svg"],
        )
        dl_s = time.time() - t_dl
        log(f"Downloaded {repo_id} in {dl_s:.1f}s")

        # Read published HF eval-test.json if available
        hf_ref = None
        hf_ref_path = ckpt_dir / "eval-test.json"
        if hf_ref_path.is_file():
            hf_ref = json.loads(hf_ref_path.read_text())

        out_json = eval_dir / f"{short}.json"
        if out_json.exists():
            out_json.unlink()

        t_ev = time.time()
        run_cmd(
            [
                sys.executable,
                "-m",
                "moeloop.evaluate",
                "--model",
                str(ckpt_dir),
                "--manifest",
                str(manifest_path),
                "--split",
                "test",
                "--seq-len",
                "4096",
                "--batch-size",
                "1",
                "--device",
                "cuda",
                "--output",
                str(out_json),
            ],
            cwd=SRC,
            env=env,
        )
        ev_s = time.time() - t_ev
        res = json.loads(out_json.read_text())

        got_bpb = float(res["bpb"])
        hf_bpb = float(hf_ref["bpb"]) if hf_ref and hf_ref.get("bpb") is not None else None
        delta_paper_mbpb = (got_bpb - paper_bpb) * 1000.0
        delta_hf_mbpb = (got_bpb - hf_bpb) * 1000.0 if hf_bpb is not None else None

        entry = {
            "repo_id": repo_id,
            "group": group,
            "paper_test_bpb": paper_bpb,
            "hf_eval_test_bpb": hf_bpb,
            "reproduced_bpb": got_bpb,
            "reproduced_ce": float(res["ce"]),
            "delta_vs_paper_mbpb": round(delta_paper_mbpb, 6),
            "delta_vs_hf_mbpb": round(delta_hf_mbpb, 6) if delta_hf_mbpb is not None else None,
            "valid_tokens": int(res["valid_tokens"]),
            "label_bytes": int(res["label_bytes"]),
            "byte_table_sha256": res["byte_table_sha256"],
            "complete_split": bool(res["complete_split"]),
            "num_visits": int(res["num_visits"]),
            "download_s": round(dl_s, 1),
            "eval_s": round(ev_s, 1),
        }
        summary["models"][short] = entry
        OUT.write_text(json.dumps(summary, indent=2))
        log(
            f"DONE {short}: bpb={got_bpb:.6f} (paper={paper_bpb:.6f}, "
            f"delta={delta_paper_mbpb:+.4f} mBPB, eval_s={ev_s:.1f}s)"
        )

        # Free disk space before next model
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        # Also clear HF hub cache to avoid filling /root/.cache
        hf_cache = Path.home() / ".cache/huggingface/hub"
        if hf_cache.exists():
            for p in hf_cache.glob("models--NaturalScale--*"):
                shutil.rmtree(p, ignore_errors=True)

    log("ALL 10 LOOPTITAN CHECKPOINTS EVALUATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
