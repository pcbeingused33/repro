#!/usr/bin/env python3
"""Colab GPU (G4/A100/L4) reproduction for DFlash (arXiv:2602.06036) using unmodified z-lab/dflash."""
from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

import torch
from dflash.benchmark import (
    _select_dataset,
    apply_chat_template,
    load_and_process_dataset,
    load_transformers_models,
    stop_token_ids,
)
from dflash.model import dflash_generate

WORK = Path("/content/work")
OUT = WORK / "dflash_summary.json"

PAIRS = [
    ("qwen3_8b", "Qwen/Qwen3-8B", "z-lab/Qwen3-8B-DFlash-b16", {
        "mt-bench": (2.75, 4.24),
        "humaneval": (5.14, 6.50),
        "mbpp": (4.65, 5.95),
        "math500": (6.08, 7.87),
        "gsm8k": (5.15, 6.54),
    }),
    ("qwen3_4b", "Qwen/Qwen3-4B", "z-lab/Qwen3-4B-DFlash-b16", {
        "mt-bench": (2.85, 4.35),
        "humaneval": (5.21, 6.64),
        "mbpp": (4.78, 6.09),
        "math500": (6.09, 7.84),
        "gsm8k": (5.15, 6.53),
    }),
]
# Full datasets for mt-bench (80), humaneval (164), mbpp (257); 128-sample subsets (seed=42) for math500, gsm8k
DATASET_SAMPLE_PLAN = [
    ("mt-bench", None),
    ("humaneval", None),
    ("mbpp", None),
    ("math500", 128),
    ("gsm8k", 128),
]
MAX_NEW_TOKENS = 2048


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_pair(short: str, model_id: str, draft_id: str, refs: dict, summary: dict) -> dict:
    log(f"=== Loading {short}: target={model_id}, draft={draft_id} ===")
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    target, draft, tokenizer = load_transformers_models(model_id, draft_id, device)
    block_size = int(getattr(draft, "block_size", None) or getattr(draft.config, "block_size", 16))
    stops = stop_token_ids(target, tokenizer)
    log(f"Loaded {short} (block_size={block_size}, stops={stops})")

    # Warmup matching dflash/benchmark.py
    w_text = apply_chat_template(tokenizer, [{"role": "user", "content": "Hi"}], "off")
    w_ids = tokenizer.encode(w_text, return_tensors="pt", add_special_tokens=False).to(device)
    for bs in (1, block_size):
        dflash_generate(
            draft, target=target, input_ids=w_ids, max_new_tokens=32,
            stop_token_ids=None, temperature=0.0, top_p=1.0, top_k=0,
            block_size=bs, return_stats=True,
        )
    torch.cuda.synchronize()

    pair_res = summary["models"].get(short) or {
        "target": model_id,
        "draft": draft_id,
        "block_size": block_size,
        "datasets": {},
    }
    pair_res.setdefault("datasets", {})
    pair_res["block_size"] = block_size

    for ds_name, max_samples in DATASET_SAMPLE_PLAN:
        if ds_name in pair_res["datasets"] and pair_res["datasets"][ds_name].get("turns", 0) > 0:
            log(f"=== SKIP {short}/{ds_name} (already completed: tau={pair_res['datasets'][ds_name].get('tau')}) ===")
            continue
        raw_ds = load_and_process_dataset(ds_name)
        ds_total = len(raw_ds)
        ds = _select_dataset(raw_ds, max_samples)
        n = len(ds)
        log(f"=== Evaluating {short} on {ds_name} ({n}/{ds_total} prompts, T=0, reasoning=off, b={block_size}) ===")
        t_ds = time.time()
        base_tpots: list[float] = []
        spec_tpots: list[float] = []
        per_req_taus: list[float] = []
        exact_matches, total_turns = 0, 0
        total_toks_base, total_toks_spec = 0, 0

        for idx in range(n):
            inst = ds[idx]
            messages = []
            for user_content in inst["turns"]:
                messages.append({"role": "user", "content": user_content})
                input_text = apply_chat_template(tokenizer, messages, "off")
                input_ids = tokenizer.encode(input_text, return_tensors="pt", add_special_tokens=False).to(device)

                r1 = dflash_generate(
                    draft, target=target, input_ids=input_ids, max_new_tokens=MAX_NEW_TOKENS,
                    stop_token_ids=stops, temperature=0.0, top_p=1.0, top_k=0,
                    block_size=1, return_stats=True,
                )
                rb = dflash_generate(
                    draft, target=target, input_ids=input_ids, max_new_tokens=MAX_NEW_TOKENS,
                    stop_token_ids=stops, temperature=0.0, top_p=1.0, top_k=0,
                    block_size=block_size, return_stats=True,
                )
                toks_1 = r1.output_ids[0, r1.num_input_tokens:].tolist()
                toks_b = rb.output_ids[0, rb.num_input_tokens:].tolist()
                if toks_1 == toks_b:
                    exact_matches += 1
                total_turns += 1
                total_toks_base += len(toks_1)
                total_toks_spec += len(toks_b)

                base_tpots.append(float(r1.time_per_output_token))
                spec_tpots.append(float(rb.time_per_output_token))
                if rb.acceptance_lengths:
                    per_req_taus.append(statistics.mean(rb.acceptance_lengths))

                output_text = tokenizer.decode(toks_b, skip_special_tokens=True)
                messages.append({"role": "assistant", "content": output_text})

            if (idx + 1) % 16 == 0 or (idx + 1) == n:
                b_tpot = statistics.mean(base_tpots)
                s_tpot = statistics.mean(spec_tpots)
                sp = b_tpot / max(s_tpot, 1e-12)
                tm = statistics.mean(per_req_taus) if per_req_taus else 0.0
                log(f"[{short} {ds_name}] {idx+1}/{n} | speedup={sp:.2f}x | tau={tm:.3f} | lossless={exact_matches}/{total_turns}")

        mean_base_tpot = statistics.mean(base_tpots)
        mean_spec_tpot = statistics.mean(spec_tpots)
        speedup = mean_base_tpot / max(mean_spec_tpot, 1e-12)
        mean_tau = statistics.mean(per_req_taus) if per_req_taus else 0.0
        ref_sp, ref_tau = refs[ds_name]
        entry = {
            "samples": n,
            "dataset_total": ds_total,
            "is_full_dataset": (n == ds_total),
            "turns": total_turns,
            "base_tok_s": round(1.0 / max(mean_base_tpot, 1e-12), 2),
            "dflash_tok_s": round(1.0 / max(mean_spec_tpot, 1e-12), 2),
            "speedup": round(speedup, 3),
            "paper_speedup_h200": ref_sp,
            "tau": round(mean_tau, 3),
            "paper_tau": ref_tau,
            "tau_delta": round(mean_tau - ref_tau, 3),
            "lossless_exact_matches": exact_matches,
            "lossless_pct": round(100.0 * exact_matches / max(total_turns, 1), 2),
            "total_tokens_base": total_toks_base,
            "total_tokens_spec": total_toks_spec,
            "elapsed_s": round(time.time() - t_ds, 1),
        }
        pair_res["datasets"][ds_name] = entry
        summary["models"][short] = pair_res
        OUT.write_text(json.dumps(summary, indent=2))
        log(f"DONE {short}/{ds_name}: speedup={speedup:.2f}x (H200={ref_sp}x) | tau={mean_tau:.3f} (paper={ref_tau}, delta={mean_tau - ref_tau:+.3f}) | lossless={exact_matches}/{total_turns}")

    pair_res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    del target, draft
    gc.collect()
    torch.cuda.empty_cache()
    return pair_res


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | torch={torch.__version__}")
    if OUT.exists():
        try:
            summary = json.loads(OUT.read_text())
            summary.setdefault("models", {})
            log(f"Resuming from existing {OUT} (models={list(summary['models'].keys())})")
        except Exception:
            summary = {"models": {}}
    else:
        summary = {"models": {}}
    summary.update({
        "paper": "2602.06036",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "torch": torch.__version__,
    })
    OUT.write_text(json.dumps(summary, indent=2))

    for short, m_id, d_id, refs in PAIRS:
        summary["models"][short] = run_pair(short, m_id, d_id, refs, summary)
        OUT.write_text(json.dumps(summary, indent=2))

    log("ALL DFLASH BENCHMARKS FINISHED!")


if __name__ == "__main__":
    main()
