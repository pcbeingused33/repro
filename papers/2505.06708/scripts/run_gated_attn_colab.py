#!/usr/bin/env python3
"""Colab T4 reproduction for Gated Attention for LLMs (arXiv:2505.06708, NeurIPS 2025 Best Paper)."""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK = Path("/content/work")
OUT = WORK / "gated_attn_summary.json"
REPO_ID = "QwQZh/gated_attention"
VARIANTS = ["1B_baseline", "1B_gate_headwise", "1B_gate_elementwise"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def eval_variant(model_dir: Path, name: str, texts: list[str], long_text: str) -> dict:
    log(f"=== Evaluating {name} from {model_dir} ===")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="eager",  # required for output_attentions=True
    ).to("cuda").eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)
    headwise = bool(getattr(cfg, "headwise_attn_output_gate", False))
    elementwise = bool(getattr(cfg, "elementwise_attn_output_gate", False))
    log(f"Loaded {name}: layers={n_layers}, heads={n_heads}, head_dim={head_dim}, headwise={headwise}, elementwise={elementwise}, dtype={dtype}")

    # Register hooks on q_proj to measure sigmoid(gate) exactly as in modeling_qwen3.py
    layer_gate_means: list[list[float]] = [[] for _ in range(n_layers)]
    hooks = []
    if headwise or elementwise:
        for l_idx, layer in enumerate(model.model.layers):
            def make_hook(idx: int):
                def _hook(_mod, _inp, out):
                    # out: [B, L, n_heads*(head_dim+1)] if headwise else [B, L, n_heads*head_dim*2]
                    bsz, qlen, _ = out.shape
                    if headwise:
                        q_view = out.view(bsz, qlen, n_heads, head_dim + 1)
                        gate_logits = q_view[..., -1]
                    else:
                        q_view = out.view(bsz, qlen, n_heads, head_dim * 2)
                        gate_logits = q_view[..., head_dim:]
                    g = torch.sigmoid(gate_logits.float())
                    layer_gate_means[idx].append(float(g.mean().item()))
                return _hook
            hooks.append(layer.self_attn.q_proj.register_forward_hook(make_hook(l_idx)))

    # O1 & O2: F-Attn (first-token attention mass), M-Act (mean max hidden activation across layers), Gate Score
    f_attn_per_layer = [[] for _ in range(n_layers)]
    m_act_per_layer = [[] for _ in range(n_layers)]
    layer_m_act_overall_max = [0.0 for _ in range(n_layers)]

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i, txt in enumerate(texts):
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            if enc["input_ids"].shape[1] < 64:
                continue
            out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_attentions=True,
                output_hidden_states=True,
                use_cache=False,
            )
            # Attentions: tuple of n_layers tensors [1, H, L, L]
            for l_idx, attn in enumerate(out.attentions):
                # Mean over heads and query positions (excluding position 0 where token 0 has 100% by causal mask)
                if attn.shape[-1] > 1:
                    first_tok = attn[0, :, 1:, 0].float().mean().item()
                else:
                    first_tok = attn[0, :, :, 0].float().mean().item()
                f_attn_per_layer[l_idx].append(first_tok)
            # Hidden states: tuple of n_layers+1 tensors (embeddings + each layer output)
            for l_idx in range(n_layers):
                hs = out.hidden_states[l_idx + 1].float()
                mx = float(hs.abs().max().item())
                m_act_per_layer[l_idx].append(mx)
                if mx > layer_m_act_overall_max[l_idx]:
                    layer_m_act_overall_max[l_idx] = mx
            if (i + 1) % 8 == 0 or (i + 1) == len(texts):
                log(f"[{name} O1/O2] {i+1}/{len(texts)} sequences processed")

    for h in hooks:
        h.remove()

    f_attn_layers = [round(float(np.mean(x)), 5) for x in f_attn_per_layer]
    m_act_layers = [round(float(np.mean(x)), 2) for x in m_act_per_layer]
    f_attn_global = round(float(np.mean(f_attn_layers)), 5)
    m_act_mean_layers = round(float(np.mean(m_act_layers)), 2)
    m_act_max_global = round(float(max(layer_m_act_overall_max)), 2)
    gate_layers = [round(float(np.mean(x)), 5) for x in layer_gate_means] if (headwise or elementwise) else None
    gate_global = round(float(np.mean(gate_layers)), 5) if gate_layers else None

    # O3: Perplexity on WikiText-2 test across context lengths 512, 1024, 2048, 4096
    ids_all = tokenizer(long_text, return_tensors="pt")["input_ids"][0]
    ppl_by_ctx = {}
    with torch.no_grad():
        for ctx in (512, 1024, 2048, 4096):
            n_chunks = min(16, len(ids_all) // ctx)
            nll_sum = 0.0
            tok_sum = 0
            for c_idx in range(n_chunks):
                chunk = ids_all[c_idx * ctx : (c_idx + 1) * ctx].unsqueeze(0).to("cuda")
                out = model(input_ids=chunk, labels=chunk, use_cache=False)
                n_lbl = ctx - 1
                nll_sum += float(out.loss.float().item()) * n_lbl
                tok_sum += n_lbl
            ppl = math.exp(nll_sum / max(tok_sum, 1))
            ppl_by_ctx[str(ctx)] = {"ppl": round(ppl, 4), "chunks": n_chunks, "tokens": tok_sum}
            log(f"[{name} O3 PPL] ctx={ctx}: PPL={ppl:.4f} ({n_chunks} chunks)")

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    res = {
        "variant": name,
        "num_layers": n_layers,
        "num_heads": n_heads,
        "headwise_gate": headwise,
        "elementwise_gate": elementwise,
        "f_attn_mean": f_attn_global,
        "f_attn_layers": f_attn_layers,
        "m_act_mean_over_layers": m_act_mean_layers,
        "m_act_max_global": m_act_max_global,
        "m_act_layers": m_act_layers,
        "gate_score_mean": gate_global,
        "gate_score_layers": gate_layers,
        "wikitext2_ppl_by_ctx": ppl_by_ctx,
        "peak_vram_gb": peak_vram_gb,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"DONE {name}: F-Attn={f_attn_global:.4f} | M-Act(mean)={m_act_mean_layers:.1f} (max={m_act_max_global:.1f}) | Gate={gate_global} | PPL@1024={ppl_by_ctx['1024']['ppl']:.3f}")
    return res


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    log(f"GPU: {gpu_name} | torch={torch.__version__}")

    log("Loading WikiText-2 test split ...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    raw_lines = [x["text"] for x in ds if x["text"] and len(x["text"].strip()) > 0]
    long_text = "\n\n".join(raw_lines)
    # Build 24 non-overlapping ~3000-char passages for O1/O2 attention & activation analysis
    passages = []
    cur = []
    cur_len = 0
    for ln in raw_lines:
        cur.append(ln)
        cur_len += len(ln)
        if cur_len >= 2500:
            passages.append("\n".join(cur))
            cur, cur_len = [], 0
            if len(passages) >= 24:
                break
    log(f"Prepared {len(passages)} passages and {len(long_text)} chars of WikiText-2 test")

    summary: dict = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "hf_repo": REPO_ID,
        "published_ref_table4_15A2B": {
            "baseline": {"f_attn": 0.467, "m_act": 1053, "gate_score": None},
            "gate_headwise": {"f_attn": 0.073, "m_act": 98, "gate_score": 0.172},
            "gate_elementwise": {"f_attn": 0.048, "m_act": 94, "gate_score": 0.116},
        },
        "variants": {},
    }
    OUT.write_text(json.dumps(summary, indent=2))

    # Download each variant folder one at a time to save disk
    for v in VARIANTS:
        v_root = WORK / "hf_models"
        log(f"Downloading {REPO_ID}/{v} ...")
        snapshot_download(REPO_ID, allow_patterns=[f"{v}/*"], local_dir=str(v_root))
        model_dir = v_root / v
        summary["variants"][v] = eval_variant(model_dir, v, passages, long_text)
        OUT.write_text(json.dumps(summary, indent=2))
        # Cleanup weights before next variant
        import shutil
        shutil.rmtree(model_dir, ignore_errors=True)

    log("ALL GATED ATTENTION EXPERIMENTS FINISHED!")


if __name__ == "__main__":
    main()
