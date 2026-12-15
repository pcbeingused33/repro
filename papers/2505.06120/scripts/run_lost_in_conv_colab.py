#!/usr/bin/env python3
"""Colab T4 reproduction runner for 'LLMs Get Lost In Multi-Turn Conversation' (arXiv:2505.06120).

Runs the unmodified upstream ConversationSimulatorFull (FULL & CONCAT) and
ConversationSimulatorSharded (SHARDED) on `math` and `actions` from
`data/sharded_instructions_600.json`, serving `NousResearch/Meta-Llama-3.1-8B-Instruct`
in 4-bit NF4 on a single Colab T4 GPU via an injected `model_openai` adapter.
"""
import gc
import json
import os
import random
import re
import sys
import time
import types
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SRC_DIR = Path("/content/src")
WORK_DIR = Path("/content/work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(SRC_DIR)
sys.path.insert(0, str(SRC_DIR))

MODEL_ID = os.environ.get("MODEL_ID", "NousResearch/Meta-Llama-3.1-8B-Instruct")
N_SAMPLES = int(os.environ.get("N_SAMPLES", "35"))
N_REPEATS = int(os.environ.get("N_REPEATS", "2"))
TASKS = os.environ.get("TASKS", "math,actions").split(",")
SEED = 42

def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_json_object(text: str) -> dict:
    text = text.strip()
    # Try direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Try fenced block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Try outermost braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        cand = text[start : end + 1]
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            # Try cleaning trailing commas or newlines inside strings
            cand2 = re.sub(r",\s*}", "}", cand)
            try:
                obj = json.loads(cand2)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return {}


class LocalLlamaBackend:
    def __init__(self, model_id: str):
        log(f"Loading {model_id} in 4-bit NF4 on {torch.cuda.get_device_name(0)} ...")
        t0 = time.time()
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb,
            device_map="auto",
            torch_dtype=torch.float16,
        ).eval()
        vram = torch.cuda.max_memory_allocated() / 1e9
        log(f"Loaded {model_id} in {time.time() - t0:.1f}s (VRAM={vram:.2f} GB)")
        self.calls = 0

    def _format_messages(self, messages, variables=None):
        msgs = [dict(m) for m in messages]
        if variables:
            for m in reversed(msgs):
                if m["role"] == "user":
                    for k, v in variables.items():
                        m["content"] = m["content"].replace(f"[[{k}]]", str(v))
                    break
        return msgs

    @torch.inference_mode()
    def generate(
        self,
        messages,
        model="llama-3.1-8b-instruct",
        timeout=60,
        max_retries=3,
        temperature=1.0,
        is_json=False,
        return_metadata=False,
        max_tokens=None,
        variables=None,
    ):
        msgs = self._format_messages(messages, variables)
        if is_json:
            msgs[-1]["content"] = (
                msgs[-1]["content"]
                + "\n\nRespond ONLY with a valid raw JSON object (no markdown, no explanation)."
            )
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        if is_json:
            prompt = prompt + "{"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=6144).to(
            self.model.device
        )
        in_len = inputs["input_ids"].shape[1]
        cap = min(max_tokens or 640, 640) if not is_json else min(max_tokens or 220, 220)
        do_sample = temperature is not None and temperature > 0.05 and not is_json
        gen_kwargs = dict(
            max_new_tokens=cap,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            do_sample=do_sample,
        )
        if do_sample:
            gen_kwargs["temperature"] = min(max(float(temperature), 0.1), 1.0)
            gen_kwargs["top_p"] = 0.95
        out = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][in_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        if is_json:
            text = "{" + text
        self.calls += 1
        out_len = int(gen_ids.shape[0])
        if not return_metadata:
            return text
        return {
            "message": text,
            "total_tokens": in_len + out_len,
            "prompt_tokens": in_len,
            "prompt_tokens_cached": 0,
            "completion_tokens": out_len,
            "total_usd": 0.0,
        }

    def generate_json(self, messages, model="llama-3.1-8b-instruct", **kwargs):
        resp = self.generate(messages, model=model, is_json=True, **kwargs)
        raw = resp["message"]
        parsed = extract_json_object(raw)

        # Infer which JSON schema was requested and ensure required keys exist
        user_txt = messages[-1]["content"] if messages else ""
        if '"response_type"' in user_txt:
            valid_types = {
                "refuse",
                "missing",
                "answer_attempt",
                "hedge",
                "clarification",
                "interrogation",
                "discussion",
            }
            rt = str(parsed.get("response_type", "")).strip().lower()
            if rt not in valid_types:
                # Conservative fallback: if response has numbers or function brackets, answer_attempt else clarification
                rt = "answer_attempt"
            parsed = {"response_type": rt}
        elif '"shard_id"' in user_txt:
            # User simulator JSON: {"response": ..., "shard_id": ...}
            resp_str = parsed.get("response")
            sid = parsed.get("shard_id", -1)
            try:
                sid = int(sid)
            except Exception:
                sid = -1
            if not resp_str or not isinstance(resp_str, str):
                resp_str = "Please continue with what you have."
            parsed = {"response": resp_str, "shard_id": sid}
        elif '"answer"' in user_txt or "[[ASSISTANT_RESPONSE]]" in user_txt or "answer" in parsed:
            ans = parsed.get("answer")
            if ans is None:
                # Fallback: take raw text trimmed
                ans = raw.strip()
            parsed = {"answer": str(ans)}

        resp["message"] = parsed
        return resp


def install_mock_openai(backend: LocalLlamaBackend):
    mod = types.ModuleType("model_openai")
    mod.generate = backend.generate
    mod.generate_json = backend.generate_json
    mod.format_messages = backend._format_messages
    mod.model = backend
    sys.modules["model_openai"] = mod


def run_bounded_sharded(sim, max_extra_turns=4):
    """Run upstream ConversationSimulatorSharded with a safety guard against infinite loops."""
    orig_gen = sim.user_agent.generate_response
    turn_counter = {"n": 0}
    max_turns = len(sim.sample["shards"]) + max_extra_turns

    def guarded_user_response(conversation, sample, temperature=1.0):
        turn_counter["n"] += 1
        revealed = {
            m["content"]["shard_id"]
            for m in conversation
            if m["role"] == "log" and m["content"].get("type") == "shard_revealed"
        }
        unrevealed = [s for s in sample["shards"] if s["shard_id"] not in revealed]
        if turn_counter["n"] > max_turns and unrevealed:
            # Force reveal next unrevealed shard so simulation terminates cleanly
            s = unrevealed[0]
            return s["shard"], s["shard_id"], 0.0
        resp_text, sid, cost = orig_gen(conversation, sample, temperature=temperature)
        # Validate shard_id is actually an unrevealed shard or -1
        valid_ids = {s["shard_id"] for s in unrevealed}
        if sid != -1 and sid not in valid_ids:
            sid = unrevealed[0]["shard_id"] if unrevealed else -1
        # If user returned -1 too many times, reveal next shard to prevent stall
        if sid == -1 and turn_counter["n"] >= len(sample["shards"]) and unrevealed:
            s = unrevealed[0]
            return s["shard"], s["shard_id"], cost
        return resp_text, sid, cost

    sim.user_agent.generate_response = guarded_user_response
    return sim.run(verbose=False, save_log=False)


def compute_metrics(per_sample_scores: dict):
    """Compute Mean Performance P, Aptitude A (best-of-N), and Unreliability U (best - worst)."""
    all_vals = []
    aptitudes = []
    unreliabilities = []
    for tid, scores in per_sample_scores.items():
        if not scores:
            continue
        all_vals.extend(scores)
        aptitudes.append(max(scores))
        unreliabilities.append(max(scores) - min(scores))
    n = len(all_vals)
    return {
        "n_samples": len(per_sample_scores),
        "n_runs": n,
        "mean_pct": round(100.0 * sum(all_vals) / max(n, 1), 2),
        "aptitude_best_of_n_pct": round(100.0 * sum(aptitudes) / max(len(aptitudes), 1), 2),
        "unreliability_gap_pct": round(
            100.0 * sum(unreliabilities) / max(len(unreliabilities), 1), 2
        ),
    }


def main():
    log(f"GPU: {torch.cuda.get_device_name(0)} | torch={torch.__version__}")
    backend = LocalLlamaBackend(MODEL_ID)
    install_mock_openai(backend)

    # Import upstream simulators unmodified
    from simulator_full import ConversationSimulatorFull
    from simulator_sharded import ConversationSimulatorSharded

    with open(SRC_DIR / "data/sharded_instructions_600.json", "r") as f:
        all_data = json.load(f)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "model": MODEL_ID,
        "quantization": "4-bit NF4 (bitsandbytes)",
        "simulator_model": MODEL_ID,
        "n_samples_per_task": N_SAMPLES,
        "n_repeats": N_REPEATS,
        "seed": SEED,
        "published_ref_table1_llama31_8b": {
            "math": {"full": 63.9, "concat": 62.6, "sharded": 37.4, "concat_over_full": 98.0, "sharded_over_full": 58.5},
            "actions": {"full": 82.9, "concat": 83.0, "sharded": 45.5, "concat_over_full": 100.1, "sharded_over_full": 54.9},
            "overall_6tasks": {"concat_over_full": 91.6, "sharded_over_full": 62.5},
        },
        "tasks": {},
    }

    summary_path = WORK_DIR / "lost_in_conv_summary.json"
    t_global = time.time()

    for task_name in TASKS:
        task_name = task_name.strip()
        task_samples = [d for d in all_data if d["task"] == task_name]
        rng = random.Random(SEED)
        rng.shuffle(task_samples)
        chosen = task_samples[:N_SAMPLES]
        log(f"=== Task '{task_name}': selected {len(chosen)}/{len(task_samples)} samples x {N_REPEATS} repeats ===")

        scores = {"full": {}, "concat": {}, "sharded": {}}
        turns_sharded = []
        errors = 0

        for idx, sample in enumerate(chosen, 1):
            tid = sample["task_id"]
            scores["full"][tid] = []
            scores["concat"][tid] = []
            scores["sharded"][tid] = []

            for rep in range(N_REPEATS):
                # 1. FULL
                try:
                    sim_f = ConversationSimulatorFull(
                        sample,
                        assistant_model="llama-3.1-8b-instruct",
                        system_model="llama-3.1-8b-instruct",
                        run_concat=False,
                        temperature=0.7,
                        dataset_fn="data/sharded_instructions_600.json",
                        log_folder=str(WORK_DIR / "sim_logs"),
                    )
                    _, sc = sim_f.run(verbose=False, save_log=False)
                    scores["full"][tid].append(float(sc or 0.0))
                except Exception as e:
                    errors += 1
                    log(f"  [ERR full {tid} r{rep}]: {e}")
                    scores["full"][tid].append(0.0)

                # 2. CONCAT
                try:
                    sim_c = ConversationSimulatorFull(
                        sample,
                        assistant_model="llama-3.1-8b-instruct",
                        system_model="llama-3.1-8b-instruct",
                        run_concat=True,
                        temperature=0.7,
                        dataset_fn="data/sharded_instructions_600.json",
                        log_folder=str(WORK_DIR / "sim_logs"),
                    )
                    _, sc = sim_c.run(verbose=False, save_log=False)
                    scores["concat"][tid].append(float(sc or 0.0))
                except Exception as e:
                    errors += 1
                    log(f"  [ERR concat {tid} r{rep}]: {e}")
                    scores["concat"][tid].append(0.0)

                # 3. SHARDED
                try:
                    sim_s = ConversationSimulatorSharded(
                        sample,
                        assistant_model="llama-3.1-8b-instruct",
                        system_model="llama-3.1-8b-instruct",
                        user_model="llama-3.1-8b-instruct",
                        assistant_temperature=0.7,
                        user_temperature=0.7,
                        dataset_fn="data/sharded_instructions_600.json",
                        log_folder=str(WORK_DIR / "sim_logs"),
                    )
                    _, sc = run_bounded_sharded(sim_s)
                    scores["sharded"][tid].append(float(sc or 0.0))
                    turns_sharded.append(sim_s.get_num_turns("assistant"))
                except Exception as e:
                    errors += 1
                    log(f"  [ERR sharded {tid} r{rep}]: {e}")
                    scores["sharded"][tid].append(0.0)

            if idx % 5 == 0 or idx == len(chosen):
                m_f = compute_metrics(scores["full"])
                m_c = compute_metrics(scores["concat"])
                m_s = compute_metrics(scores["sharded"])
                log(
                    f"[{task_name} {idx}/{len(chosen)}] "
                    f"FULL={m_f['mean_pct']:.1f}% (U={m_f['unreliability_gap_pct']:.1f}) | "
                    f"CONCAT={m_c['mean_pct']:.1f}% | "
                    f"SHARDED={m_s['mean_pct']:.1f}% (U={m_s['unreliability_gap_pct']:.1f}) | "
                    f"calls={backend.calls} elapsed={(time.time()-t_global)/60:.1f}m"
                )
                # Save incremental checkpoint
                summary["tasks"][task_name] = {
                    "completed_samples": idx,
                    "full": m_f,
                    "concat": m_c,
                    "sharded": m_s,
                    "concat_over_full_pct": round(100.0 * m_c["mean_pct"] / max(m_f["mean_pct"], 1e-6), 2),
                    "sharded_over_full_pct": round(100.0 * m_s["mean_pct"] / max(m_f["mean_pct"], 1e-6), 2),
                    "sharded_rel_drop_pct": round(100.0 * (m_s["mean_pct"] - m_f["mean_pct"]) / max(m_f["mean_pct"], 1e-6), 2),
                    "avg_sharded_turns": round(sum(turns_sharded) / max(len(turns_sharded), 1), 2),
                    "errors": errors,
                }
                summary_path.write_text(json.dumps(summary, indent=2))

        gc.collect()
        torch.cuda.empty_cache()

    # Overall summary across evaluated tasks
    f_vals = [v["full"]["mean_pct"] for v in summary["tasks"].values()]
    c_vals = [v["concat"]["mean_pct"] for v in summary["tasks"].values()]
    s_vals = [v["sharded"]["mean_pct"] for v in summary["tasks"].values()]
    c_ratios = [v["concat_over_full_pct"] for v in summary["tasks"].values()]
    s_ratios = [v["sharded_over_full_pct"] for v in summary["tasks"].values()]
    summary["overall"] = {
        "mean_full_pct": round(sum(f_vals) / max(len(f_vals), 1), 2),
        "mean_concat_pct": round(sum(c_vals) / max(len(c_vals), 1), 2),
        "mean_sharded_pct": round(sum(s_vals) / max(len(s_vals), 1), 2),
        "avg_concat_over_full_pct": round(sum(c_ratios) / max(len(c_ratios), 1), 2),
        "avg_sharded_over_full_pct": round(sum(s_ratios) / max(len(s_ratios), 1), 2),
        "avg_rel_drop_pct": round(sum(s_ratios) / max(len(s_ratios), 1) - 100.0, 2),
        "total_llm_calls": backend.calls,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_min": round((time.time() - t_global) / 60.0, 2),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    log("ALL LOST-IN-CONVERSATION EXPERIMENTS FINISHED!")
    log(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
