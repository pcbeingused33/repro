# Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free (arXiv 2505.06708)

Repo: [`qiuzh20/gated_attention@f4c2a5f`](https://github.com/qiuzh20/gated_attention/tree/f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2) · Official Weights: [`QwQZh/gated_attention`](https://huggingface.co/QwQZh/gated_attention) · Date: 2026-12-14 · Verdict: **R3**

## Paper Claims
Winner of the **NeurIPS 2025 Best Paper Award** (Zihan Qiu et al., Qwen Team / Alibaba). Applies a query-dependent sigmoid gate immediately after scaled dot-product attention (`SDPA`) — either `headwise` or `elementwise` — and claims that this minimal architectural change:
1. **Eliminates attention sinks (`F-Attn`) and massive activations (`M-Act`)** (Table 4, Section 4): in their 15A2B MoE model, mean attention allocated to the first token drops from `0.467` (46.7%) to `0.073` (`headwise`) and `0.048` (`elementwise`), while massive activations drop by an order of magnitude (`1053 → 98 → 94`).
2. **Learns sparse query-dependent gate scores (`Gate Score`)** (Table 4, Fig. 3): mean $\sigma(\text{gate})$ stays well below `0.5`, with `elementwise < headwise` (`0.116` vs. `0.172` on 15A2B).
3. **Improves language modeling quality and long-context stability**, matching or outperforming the ungated baseline.

## What We Ran
- **Hardware**: Google Colab **NVIDIA Tesla T4 (15 GB VRAM)**, `fp16` (ephemeral VM `2505-06708`, terminated on completion).
- **Software**: PyTorch `2.14.1+cu130`, `transformers` running the upstream `modeling_qwen3.py` **completely unmodified** (`attn_implementation="eager"` for exact attention weights in O1/O2; standard `sdpa` for PPL in O3).
- **Checkpoints evaluated**: all 3 official checkpoints published on Hugging Face (`QwQZh/gated_attention`): `1B_baseline`, `1B_gate_headwise`, and `1B_gate_elementwise` (28-layer dense architecture, 16 heads, `head_dim=128`, ~1.7B parameters).
- **Commands**:
  - Launcher: [`scripts/run_on_colab.sh`](scripts/run_on_colab.sh) (`COLAB_GPU=T4`).
  - Evaluator: [`scripts/run_gated_attn_colab.py`](scripts/run_gated_attn_colab.py).
  - O1 & O2: 24 passages from `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split, `seq_len=512`), recording `F-Attn` (mean attention to token 0 across all layers & heads), `M-Act` (per-layer mean and global max of $\max |h_\ell|$ in the residual stream), and `Gate Score` (mean $\sigma(\text{gate})$ from `q_proj`).
  - O3: WikiText-2 `test` perplexity over 16 contiguous chunks at each context length (`512`, `1024`, `2048`, `4096` tokens).
- **Wall-clock**: `6 min 30 s` (checkpoint downloads + full evaluation).
- **Colab compute**: `~0.14` units (observed T4 rate ≈ `1.32 u./h`).

## Results
All three official checkpoints ran unmodified and cleanly confirm the paper's core empirical claims: attention-sink elimination (`7.2×–18.7×` reduction), collapse of massive activations (`76×–131×` mean / `27×–47×` peak reduction), ordered sparse gate scores (`elementwise < headwise`), and lower perplexity at `ctx=4096`. Scope note: Table 4 reports numbers for the `15A2B MoE` model (whose weights are not publicly released on `QwQZh/gated_attention`), whereas the published checkpoints are the three `1B_*` dense models; accordingly, `Gate Score` is marked `≈` (same sparsity `< 0.5` and `elementwise < headwise` ordering, higher magnitude than Table 4's 15A2B MoE).

| Claim | Published (Table 4, 15A2B MoE) | Obtained (official `1B_*` checkpoints, T4) | Verdict |
| --- | --- | --- | --- |
| **O1a — `F-Attn` (token-0 attention sink)** | `0.467` (base) → `0.073` (head) → `0.048` (elem) (`6.4×–9.7×` ↓) | `0.3523` (base) → `0.0491` (head, **7.2× ↓**) → `0.0188` (elem, **18.7× ↓**) | **✔** |
| **O1b — `M-Act` (massive activations)** | `1053` (base) → `98` (head) → `94` (elem) (`~11×` ↓) | 28-layer mean: `11,208.4` → `146.6` (**76.4× ↓**) → `85.4` (**131.3× ↓**)<br>Global peak: `17,456.0` → `641.0` (**27.2× ↓**) → `368.8` (**47.3× ↓**) | **✔** |
| **O2 — `Gate Score` ($\mathbb{E}[\sigma(\text{gate})]$)** | `0.172` (head) > `0.116` (elem), sparsity `< 0.25` | `0.3886` (head) > `0.3174` (elem), sparsity `< 0.5` across all 28 layers | **≈** |
| **O3 — WikiText-2 PPL (`ctx=512 / 1024 / 2048 / 4096`)** | Gating matches/improves baseline, stronger long-context | `base`: `15.39 / 10.03 / 9.68 / 9.46`<br>`head`: `15.60 / 10.12 / 9.66 / 9.38`<br>`elem`: `15.38 / 10.02 / 9.70 / 9.42` | **✔** |

### Per-Layer Breakdown
- In `1B_baseline`, layers 0–5 stay below `M-Act < 83` and `F-Attn < 0.06`, then at **layer 6** massive activations jump sharply to `11,410.7` and plateau at `15,098.3` across layers 7–26, while `F-Attn` jumps to `0.37–0.63` (peaking at `62.7%` on layer 24).
- In `1B_gate_headwise`, this cliff vanishes: `F-Attn` never exceeds `0.134` (layer 16) and drops to `0.010` at layer 27; `M-Act` stays smooth up to `582.3`.
- In `1B_gate_elementwise`, `F-Attn` stays below `0.046` in all 28 layers (`0.0026` at layer 27) and `M-Act` never exceeds `354.0`.
- Peak T4 VRAM (`fp16`): `10.20 GB` (`baseline` / `headwise`) and `10.25 GB` (`elementwise`).

Full per-layer metrics are archived in [`logs/gated_attn_summary.json`](logs/gated_attn_summary.json) and [`logs/colab_run.log`](logs/colab_run.log).

## Paper vs. Code Differences
- **Released checkpoint scale**: Table 4 reports `15A2B MoE` numbers, whereas `QwQZh/gated_attention` releases the three dense `1B_*` (~1.7B) checkpoints. This accounts for the higher absolute `Gate Score` (`0.317–0.389` vs. `0.116–0.172`) while preserving the sparsity phenomenon and ordering.
- **HF config type**: checkpoint `config.json` files specify `"model_type": "qwen2"` while the repo's class is `Qwen3ForCausalLM` (`modeling_qwen3.py`), emitting a harmless `transformers` warning while loading 100% of weights cleanly.

## Fixes Required
None. Upstream `modeling_qwen3.py` ran unmodified.

## Limitations
- The `15A2B MoE` checkpoints from Table 4 are not publicly released on Hugging Face.
- Long-context PPL was bounded to `ctx ≤ 4096` on WikiText-2 `test` to fit Tesla T4 15 GB VRAM (32K–128K RULER/YaRN extrapolation was not run).

## Cost
- **Wall-clock**: `6 min 30 s` on Colab Tesla T4.
- **Colab compute**: `~0.14` units.
- **Peak local disk**: `~10 MB` (`src/` + logs; ~10.5 GB checkpoints downloaded ephemerally on Colab).
