# Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free (arXiv 2505.06708)

Repo: [`qiuzh20/gated_attention@f4c2a5f`](https://github.com/qiuzh20/gated_attention/tree/f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2) · Official Weights: [`QwQZh/gated_attention`](https://huggingface.co/QwQZh/gated_attention) · Date: 2026-12-14 · Verdict: **R2** · Authors notified: [qiuzh20/gated_attention#14](https://github.com/qiuzh20/gated_attention/issues/14)

## Paper Claims
*Gated Attention for Large Language Models* (Zihan Qiu et al., Qwen Team / Alibaba, NeurIPS 2025 Best Paper Award) applies a query-dependent sigmoid gate immediately after scaled dot-product attention (`SDPA`) — either `headwise` or `elementwise` — and reports in Table 4 (on the `15A2B` MoE model):
1. Reduction of attention sink (`F-Attn`) from `0.467` (`baseline`) to `0.073` (`headwise`) and `0.048` (`elementwise`), and reduction of massive activations (`M-Act`) from `1053` to `98` and `94`.
2. Sparse query-dependent gate scores (`Gate Score`): `0.172` (`headwise`) and `0.116` (`elementwise`).
3. Improved language modeling quality and long-context stability.

## What We Ran
- **Hardware**: Google Colab **NVIDIA Tesla T4 (15 GB VRAM)**, `fp16` (ephemeral VM `2505-06708`, terminated on completion).
- **Software**: PyTorch `2.14.1+cu130`, `transformers` running upstream `modeling_qwen3.py` unmodified (`attn_implementation="eager"` for attention weights in O1/O2; standard `sdpa` for PPL in O3).
- **Checkpoints evaluated**: the 3 official checkpoints published on Hugging Face (`QwQZh/gated_attention`): `1B_baseline`, `1B_gate_headwise`, and `1B_gate_elementwise` (28-layer dense architecture, 16 heads, `head_dim=128`, ~1.7B parameters).
- **Commands**:
  - Launcher: [`scripts/run_on_colab.sh`](scripts/run_on_colab.sh) (`COLAB_GPU=T4`).
  - Evaluator: [`scripts/run_gated_attn_colab.py`](scripts/run_gated_attn_colab.py).
  - O1 & O2: 24 passages from `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split, `seq_len=512`; `seq_len=1024` from `objectives.md` was not executed for O1/O2), recording `F-Attn`, `M-Act` (28-layer mean and global max of $\max |h_\ell|$), and `Gate Score` (mean $\sigma(\text{gate})$).
  - O3 (additional check): WikiText-2 `test` perplexity over 16 contiguous chunks at `ctx = 512, 1024, 2048, 4096`.
- **Wall-clock**: `6 min 30 s` (`23:53–23:59 UTC`).
- **Colab compute**: `~0.14` units (T4 session; account balance moved from `2459.29` to `2458.03 u.` with 2–3 concurrent sessions active, see `logs/colab_usage_*.txt`).

## Results
Global verdict is **R2** (corrected from initial R3): all three released `1B_*` checkpoints run without patches and show qualitative reductions in `F-Attn` and `M-Act` with `elementwise < headwise < baseline`, but Table 4 reports the `15A2B` MoE model (whose weights are not released on `QwQZh/gated_attention`). Absolute values differ across scales (`M-Act` `11,208` vs. `1,053`; `Gate Score` `0.3886`/`0.3174` vs. `0.172`/`0.116`, above our pre-registered `< 0.25` threshold), so O1 and O2 are qualitative (`≈`) and the pre-registered R2 scale-discrepancy criterion applies.

| Claim | Published (Table 4, 15A2B MoE) | Obtained (official `1B_*` dense, T4, `seq_len=512`) | Verdict |
| --- | --- | --- | --- |
| **O1a — `F-Attn` (token-0 attention sink)** | `0.467` (base) → `0.073` (head) → `0.048` (elem) | `0.3523` (base) → `0.0491` (head, `7.2× ↓`) → `0.0188` (elem, `18.7× ↓`) | **≈** |
| **O1b — `M-Act` (massive activations)** | `1053` (base) → `98` (head) → `94` (elem) | 28-layer mean: `11,208.36` → `146.64` (`76.4× ↓`) → `85.39` (`131.3× ↓`)<br>Global max: `17,456.0` → `641.0` → `368.75` | **≈** |
| **O2 — `Gate Score` ($\mathbb{E}[\sigma(\text{gate})]$)** | `0.172` (head) > `0.116` (elem); criterion `< 0.25` | `0.3886` (head) > `0.3174` (elem); both `> 0.25` | **≈** |

### Additional Checks (not a published Table 4 number)
| Check | Reference | Obtained (16 chunks WikiText-2 `test`, T4) | Verdict |
| --- | --- | --- | --- |
| **O3 — WikiText-2 PPL (`ctx=512 / 1024 / 2048 / 4096`)** | No WikiText-2 PPL table in paper | `base`: `15.3885 / 10.0304 / 9.6848 / 9.4592`<br>`head`: `15.6013 / 10.1246 / 9.6566 / 9.3798`<br>`elem`: `15.3785 / 10.0195 / 9.6969 / 9.4214` | **≈** |

Differences in O3 are `< 1%` across 16 chunks, and `1B_gate_headwise` has slightly higher (worse) PPL than `1B_baseline` at `ctx=512` (`15.6013` vs. `15.3885`) and `ctx=1024` (`10.1246` vs. `10.0304`), while both gated models are slightly lower at `ctx=4096`.

### Per-Layer Summary
- In `1B_baseline`, layers 0–5 stay at `M-Act < 83` and `F-Attn < 0.06`, then layer 6 jumps to `11,410.67` and layers 7–26 stay near `15,098.33`, while `F-Attn` ranges `0.31–0.63`.
- In `1B_gate_headwise`, `F-Attn` stays `≤ 0.134` and `M-Act ≤ 582.25`.
- In `1B_gate_elementwise`, `F-Attn` stays `≤ 0.046` and `M-Act ≤ 354.02`.
- Peak T4 VRAM (`fp16`): `10.20 GB` (`baseline` / `headwise`) and `10.25 GB` (`elementwise`).

All numbers are archived in [`logs/gated_attn_summary.json`](logs/gated_attn_summary.json) and [`logs/colab_run.log`](logs/colab_run.log).

## Paper vs. Code Differences
- **Released checkpoint scale**: Table 4 reports `15A2B` MoE numbers, whereas `QwQZh/gated_attention` releases only the three dense `1B_*` (~1.7B) checkpoints. Possible cause (not verified): model architecture and scale differences between dense 1.7B and 15A2B MoE may explain why `Gate Score` (`0.3886`/`0.3174`) exceeds `0.25` and `baseline` `M-Act` reaches `11,208`.
- **HF config type**: checkpoint `config.json` files set `"model_type": "qwen2"` while the repo class is `Qwen3ForCausalLM` (`modeling_qwen3.py`), emitting a `transformers` warning while loading the weights.

## Fixes Required
None. Upstream `modeling_qwen3.py` ran unmodified.

## Limitations
- `15A2B` MoE checkpoints from Table 4 are not publicly available on Hugging Face.
- O1/O2 were executed at `seq_len=512` only (`seq_len=1024` omitted).
- PPL was evaluated up to `ctx = 4096` over 16 WikiText-2 chunks; 32K–128K RULER/YaRN extrapolation was not run.

## Cost
- **Wall-clock**: `6 min 30 s` on Colab Tesla T4.
- **Colab compute**: `~0.14` units (balance delta across concurrent sessions in `logs/colab_usage_*.txt`).
- **Peak local disk**: `~10 MB` (`src/` + logs).
