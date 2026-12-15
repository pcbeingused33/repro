# Reproduction Objectives — Gated Attention for LLMs (arXiv:2505.06708)

- **Paper**: *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* (Zihan Qiu et al., Qwen Team / Alibaba, **NeurIPS 2025 Best Paper Award**)
- **Repository**: `qiuzh20/gated_attention` · **Official weights**: `QwQZh/gated_attention` (`1B_baseline`, `1B_gate_headwise`, `1B_gate_elementwise`)
- **Hardware**: Google Colab **NVIDIA Tesla T4 (15 GB VRAM)**, `fp16`/`fp32`.
- **Date fixed**: 2026-12-14

## Primary Numerical Claims to Verify (Table 4 & Section 4)

### O1 — Elimination of Attention Sink (`F-Attn`) and Massive Activations (`M-Act`)
- Evaluate the 3 official checkpoints (`1B_baseline`, `1B_gate_headwise`, `1B_gate_elementwise`) on natural-language text sequences (WikiText-2 `test`, `seq_len=512` and `1024`):
  - **Published reference (Table 4, 15A2B model)**:
    - `Baseline`: `F-Attn = 0.467` (46.7% attention to the first token), `M-Act = 1053`
    - `SDPA Headwise Gate`: `F-Attn = 0.073`, `M-Act = 98`
    - `SDPA Elementwise Gate`: `F-Attn = 0.048`, `M-Act = 94`
  - Verify on the authors' official released 1.7B checkpoints that post-SDPA gating reduces `F-Attn` (from tens of % to <10%) and cuts `M-Act` by ~1 order of magnitude, with `gate_elementwise` ≤ `gate_headwise` ≪ `baseline`.

### O2 — Gate Sparsity (`Gate Score`, Table 4 & Fig. 3)
- Measure via a hook on `q_proj` the global and per-layer mean of $\sigma(\text{gate})$:
  - **Published reference (Table 4)**: `gate_elementwise ≈ 0.116`, `gate_headwise ≈ 0.172` (high sparsity concentrated near 0, `elementwise < headwise < 0.25`).

### O3 — Perplexity (PPL) and Long-Context Extrapolation (`512`, `1024`, `2048`, `4096`)
- Compare WikiText-2 `test` perplexity of the 3 official checkpoints across increasing context lengths, checking whether gated variants match or improve over `baseline` and exhibit better stability/extrapolation.

## Global Criteria
- **R3** if the 3 official checkpoints run without patches, O1 confirms reduction of `F-Attn` and `M-Act` (order `elementwise ≤ headwise ≪ baseline`), O2 confirms gate sparsity (`< 0.25`, `elementwise < headwise`), and O3 confirms PPL improvement.
- **R2** if checkpoints are missing or there are scale discrepancies (1.7B published on HF vs. 15A2B in Table 4, documented explicitly).
- **R4** if the official gated checkpoints fail to reduce `F-Attn` or `M-Act` relative to `baseline`.

## Execution status / deviations (added post-execution, 2026-12-14)
- **O1 sequence length**: O1 (`F-Attn`, `M-Act`) and O2 (`Gate Score`) were evaluated at `seq_len=512` (24 passages); `seq_len=1024` was not executed for `F-Attn`/`M-Act`/`Gate Score` (only for PPL in O3).
- **Model scale discrepancy (triggers R2 criterion)**: `QwQZh/gated_attention` releases only the dense `1B_*` (~1.7B) checkpoints, not the `15A2B` MoE model reported in Table 4. Absolute magnitudes differ (`M-Act` `11,208` vs. `1,053`; `Gate Score` `0.3886`/`0.3174` vs. `0.172`/`0.116`).
- **O2 threshold not met**: Both gated `1B_*` checkpoints yielded `Gate Score > 0.25` (`0.3886` headwise, `0.3174` elementwise), failing the `< 0.25` criterion set for R3.
- **O3 note**: WikiText-2 PPL across 16 chunks is not a published Table 4 metric; differences are `<1%` and `1B_gate_headwise` is slightly worse than `1B_baseline` at `ctx=512` and `ctx=1024`.
