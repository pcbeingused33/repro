# Reproduction Objectives — Gated Attention for LLMs (arXiv:2505.06708)

- **Paper**: *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* (Zihan Qiu et al., Qwen Team / Alibaba, **NeurIPS 2025 Best Paper Award**)
- **Repository**: `qiuzh20/gated_attention` · **Official checkpoints**: `QwQZh/gated_attention` (`1B_baseline`, `1B_gate_headwise`, `1B_gate_elementwise`)
- **Hardware**: Google Colab **NVIDIA Tesla T4 (15 GB VRAM)**, `fp16`/`fp32`.
- **Date fixed**: 2026-12-14

## Numerical Claims Fixed Before Execution (Table 4 & Section 4)

### O1 — Elimination of Attention Sink (`F-Attn`) and Massive Activations (`M-Act`)
- Evaluate all 3 official checkpoints (`1B_baseline`, `1B_gate_headwise`, `1B_gate_elementwise`) on natural-language sequences (WikiText-2 `test`, `seq_len=512`):
  - **Published reference (Table 4, 15A2B MoE model)**:
    - `Baseline`: `F-Attn = 0.467` (46.7% mean attention to token 0), `M-Act = 1053`
    - `SDPA Headwise Gate`: `F-Attn = 0.073`, `M-Act = 98`
    - `SDPA Elementwise Gate`: `F-Attn = 0.048`, `M-Act = 94`
  - Verify on the authors' official released 1.7B dense checkpoints that post-SDPA gating dramatically reduces `F-Attn` (from tens of % to <10%) and cuts `M-Act` by ~1 order of magnitude, preserving `gate_elementwise ≤ gate_headwise ≪ baseline`.

### O2 — Gate Sparsity (`Gate Score`, Table 4 & Fig. 3)
- Measure per-layer and global mean $\sigma(\text{gate})$ via a hook on `q_proj`:
  - **Published reference (Table 4, 15A2B MoE)**: `gate_elementwise ≈ 0.116`, `gate_headwise ≈ 0.172` (high sparsity near 0, `elementwise < headwise < 0.25`).

### O3 — Language Modeling Perplexity (PPL) & Long-Context Extrapolation (`512`, `1024`, `2048`, `4096`)
- Compare WikiText-2 `test` perplexity across all 3 official checkpoints over increasing context lengths, verifying that gated variants match or outperform the `baseline` and exhibit stronger long-context stability.

## Global Verdict Criteria
- **R3** if all 3 official checkpoints run without patches, O1 confirms drastic reduction of `F-Attn` and `M-Act` (`elementwise ≤ headwise ≪ baseline`), O2 confirms gate sparsity (`elementwise < headwise`), and O3 confirms PPL improvement.
- **R2** if checkpoints are missing or scale differences (released 1.7B dense vs. Table 4 15A2B MoE) prevent verification.
- **R4** if the official gated checkpoints fail to reduce `F-Attn` or `M-Act` relative to `baseline`.
