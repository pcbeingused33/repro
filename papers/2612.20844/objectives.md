# Pre-registered objectives — `2612.20844`

- **Paper**: *Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling* (Ping Guo, Tiantian Zhang, Rui Zhang, Xiaotian Song, Xi Lin, Mingxuan Yuan, arXiv:2612.20844)
- **Repository**: `https://github.com/pgg3/delta-softmax` (commit `3b22fcd801eaabd3538bb1dcf3a57bbe37f28f30`)
- **Public checkpoints**: `Qwen/Qwen3.5-9B` + public erasure adapter `pgg3/Qwen3.5-9B-DeltaSoftmax` (`135.8 MB`)
- **Planned compute**: Google Colab GPU (`A100` 40 GB / `G4` 96 GB, or `L4` 22 GB fallback for the `640 MB` and `2,048 MB` static-pool profiles).

## Objectives

- **O1 (Primary — Constant-memory `0.0 B/tok` scaling up to 262K tokens on `Qwen3.5-9B-DeltaSoftmax`, Section 4.3 / Table 16)**:
  - Run the official profiler `scripts/demo_qwen35_9b_deltasoftmax.py --mode profile-262k` with `Qwen/Qwen3.5-9B` + `pgg3/Qwen3.5-9B-DeltaSoftmax` (`kv_dtype=bf16`, `lengths=4096,16384,32768,65536,131072,196608,262144`) in the following regimes:
    - **O1a (`pool_mb=640.0`)**: allocated state at 4K, 131K, and 262K = `689 MB` (`689.06 MB`), marginal slope = `0.0 B/tok` (`12.0×` smaller than the published `8,241 MB` full-memory KV cache).
    - **O1b (`pool_mb=2048.0`)**: allocated state at 4K, 131K, and 262K = `2,097 MB` (`2,097.06 MB`), marginal slope = `0.0 B/tok` (`3.9×` smaller than `8,241 MB`).
    - **O1c (`pool_mb=0.0`, Unlimited, if the allocated GPU has `>= 32 GB` VRAM)**: active-state marginal slope ≈ `17.97 KiB/tok` (`−43.8%` vs. `32.0 KiB/tok` full KV), 262K active state ≈ `5,292 MB`.
  - **Success criterion (`✔`)**:
    - For `O1a` and `O1b`: `marginal_bytes_per_tok == 0.0` (tolerance `±0.01 B/tok`) and allocated state at 262K within `±1.0%` of `689.06 MB` (`O1a`) and `2,097.06 MB` (`O1b`).
    - For `O1c` (if `>= 32 GB` GPU is available): slope reduction `>= 35%` relative to `32.0 KiB/tok` and 262K active state within `±10%` of `5,292 MB`.
    - Note: `decode_tok_per_s` depends on GPU hardware and is recorded as a descriptive metric rather than a pass/fail threshold.
- **O2 (Secondary — Official test suite, `0.0 B/tok` smoke check, and end-to-end generation)**:
  - Run `pytest -q` (`tests/test_operator_and_runtime.py` and `tests/test_results_integrity.py`).
  - Run `scripts/demo_qwen35_9b_deltasoftmax.py --mode smoke` on CUDA (`marginal_bytes_per_token == 0.0`).
  - Run `scripts/demo_qwen35_9b_deltasoftmax.py --mode generate --pool-mb 640 --max-new-tokens 128` with `pgg3/Qwen3.5-9B-DeltaSoftmax` and verify non-empty output and active-memory telemetry.
  - **Success criterion (`✔`)**: 100% pass in `pytest -q` (`0 failed`), `smoke` reports `marginal_bytes_per_token == 0.0`, and `generate` succeeds with non-empty output.

## Explicitly excluded
- From-scratch pretraining of 125M / 345M models (Exp. 2 / 2b) and RLSE/GRPO training of `Qwen3.5-9B`.
- Full re-evaluation of the 13-task NVIDIA RULER suite up to 128K (100 samples × 13 tasks × 6 lengths × 4 models) and EvalScope / LongBench v2 suite (exceeds the 80 Colab-unit per-paper budget; bundled JSON artifacts under `results/` are audited via `test_results_integrity.py`).
