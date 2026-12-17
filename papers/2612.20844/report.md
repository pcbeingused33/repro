# Empirical Reproduction Report — `2612.20844` (Delta-Softmax Attention)

- **Paper**: *Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling* (Ping Guo, Tiantian Zhang, Rui Zhang, Xiaotian Song, Xi Lin, Mingxuan Yuan, [arXiv:2612.20844](https://arxiv.org/abs/2612.20844))
- **Upstream repository**: [pgg3/delta-softmax@3b22fcd](https://github.com/pgg3/delta-softmax/tree/3b22fcd801eaabd3538bb1dcf3a57bbe37f28f30) (unmodified; `git diff` empty) · Checkpoint: [pgg3/Qwen3.5-9B-DeltaSoftmax](https://huggingface.co/pgg3/Qwen3.5-9B-DeltaSoftmax) on `Qwen/Qwen3.5-9B`
- **Pre-registered objectives**: [objectives.md](objectives.md)
- **Verdict**: **R3**
- **Compute**: Google Colab NVIDIA L4 23.66 GB (`~1.7` Colab units total; `23m 11s` main run)
- **Authors notified**: [pgg3/delta-softmax#2](https://github.com/pgg3/delta-softmax/issues/2)

## Results

Unmodified `pgg3/delta-softmax@3b22fcd` (`torch==2.15.0+cu132`, `transformers==5.3.0`, `flash-linear-attention==0.6.1`, Colab L4 23.66 GB) reproduces both pre-registered static-pool 262K scaling regimes from Section 4.3 / Table 16 **to the exact byte** (✔): **`O1a` (`640 MB` pool)** holds constant at **`689.06 MB`** (`722,532,480` bytes, `0.0 B/tok` slope, `12.0×` below `8,241 MB` full KV, flat `14.76–14.80 tok/s` decode from 32K to 262K), and **`O1b` (`2,048 MB` pool)** holds constant at **`2,097.06 MB`** (`2,198,927,840` bytes, `0.0 B/tok` slope, `3.9×` below `8,241 MB`, `13.56–13.60 tok/s` from 131K to 262K). All `O2` checks pass (`pytest -q`: `13 passed`; CUDA `--mode smoke`: `0.0 B/tok`; `--mode generate --pool-mb 640`: `558` chars coherent output, ✔). `O1c` (`Unlimited`) was skipped on 22 GB L4 (`< 32 GB`, `—`). Reports unpinned `transformers>=5.0.0` breaking two `Qwen3_5` APIs under `transformers==5.27.1`.

### Table 16 & O2 Verification Summary

| Objective | Command / Regime | Measured | Paper (Table 16 / Bundled JSON) | Δ | Tol. | Status |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| **O1a** | `profile-262k --pool-mb 640` — 262K allocated state | `689.06 MB` (`722,532,480 B`) | `689 MB` (`722,532,480 B`) | `0 B` (`0.00%`) | `±1.0%` | ✔ |
| **O1a** | `profile-262k --pool-mb 640` — marginal slope | `0.0 B/tok` | `0.0 B/tok` | `0.0` | `±0.01` | ✔ |
| **O1b** | `profile-262k --pool-mb 2048` — 262K allocated state | `2,097.06 MB` (`2,198,927,840 B`) | `2,097 MB` (`2,198,927,840 B`) | `0 B` (`0.00%`) | `±1.0%` | ✔ |
| **O1b** | `profile-262k --pool-mb 2048` — marginal slope | `0.0 B/tok` | `0.0 B/tok` | `0.0` | `±0.01` | ✔ |
| **O1c** | `profile-262k --pool-mb 0` (`Unlimited`) | skipped (`23.66 GB < 32 GB`) | `5,292 MB` / `17.97 KiB/tok` | — | `±10%` | — |
| **O2a** | `pytest -q` (`test_operator_and_runtime` + `test_results_integrity`) | `13 passed, 0 failed` (`11.58 s`) | `0 failed` | `0` | exact | ✔ |
| **O2b** | `demo_qwen35_9b_deltasoftmax.py --mode smoke --device cuda` | `0.0 B/tok` (`253,920 B`, `226` evicted) | `0.0 B/tok` | `0.0` | exact | ✔ |
| **O2c** | `demo_qwen35_9b_deltasoftmax.py --mode generate --pool-mb 640` | `rc=0`, `558` chars, `150` active tok | coherent reply | — | `rc=0` | ✔ |

### Constant-Memory Scaling Trajectory on NVIDIA L4 (`O1a` & `O1b`)

| Context Length | `640 MB` Alloc / Active (MB) | `640 MB` L4 Decode (tok/s) | `2,048 MB` Alloc / Active (MB) | `2,048 MB` L4 Decode (tok/s) |
| ---: | :---: | ---: | :---: | ---: |
| `4,096` | `689.06` / `181.19` | `6.42` | `2,097.06` / `181.19` | `15.25` |
| `16,384` | `689.06` / `577.05` | `6.92` | `2,097.06` / `577.05` | `14.97` |
| `32,768` | `689.06` / `689.06` | `14.80` | `2,097.06` / `1,050.75` | `14.55` |
| `65,536` | `689.06` / `689.06` | `14.77` | `2,097.06` / `1,866.73` | `13.86` |
| `131,072` | `689.06` / `689.06` | `14.78` | `2,097.06` / `2,097.06` | `13.60` |
| `196,608` | `689.06` / `689.06` | `14.77` | `2,097.06` / `2,097.06` | `13.56` |
| `262,144` | `689.06` / `689.06` | `14.76` | `2,097.06` / `2,097.06` | `13.59` |

*(Note: L4 decode throughput is recorded descriptively; the paper reports `~33.4 tok/s` on a faster datacenter GPU. The lower `6.42–6.92 tok/s` at 4K/16K on the first `640 MB` run reflects initial Triton JIT compilation warmup before stabilizing at `14.76–14.80 tok/s` from 32K through 262K.)*

### Packaging & Dependency Findings (`transformers>=5.0.0`)
Installing `pyproject.toml` directly (`transformers>=5.0.0`, no upper bound, no `flash-linear-attention`) resolves to `transformers==5.27.1` and fails on two internal Hugging Face `Qwen3_5` API changes (logs preserved in [logs/transformers_5_27_1_breakage/](logs/transformers_5_27_1_breakage/)):
1. `delta_softmax/qwen35/stateful_gdn.py:416`: `AttributeError: 'Qwen3_5GatedDeltaNet' object has no attribute 'recurrent_gated_delta_rule'` on CUDA when `flash-linear-attention` is absent (`pytest` passed 13/13 only because CPU tests take the `torch_recurrent_gated_delta_rule` branch).
2. `delta_softmax/qwen35/model.py:863`: `TypeError: Qwen3_5TextRotaryEmbedding.__init__() got an unexpected keyword argument 'device'`.

Pinning `transformers==5.3.0`, installing `flash-linear-attention`, and uninstalling the conflicting optional `kernels` package resolves both errors with zero edits to upstream code.

All measured figures come directly from [logs/deltasoftmax_summary.json](logs/deltasoftmax_summary.json), [logs/o1a_640mb.out](logs/o1a_640mb.out), [logs/o1b_2048mb.out](logs/o1b_2048mb.out), [logs/o2_pytest.out](logs/o2_pytest.out), [logs/o2_smoke.out](logs/o2_smoke.out), and [logs/o2_generate_640mb.out](logs/o2_generate_640mb.out).

## Environment & Reproduction Scripts
- **Hardware**: Google Colab NVIDIA L4 (23.66 GB VRAM), Linux x86_64
- **Software**: Python `3.12.3`, `torch==2.15.0+cu132`, `triton==3.9.0`, `transformers==5.3.0`, `flash-linear-attention==0.6.1`, `safetensors==0.8.0`
- **Scripts**: [scripts/run_deltasoftmax_colab.py](scripts/run_deltasoftmax_colab.py), [scripts/run_on_colab.sh](scripts/run_on_colab.sh)
- **Logs**: [logs/deltasoftmax_summary.json](logs/deltasoftmax_summary.json), [logs/o1a_640mb.out](logs/o1a_640mb.out), [logs/o1b_2048mb.out](logs/o1b_2048mb.out), [logs/o2_pytest.out](logs/o2_pytest.out), [logs/o2_smoke.out](logs/o2_smoke.out), [logs/o2_generate_640mb.out](logs/o2_generate_640mb.out)
