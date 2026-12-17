# Reproduction Objectives — Valen-Decision-1.5 (`arXiv:2612.19976`)

- **Paper**: *Valen-Decision-1.5 Technical Report* — Valen Team (Shanghai Jiao Tong University, Fudan University, `arXiv:2612.19976v1`, 12 Dec 2026)
- **Official repository**: `https://github.com/Valen-Team/Valen` @ `905e8953a1ce962b444ee829843cc4016e12dee9`
- **Public models (Hugging Face, Apache 2.0)**: `Valen-Team/Valen-Decision-1.5-0.8B` (`857M`) and `Valen-Team/Valen-Decision-1.5-2B` (`2.22B`)
- **Official public benchmarks**:
  - `Valen-Team/VisualDecisionBench` (`visualdecisionbench_image.jsonl`, `1,700` image decisions)
  - Public `JevBench` (`fstandhartinger/jevbench` @ `bb05a335`, `231` text decisions across 3 difficulty tiers)
- **Pre-registration date**: 2026-12-17 (committed and pushed before executing any repository code)
- **Planned environment**: Local `NVIDIA GeForce RTX 5060 Ti` (`8 GB` VRAM, Blackwell `sm_120`, isolated `bin/caja --gpu`, `0` Colab compute units), running unmodified `evaluation.jevbench.evaluate`, `evaluation.visualdecisionbench.evaluate`, and `pytest` with `--attn-implementation sdpa`. Compatibility note: `pyproject.toml` pins `torch==2.6.0`, whereas Blackwell (`sm_120`) requires `torch>=2.7+cu128`; the exact resolved PyTorch version will be documented.

## Explicit Exclusions
- `4B`, `9B`, and `27B` checkpoints on the `8 GB` local GPU (exceed BF16 VRAM).
- `VDB-Video` (`7,143` 16-frame clips) and external Decision Index tracks in this initial local pass.

## Objectives and Tolerances

### O1 (Primary) — Accuracy and Scaling on `VisualDecisionBench-Image` (`n = 1,700`) and Public `JevBench` (`n = 231`), Table 3 (p. 7)
Run unmodified `python -m evaluation.visualdecisionbench.evaluate` (on `visualdecisionbench_image.jsonl`, `execution=shared_state`, `attn_implementation=sdpa`) and `python -m evaluation.jevbench.evaluate` (on the pinned `231`-task snapshot):
- **`Valen-Decision-1.5-0.8B`**:
  - `VDB-Image` accuracy: published **`77.76%`** (Table 3, p. 7). Tolerance: **`±1.5 pp`**.
  - `JevBench` accuracy: published **`74.46%`** (Table 3, p. 7). Tolerance: **`±2.0 pp`**.
- **`Valen-Decision-1.5-2B`**:
  - `VDB-Image` accuracy: published **`83.53%`** (Table 3, p. 7). Tolerance: **`±1.5 pp`**.
  - `JevBench` accuracy: published **`80.95%`** (Table 3, p. 7). Tolerance: **`±2.0 pp`**.
- **Monotonic scaling `2B > 0.8B`**:
  - Strictly higher accuracy for `2B` over `0.8B` on both `VDB-Image` and `JevBench`, with lower `NLL` and lower `Brier score`.

### O2 (Secondary) — Official Unit Test Suite
- Run `pytest -q tests/common tests/qwen` inside the isolated environment.
- Pass criterion (`✔`): `0` failures on offline unit tests.
