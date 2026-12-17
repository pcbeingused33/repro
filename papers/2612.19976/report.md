# Valen-Decision-1.5 Technical Report (arXiv:2612.19976)

Repo: [Valen-Team/Valen@905e895](https://github.com/Valen-Team/Valen/tree/905e8953a1ce962b444ee829843cc4016e12dee9) · Date: 2026-12-17 · Verdict: **R3**

## What the paper claims
*Valen-Decision-1.5 Technical Report* (Valen Team, Shanghai Jiao Tong University & Fudan University, `arXiv:2612.19976v1`) introduces multimodal native decision models with probabilistic heads (`Choice`, `Noul`, `Score`). Table 3 (p. 7) reports for the public `Valen-Decision-1.5-0.8B` and `Valen-Decision-1.5-2B` releases:
- `VisualDecisionBench-Image` (`n = 1,700` accuracy questions / `2,000` total questions): `77.76%` (`0.8B`) and `83.53%` (`2B`).
- Public `JevBench` (`fstandhartinger/jevbench` @ `bb05a335`, `n = 231`): `74.46%` (`0.8B`) and `80.95%` (`2B`).

## What we ran
- **Hardware**: Local `NVIDIA GeForce RTX 5060 Ti` (`8 GB` VRAM, Blackwell `sm_120`, offline sandbox, **`0` Colab units**).
- **Resolved software** (`Python 3.12`): `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128`, `transformers==5.4.0`, `peft==0.18.1`, `huggingface_hub==1.7.1`, `numpy==2.5.5`, `pillow==13.0.0`, `av==16.1.0`, `pytest==8.4.2`.
- **Upstream code**: unmodified (`git diff` empty).
  - **VDB-Image (`n = 1,700` accuracy / `2,000` questions, `1,402` records)**: unmodified `python -m evaluation.visualdecisionbench.evaluate --model <snapshot> --data /tmp/vdb/visualdecisionbench_image.jsonl --device cuda --attn-implementation sdpa`.
  - **Public JevBench (`n = 231`)**: `evaluation.jevbench.evaluate` requires an internal training directory containing `checkpoint.pt` and does not accept published Hugging Face safetensors snapshots (`Valen-Team/Valen-Decision-1.5-*`). We ran `scripts/eval_jevbench_hf.py`, which reuses the repository's official `evaluation.jevbench.dataset` (`load_dataset`, `to_record`, `probabilities`), `evaluation.jevbench._upstream.scoring.score_task`, and `evaluation.jevbench.metrics.summarize_run` unchanged, substituting only the HF release loader (`AutoModel.from_pretrained(..., trust_remote_code=True)`) from `evaluation.visualdecisionbench.evaluate`.
  - **Unit tests (`O2`)**: `pytest -q tests/common tests/qwen --ignore=tests/common/test_public_decisions.py` (omitting only the FastAPI serving test).

## Results
Global verdict **R3**: all **O1** metrics (`VDB-Image` `0.8B`/`2B`, `JevBench` `0.8B`/`2B`, and monotonic `2B > 0.8B` scaling in accuracy, Brier, and NLL) and **O2** (`pytest`) pass within pre-registered tolerances.

| Claim | Published (Table 3, p. 7) | Obtained | Δ / Details | Tolerance | Verdict |
| --- | --- | --- | --- | --- | --- |
| **O1a** `0.8B` `VDB-Image` (`n = 1,700` acc / `2,000` q.) | `77.76%` | **`77.24%`** (`Brier 0.2674`, `NLL 0.7798`, `RPS 0.0310`) | `−0.52 pp` (`297.0 s`) | `±1.5 pp` | **✔** |
| **O1b** `2B` `VDB-Image` (`n = 1,700` acc / `2,000` q.) | `83.53%` | **`83.47%`** (`Brier 0.2003`, `NLL 0.6477`, `RPS 0.0269`) | `−0.06 pp` (`401.9 s`) | `±1.5 pp` | **✔** |
| **O1c** `0.8B` Public `JevBench` (`n = 231`) | `74.46%` | **`72.73%`** (`168/231`, `Brier 0.3257`, `NLL 0.5775`, `ECE 0.0947`) | `−1.73 pp` (`97.7 s`, `2.03 GB` VRAM) | `±2.0 pp` | **✔** |
| **O1d** `2B` Public `JevBench` (`n = 231`) | `80.95%` | **`80.09%`** (`185/231`, `Brier 0.2614`, `NLL 0.4805`, `ECE 0.0637`) | `−0.86 pp` (`114.5 s`, `4.56 GB` VRAM) | `±2.0 pp` | **✔** |
| **O1e** Monotonic scaling `2B > 0.8B` (acc ↑, Brier ↓, NLL ↓) | `2B > 0.8B` on both | `VDB`: `+6.24 pp`, `Brier −0.0671`, `NLL −0.1321`; `Jev`: `+7.36 pp`, `Brier −0.0643`, `NLL −0.0970` | holds on all 6 metrics | strict | **✔** |
| **O2** Official `pytest tests/common tests/qwen` | `0` failures | **`242 passed, 12 skipped, 0 failed`** (`14.34 s`) | `0` failures | `0` failures | **✔** |

## Differences between paper and code
- **`evaluation/jevbench/evaluate.py` does not load published Hugging Face releases**: it hashes and loads `checkpoint / "checkpoint.pt"` (internal training checkpoint format), raising `FileNotFoundError` on `Valen-Team/Valen-Decision-1.5-*` safetensors snapshots. We kept upstream `src/` untouched and evaluated JevBench via `scripts/eval_jevbench_hf.py` using the repo's official JevBench dataset/scoring/metrics modules paired with `AutoModel.from_pretrained(..., trust_remote_code=True)` from `evaluation/visualdecisionbench/evaluate.py`.
- **Blackwell (`sm_120`) PyTorch requirement**: `pyproject.toml` pins `torch==2.6.0`, which lacks `sm_120` kernels; we used `torch==2.10.0+cu128` without modifying upstream code.
- `JevBench` accuracy is slightly below Table 3 (`−1.73 pp` for `0.8B`, `−0.86 pp` for `2B`, both inside `±2.0 pp`). Possible cause (not verified): running the PyTorch fallback (`sdpa`) without optional `flash-linear-attention` / `causal-conv1d` kernels, or minor numerical differences between internal `checkpoint.pt` and the merged HF release.

## Required fixes
None in upstream `src/` (`git diff` empty).

## Limitations
- Evaluated `0.8B` and `2B` on local `8 GB` VRAM (`4B`, `9B`, `27B` exceed `8 GB` BF16 VRAM).
- `VDB-Video` (`7,143` clips) and external Decision Index suites were excluded in this local pass per pre-registration.

## Cost
- **Compute**: Local `RTX 5060 Ti` (`8 GB`), **`0` Colab units**.
- **Wall-clock time**: `VDB-Image` `~11 m 39 s` (`297.0 s` `0.8B` + `401.9 s` `2B`), `JevBench` `~3 m 32 s` (`97.7 s` `0.8B` + `114.5 s` `2B`), `pytest` `14.34 s`.
- **Peak disk**: `9.1 GiB` prior to cleanup of `src/.venv` and `tmp/`.

## Author notification
- Opened and verified: [Valen-Team/Valen#54](https://github.com/Valen-Team/Valen/issues/54) (2026-12-17).
