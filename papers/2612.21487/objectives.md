# Pre-Registered Reproduction Objectives — FLEx: Thanks for Failing (`arXiv:2612.21487`)

- **Paper**: *Thanks for Failing: Better Test-Time Search from Wrong Attempts* (Zirui Wang, Shishir G. Patil et al., Meta FAIR & UC Berkeley, `arXiv:2612.21487`, 2026)
- **Official repository**: `https://github.com/facebookresearch/flex` @ `a00ac13105e5945203ca5d71eb748c8746376f80`
- **Model evaluated**: `Qwen/Qwen3-4B` (public Hugging Face weights)
- **Pre-registration date**: 2026-12-17 (committed and pushed prior to executing any upstream code)
- **Planned environment**: Google Colab **NVIDIA L4 (22 GB VRAM)**, Python `3.11`, exact pinned `requirements.txt` (`vllm==0.23.0`, `torch==2.11.0`, `transformers==5.12.0`, `math-verify==0.9.0`), `scripts/data_prep/setup_benchmarks.sh` (IFBench pinned at `1091c4c3`), `prep_ifbench.py`, and unmodified `scripts/core/run_eval.py`. Note from `REPRODUCE.md`: PyPI `torch==2.11.0` ships CUDA 13 whereas published runs used `+cu128`, drawing different trajectories (tolerances account for sampling variance).

## Objectives and Tolerances (Table 1, p. 6 — `Qwen-3 4B`)

### O1 — `Qwen-3 4B` on **IFBench** (`300` tasks, `seed=42`, `k=8`, `temp=0.7`, `--max_tokens 4096 --max_model_len 32768 --rope_scaling_factor 2.0`, Table 1 p. 6)
Run all three engine-matched arms (`--force_flex_engine` on baselines per `REPRODUCE.md`):
- **O1a — FLEx** (`--mode flex8 --flex_lambda 0.8 --flex_alpha 1e-5`):
  - Published (Table 1, p. 6): **`46.00%`** (`solve@8`) · Tolerance: **`±4.0 pp`** (`[42.00%, 50.00%]`)
- **O1b — Independent Sampling** (`--mode pass8 --force_flex_engine`):
  - Published (Table 1, p. 6): **`44.00%`** (`solve@8`) · Tolerance: **`±4.0 pp`** (`[40.00%, 48.00%]`)
- **O1c — Sequential Revision** (`--mode rev8 --force_flex_engine`):
  - Published (Table 1, p. 6): **`36.83%`** (`solve@8`) · Tolerance: **`±4.0 pp`** (`[32.83%, 40.83%]`)
- **Ordering check**: `FLEx > pass@8 > rev@8` (published: `+2.00 pp` over `pass@8`, `+9.17 pp` over `rev@8`).

### O2 — `Qwen-3 4B` on **AIME 2025** (`30` problems × `5` seeds `42..46`, `avg@5`, `--max_tokens 16384 --max_model_len 163840 --rope_scaling_factor 4.0`, Table 1 p. 6)
Executed if `max_model_len=163840` fits within the 22 GB L4 KV cache (if rejected for VRAM, recorded in deviations as `—`):
- **O2a — FLEx** (`--mode flex8 --flex_lambda 0.8 --flex_alpha 0.001`): **`44.00%`** (`±5.0 pp`)
- **O2b — Independent Sampling** (`--mode pass8 --force_flex_engine`): **`38.00%`** (`±5.0 pp`)
- **O2c — Sequential Revision** (`--mode rev8 --force_flex_engine`): **`24.67%`** (`±5.0 pp`)

### Additional Checks (Not Counted Toward Global Verdict)
- **A1**: Environment check (`source scripts/launch/activate_env.sh --check`) and clean data preparation of `ifbench_test.jsonl` (`300` tasks) and `aime25.jsonl` (`30` tasks).

## Global Verdict Criteria
- **R3**: O1a, O1b, and O1c complete all 300 IFBench tasks with unmodified code within pre-registered tolerances (`✔`) and preserve `FLEx > pass@8 > rev@8`.
- **R3 partial**: A subset of O1/O2 verifies within tolerance while other arms cannot complete within VRAM/session limits.
- **R2**: Engine/VRAM constraints prevent running O1 under the exact protocol.
- **R4 (pending double review)**: Under identical conditions, results disagree with Table 1 outside tolerance (subject to independent double review).

## Execution status / deviations

- **Executed on 2026-12-17** on Google Colab **NVIDIA L4 (22 GB VRAM)**, Python `3.11.18`, `torch==2.11.0+cu130` (CUDA `13.0`), `vllm==0.23.0`, `transformers==5.12.0`. Total Colab cost: `~10.6` units (`~10.3` units for the `3h 47m` main run + `0.30` units for an initial run aborted on missing `ninja`).
- **Environment deviation (documented)**: `requirements.txt` does not list `ninja`, causing `vllm==0.23.0` (`flashinfer`) to fail immediately with `FileNotFoundError: 'ninja'` on a container without system `ninja`. Adding `ninja` to the `uv` virtualenv (`PATH="/content/src/venv/bin:$PATH"`) resolved the error without modifying any upstream file (`git diff` empty).
- **A1 (data prep & env check)**: passed — `ifbench_test.jsonl` (`300` rows, IFBench pinned at `1091c4c3`), `aime25.jsonl` (`30` rows), `aime26.jsonl` (`30`), `hmmt26.jsonl` (`33`), `imo_answerbench.jsonl` (`400`), `793` rows total.
- **O1 (`Qwen/Qwen3-4B` on full IFBench, `300/300` tasks, `seed=42`, `k=8`, `temp=0.7`)**: all three engine-matched arms (`flex8`, `pass8 --force_flex_engine`, `rev8 --force_flex_engine`) completed unmodified `scripts/core/run_eval.py` (`rc=0`) within pre-registered tolerances (`✔`) and preserved `FLEx > pass@8 > rev@8` (`✔`).
- **O2 (`Qwen/Qwen3-4B` on AIME 2025, `max_model_len=163840`)**: probed on L4 (`o2_probe_flex8_s42`, `rc=1`, `73.2 s`) and rejected by vLLM for KV cache VRAM (`22.5 GiB KV cache is needed`, `10.82 GiB` available, estimated max length `78,784`); marked `—` as anticipated in the pre-registration.
