# ScreenSpot-Efficiency: Time to Ground (arXiv 2611.41659)

Repo: `DANG-ai/ScreenSpot-Efficiency-Code`@`4b17780189116a2023e8f2e3dc4fdf08ba4bc6b8` · Date: 2026-12-16 · Verdict: **R2**

## What the Paper Claims
- *Time to Ground: Can GUI Grounding Match Human Efficiency?* (`arXiv:2611.41659`) introduces **ScreenSpot-Efficiency (SS-E)**, a `9,160`-task video GUI grounding benchmark paired with expert human reaction times (`DDAI-D/ScreenSpot-Efficiency`).
- In **Table 3** (p. 9, RTX 3090 24 GB), `GUI-Owl-1.5-2B` (`mPLUG/GUI-Owl-1.5-2B-Instruct`, `gui_owl_2B_instruct` / `native`) reports `Acc-S = 21.8%`, `Acc = 15.0%`, `Time = 1.16 s`, `H-GATE = 30.4` (Table A1 p. 22 on H200: `Acc-S = 21.8%`, `Acc = 15.1%`, `Time = 0.47 s`).
- In **Table 2** (p. 7, H200), `GUI-Owl-1.5-4B` (`mPLUG/GUI-Owl-1.5-4B-Instruct`, `gui_owl_4B_instruct` / `native`) reports `Acc-S = 21.8%`, `Acc = 14.6%`, `Time = 0.49 s`, `H-GATE = 34.9`.

## What We Executed
- **Environment**: Google Colab **NVIDIA L4 (22.0 GB VRAM)**, Python `3.12.3`, exact pinned stack from `environments/native017.txt` (`torch==2.10.0+cu128`, `vllm==0.17.1`, `transformers==4.57.6`, `flashinfer-python==0.6.4`, `numpy==2.2.6`, `pillow==12.3.0`) plus `requirements.txt`. Installation note: with `uv pip install`, `environments/native017.txt` requires `--index-strategy unsafe-best-match` because `flashinfer-python==0.6.4` is on PyPI while `--extra-index-url https://download.pytorch.org/whl/cu128` hosts a different version.
- **Commands**:
  1. **O3 (dataset integrity)**: `python run_test.py --check-inputs --benchmark sse --data-dir /content/work/sse_data` (unmodified upstream code).
  2. **O1 (unmodified upstream code)**: `vllm serve` launched with the exact `models.json` `serve_args` for `gui_owl_2B_instruct` (`--dtype bfloat16 --generation-config auto --max-num-batched-tokens 16384 --limit-mm-per-prompt '{"image": 1, "video": 0}' --mm-processor-kwargs '{"min_pixels": 65536, "max_pixels": 1048576}' --enable-request-id-headers --safetensors-load-strategy eager --max-num-seqs 1`) + unmodified `run_test.py --benchmark sse --model gui_owl_2B_instruct --mode native --runs 1`. Stopped at `61/9,160` tasks after observing `0/61` completions and `10.794 s/task` (projected `~27.5 h`).
  3. **Paired A/B diagnostic (same live vLLM server & checkpoint)**: `scripts/diag_gui_owl_ab.py` evaluating the first `25` single-point tasks (`point` / `window_point`, which make up `5,559 / 9,160 = 60.69%` of SS-E) with `video_test.SEQUENTIAL` disabled for single-point tasks (omitting the `<FINAL>` suffix instruction).
- **Wall time & Colab compute**: `~54 min` on NVIDIA L4 (`~2.6` actual Colab units: `~0.11` units on the initial `uv` resolution failure + `~2.5` units on the main run).

## Results
Global verdict **R2**: **O3** passes completely (`9,160/9,160` tasks validated, `✔`), while **O1** with unmodified upstream code could not be run to completion (`—`, `0/61` passes at `10.794 s/task`) due to a conflict between the unconditional `<FINAL>` sequential prompt in `video_test.py:243` and the strict `<tool_call>` parser in `families/gui_owl/response_parser.py:13`. On the same live `vllm` server, disabling `<FINAL>` for single-point tasks raises `GUI-Owl-1.5-2B` from `0/35` (`0.0%` `Acc-S`, `7.564 s`) to `24/25` (`96.0%`) parsed tool calls, `Acc-S = 36.0%`, `Acc = 20.0%`, and `1.193 s` mean latency.

| Claim | Published | Obtained | Verdict |
|---|---|---|---|
| **O1** `GUI-Owl-1.5-2B` full SS-E (`9,160` tasks, Table 3) | `Acc-S = 21.8%` (`±1.5 pp`), `Acc = 15.0%`, `Time = 1.16 s` (RTX 3090) | Stopped at `61/9,160` unmodified: `Acc-S = 0.0%` (`0/61`), `Acc = 0.0%`, `Time = 10.794 s` (`0/273` responses contained both `<tool_call>` and trailing `<FINAL>`; `logs/unmodified_61_audit.json`) | **—** |
| **O2** `GUI-Owl-1.5-4B` full SS-E (`9,160` tasks, Table 2) | `Acc-S = 21.8%` (`±1.5 pp`), `Acc = 14.6%`, `Time = 0.49 s` (H200) | Not executed after isolating the `gui_owl` family-wide `SEQUENTIAL` conflict in `video_test.py:243` | **—** |
| **O3** Official input integrity (`run_test.py --check-inputs`) | `9,160` valid tasks (`0` errors) | `rc=0`: `9160 SS-E tasks found. Full benchmark: 9160.` (`logs/sse_summary.json`) | **✔** |

### Additional Checks (not counted toward the global verdict)
- **Paired A/B isolation of `video_test.py:243` (same `mPLUG/GUI-Owl-1.5-2B-Instruct` vLLM server on L4)**:
  - **Unmodified (`sequential=True`, `n=35` `point`/`window_point` tasks inside the first `61`)**: `0/35` spatial passes (`Acc-S = 0.0%`, `Acc = 0.0%`), mean latency `7.564 s`, `165` requests (`112` `retry`, `31` `retry_exhausted`, `22` `parsed_answer`), **`0/165`** responses contain both `<tool_call>` and trailing `<FINAL>` (`logs/unmodified_61_audit.json`).
  - **Without `<FINAL>` on single-point tasks (`sequential=False`, first `n=25` `point`/`window_point` tasks)**: **`24/25`** (`96.0%`) valid `<tool_call>...</tool_call>` parses (`3` retries, `1` `retry_exhausted`), **`Acc-S = 36.0%`** (`9/25`: `5 pass`, `4 spatial_pass`), **`Acc = 20.0%`** (`5/25`), mean latency **`1.193 s`** (`logs/diag_2B_25.json`). Direct paired examples: `0003` and `0013` flip from `fail` (`2.48 s` / `2.35 s`) to `pass` (`0.95 s` / `0.97 s`); `0008` drops from a `73.36 s` repetition loop (`9` requests) to a valid `<tool_call>` in `0.94 s`.

## Differences Between Paper and Code
1. **`video_test.py:243` vs. `family.py:13` and `families/gui_owl/response_parser.py:13`**: `video_test.py:243` sets `sequential = family in SEQUENTIAL` unconditionally for `gui_owl` on **every** SS-E task—including the `5,559` single-point tasks (`5,075 point + 484 window_point = 60.69%` of `sse_sample_rules.json`)—appending `append <FINAL> after the native response` (`video_test.py:181-186`). Under that prompt, `mPLUG/GUI-Owl-1.5-2B-Instruct` either drops `<tool_call>` in favor of bare JSON + `<FINAL>...</FINAL>` (rejected by `response_parser.py:13`, exhausting 4 retries) or, when it emits valid `<tool_call>` (`26/273` requests across `61` tasks), omits `<FINAL>` so `video_test.py:326-330` loops until video playback ends (`fail`).
   - *Possible cause (not verified):* the published tables may have been evaluated before unifying single-point families behind the `<FINAL>` prompt wrapper in `video_test.py`, or with `sequential` enabled only for multi-point tasks (`task.behavior not in ("point", "window_point")`). Notably, `60.69% × 36.0% = 21.85%` is close to Table 3's `21.8%`, and `1.193 s` on L4 closely matches the published `1.16 s` on RTX 3090.
2. **`serve_h200.py:61`**: enforces an `"H200"` substring check on `torch.cuda.get_device_name()` even though `run_test.py` supports `--endpoint` against any OpenAI-compatible vLLM server and Table 3 evaluates on RTX 3090, RTX 4090, and A100.
3. **`environments/native017.txt`**: combines `--extra-index-url https://download.pytorch.org/whl/cu128` with `flashinfer-python==0.6.4`; `uv pip install` fails dependency resolution unless `--index-strategy unsafe-best-match` is supplied.

## Required Fixes
None in upstream `src/` (`git diff` empty). The A/B diagnostic was run via an external script (`scripts/diag_gui_owl_ab.py`) leaving upstream files untouched.

## Limitations
- Only `61/9,160` unmodified tasks and `25` single-point tasks in the A/B diagnostic were run for `GUI-Owl-1.5-2B`; full `9,160`-task runs, `GUI-Owl-1.5-4B`, and other `SEQUENTIAL` families (`molmopoint`, `points_gui`, `scalecua`, `vista`) were not executed.
- Hardware was NVIDIA L4 (22 GB) with `--runs 1` instead of RTX 3090 / H200 with 5-run averages.

## Cost
- Wall time: ~54 min on Colab L4 (including downloading `DDAI-D/ScreenSpot-Efficiency` and `mPLUG/GUI-Owl-1.5-2B-Instruct`).
- Colab compute: `~2.6` units (`L4`).
- Peak local disk: `40 MB` (`tmp/` removed after publication).

## Author Notification
- Issue opened and verified (`OPEN`): https://github.com/DANG-ai/ScreenSpot-Efficiency-Code/issues/1 (2026-12-16).
