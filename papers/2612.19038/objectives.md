# Pre-registered objectives — `2612.19038`

- **Paper**: *ArcheOne-3D: Grounding Any 3D Object in the Wild* (Dingkang Liang, Sifan Tu, Yilin Zhao, Luofei Tan, Xin Zhou, Xianjin Wu, Yiran Guan, Xiang Bai — HUST & ArcheOne AI, arXiv:2612.19038)
- **Repository**: `https://github.com/ArcheOne-AI/ArcheOne-3D` (commit `5cbae5455c8fc405d8db56cdc5709cbbb89a952c`)
- **Public artifacts**: `ArcheOne-AI/ArcheOne-3D` (`11.0 GB`), `ArcheOne-AI/ArcheOne-3D-Bench` (`159 MB` images, `21.8 MB` each `wo_depth`/`with_depth` annotations, `1.26 GB` depth maps), `facebook/sam2.1-hiera-large`, `robbyant/lingbot-depth`
- **Planned compute**: Google Colab NVIDIA L4 (23.66 GB VRAM), Python 3.12, official `setup_env.sh` (`torch==2.8.0`, `transformers==5.8.0`, `vis4d==1.0.0`, `vis4d_cuda_ops`), `NPROC_PER_NODE=1`.

## Objectives

- **O1 (Primary — Official `ArcheOne-3D-Bench` evaluation, Table 3 p. 7, `wo_depth` and `with_depth`)**:
  - Run unmodified `scripts/eval_wo_depth.sh` and `scripts/eval_with_depth.sh` (`NPROC_PER_NODE=1`), prioritizing the core Table 3 tasks (`box`, `point`, `label`, then `knowledge_reasoning`, `category_aware_description`, `category_free_description`, `spatial_reasoning` within Colab L4 session limits):
    - **O1a (`2D Box Prompt`, `box`)**:
      - `wo_depth`: published `API = 13.8%`, `APD = 32.1%` (tol. `±2.5 pp`).
      - `with_depth`: published `API = 43.3%`, `APD = 80.3%` (tol. `±3.0 pp`), plus depth gain `with_depth > wo_depth` (`+29.5 / +48.2 pp`).
    - **O1b (`2D Point Prompt`, `point`, and `Label Prompt`, `label`)**:
      - `point`: `wo_depth` `13.0 / 31.3`, `with_depth` `40.8 / 79.1` (tol. `±2.5 / ±3.0 pp`).
      - `label`: `wo_depth` `10.2 / 24.3`, `with_depth` `30.7 / 58.6` (tol. `±2.5 / ±3.0 pp`).
    - **O1c (Remaining JSONL tasks — `knowledge_reasoning`, `category_aware_description`, `category_free_description`, `spatial_reasoning` — and `Overall` `11.2 / 27.3` `wo_depth`, `34.9 / 66.4` `with_depth`)**: executed in the same session as L4 runtime permits (any task not completed at 100% is marked `—`).
  - **Success criterion (`✔`)**: every completed full task falls within the pre-registered tolerance on both `API` and `APD`, and `with_depth > wo_depth` holds on paired tasks.
- **O2 (Secondary — Official unit test suites)**:
  - Run `pytest -q tests/ eval/tests/` after `bash setup_env.sh`.
  - **Success criterion (`✔`)**: 100% pass (`0 failed`).

## Explicitly excluded
- From-scratch training (`ArcheOne-3D-Data` is listed as `Coming Soon`).
- Out-of-domain benchmarks (`ScanNet`, `Stereo4D`, `SUNRefer`) and robotic manipulation transfer (`LIBERO` / `RoboTwin2.0`).
