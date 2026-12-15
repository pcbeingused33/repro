# Reproduction Objectives — Depth Pro 2 (arXiv:2611.26603)

- **Paper**: *Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth* (arXiv:2611.26603, Apple AIML Research)
- **Repository**: `apple-aiml-research/ml-depth-pro-2@aa389cbb0b74341664ed663a0966c859905cd6c0`
- **Public weights**: Apple CDN (`https://ml-site.cdn-apple.com/models/depth-pro-2`), variants `depthpro2-h+` (3.5 GB) and `depthpro2-s` (97 MB).
- **Repository note**: the repository releases inference code and weight links, **not** evaluation scripts; our script implements the exact protocol from Appendix F.2–F.3 of the paper.
- **Hardware**: NVIDIA T4 15 GB, `precision=torch.float16` (explicitly supported in `model.py:149` / `cli.py:37`; prediction heads in `float32`).

## Numerical Claims Fixed Before Execution

### O1 — Zero-shot Metric and Relative Depth on Full **DIODE** (771 images: 325 indoor + 446 outdoor; Tables 2, 10, 14)
- **Public dataset**: `http://diode-dataset.s3.amazonaws.com/val.tar.gz` (2.77 GB), using the official validity mask `*_depth_mask.npy` (Appendix F.2, p. 38) and DIODE intrinsics (`f_x = 886.81` px at `1024×768` as listed in `intrinsics.txt`, later cross-checked against corrected `1322.5 px` from `diode-devkit#20`).
- **Published metrics**:
  - `Depth Pro 2-H+` Metric `δ1 ↑` (Table 2 / Table 14): **GT intrinsics = `74.2%`**, **Pred intrinsics = `69.2%`** (tolerance `±1.5 pp`).
  - `Depth Pro 2-S` Metric `δ1 ↑` (Table 14): **GT intrinsics = `56.6%`**, **Pred intrinsics = `56.4%`** (tolerance `±1.5 pp`).
  - `Depth Pro 2-H+` Relative `δ1 ↑` (Table 10, per-image affine fit in inverse-depth space with 80% smallest-residual trimming, Appendix F.3): **`83.0%`** (tolerance `±1.5 pp`).

### O2 — Zero-shot Metric Depth on **ETH3D** DSLR (3 public scenes: `courtyard`, `office`, `terrace`; Tables 2, 8, 14)
- **Public dataset**: `eth3d.net/data/<scene>_dslr_{undistorted,depth}.7z`, converting radial laser depth to optical `z` via exact `cameras.txt`.
- **Published reference (full 13 scenes)**:
  - `Depth Pro 2-H+`: `δ1 ↑` GT **`97.8%`** / Pred **`91.8%`**; `AbsRel ↓` GT **`0.093`** / Pred **`0.116`**.
  - `Depth Pro 2-S`: `δ1 ↑` GT **`77.8%`** / Pred **`74.1%`**.
- **Scope note**: 3 representative scenes (outdoor + indoor) as an independent complement to full DIODE (771/771).

### O3 — `H+` vs. `S` Scaling, Latency, and Peak VRAM
- Confirm the substantial accuracy gain of `Depth Pro 2-H+` over `Depth Pro 2-S` on DIODE (`+17.6 pp` published in GT `δ1`), and record median latency (`ms/img`) and peak VRAM on Tesla T4.

## Out of Scope
- Video depth evaluation (Tables 3, 5, 9, 11, 12), boundary sharpness `F1` (Table 4), bokeh rendering (Table 18), and the remaining 9 Table 2 datasets.
