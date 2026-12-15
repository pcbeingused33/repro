# Reproduction Objectives — 1000 Layer Networks for Self-Supervised RL (arXiv:2503.14858)

- **Paper**: *1000 Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities* (Kevin Wang et al., Princeton University — **NeurIPS 2025 Best Paper Award**)
- **Repository**: `wang-kevin3290/scaling-crl`
- **Hardware**: Google Colab **TPU (`v6e-1` / `v5e-1`)** (native JAX/Brax; unmodified `src/`, applying only the two upstream `README.md`-documented `brax==0.10.1` environment patches in `contact.py` and `io/json.py` plus a tiny JAX 0.4→0.11 compatibility shim in `sitecustomize.py`).
- **Original local fixation date**: 2026-12-14 (git-registered on 2026-12-15 before launching on TPU `v6e-1`).

## Primary Numerical Claims to Verify (Figure 1 & Table 1 / Figure 12)

### O1 — Depth scaling (`D = 4 → 16 → 64`) on `ant_big_maze` (100M env steps, 100 epochs)
- Run unmodified `train.py --env_id ant_big_maze --eval_env_id ant_big_maze --num_epochs 100 --total_env_steps 100000000 --batch_size 512 --seed 1000` with `actor_depth = critic_depth ∈ {4, 16, 64}` (`skip_connections = 4` for `D ≥ 16`, `0` for `D = 4`, `--no-track --no-capture_vis --no-checkpoint`).
- **Published reference (Table 1 / Fig. 12, Time at Goal / `eval/episode_reward`)**:
  - `D = 4`: **`61 ± 20`** (`60.7`), tolerance **`±40`** (`[21, 101]`)
  - `D = 16`: **`~424`**, tolerance **`±80`** (`[344, 504]`)
  - `D = 64`: **`441 ± 25`**, tolerance **`±60`** (`[381, 501]`)

### O2 — Depth scaling (`D = 4 → 16`) on `humanoid` (100M env steps, 100 epochs)
- Run unmodified `train.py --env_id humanoid --eval_env_id humanoid --num_epochs 100 --total_env_steps 100000000 --batch_size 512 --seed 1000` for `D = 4` vs. `D = 16`.
- **Published reference (Table 1 / Fig. 12, Time at Goal)**:
  - `D = 4`: **`12.6 ± 1.3`** (`19.5`), tolerance **`±15`**
  - `D = 16`: **`~696`**, tolerance **`±150`**

## Verdict Criteria
- **R3** if O1 (`D=4, 16, 64`) and O2 (`D=4, 16`) complete 100M steps under unmodified `train.py` and fall within the pre-registered tolerances confirming the depth-scaling jump.
- **R3 partial (`ant_big_maze` only)** if O1 completes and passes within tolerance while O2 does not finish within runtime limits.
- **R2** if fewer than 100M steps complete or only a single depth finishes within Colab runtime limits.
- **R4 pending double review** if under full 100M-step official settings `D=16`/`D=64` fails to show clear improvement over `D=4`.

## Execution status / deviations
- **2026-12-14 (interrupted V5E1 smoke run)**: An initial Colab TPU `v5e-1` session ran `ant_big_maze_d4` cleanly to `ep 5/100` (`reward=61.898, sps=2109`) before the VM was reclaimed at `02:24 UTC`.
- **2026-12-15**: Relaunching on Colab **TPU `v6e-1`** (Trillium) for higher throughput with periodic local JSON sync.
