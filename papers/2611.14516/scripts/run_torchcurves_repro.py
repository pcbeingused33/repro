#!/usr/bin/env python3
"""Offline reproduction driver for TorchCurves (arXiv:2611.14516) on local RTX 5060 Ti Blackwell GPU + CPU.
Covers:
  O1: Full pytest suite on CPU + CUDA (numerical accuracy, autograd, AMP, maps, meta).
  O2: Fig. 4 GPU KAN training speed ([32, W, W, 1] cubic KAN, TorchCurves vs EfficientKAN, 27 configs).
  O3: Figs. 2-3 CPU B-Spline (vs SciPy) and Legendre (vs NumPy) inference speed + max abs error.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.interpolate as si
import torch
import torch.nn as nn

sys.path.insert(0, "/work/src")
import torchcurves as tc

LOGS = Path("/logs")
OUT = LOGS / "torchcurves_summary.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class TorchCurvesKAN(nn.Module):
    """Idiomatic cubic B-spline KAN [in_dim, W, W, 1] using torchcurves.BSplineCurve + Sum(dim=-2)."""
    def __init__(self, widths: list[int], num_coeffs: int):
        super().__init__()
        self.layers = nn.ModuleList([
            tc.BSplineCurve(
                num_curves=widths[i],
                dim=widths[i + 1],
                knots_config=num_coeffs,
                degree=3,
            )
            for i in range(len(widths) - 1)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.sum(layer(x), dim=-2)
        return x


def run_o1_pytest() -> dict:
    log("=== O1: Running full pytest suite (CPU + CUDA) ===")
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONPATH"] = "/work/src" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [
        sys.executable, "-m", "pytest", "-o", "addopts=-v",
        "--ignore=/work/tests/test_notebooks.py",
        "/work/tests",
    ]
    res = subprocess.run(cmd, cwd="/work", env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (LOGS / "o1_pytest.log").write_text(res.stdout)
    lines = res.stdout.strip().splitlines()
    tail = lines[-15:] if lines else []
    log(f"O1 pytest rc={res.returncode} elapsed={time.time()-t0:.1f}s | {lines[-1] if lines else ''}")
    return {
        "rc": res.returncode,
        "elapsed_s": round(time.time() - t0, 2),
        "summary_line": lines[-1] if lines else "",
        "tail": tail,
    }


def time_kan_steps(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: str, warmup: int = 50, steps: int = 100, repeats: int = 5) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    def step():
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    if device == "cuda":
        torch.cuda.synchronize()

    per_step_ms = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            step()
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / steps
        per_step_ms.append(dt)
    return float(statistics.median(per_step_ms))


def run_o2_fig4_gpu() -> dict:
    log("=== O2: Figure 4 GPU KAN Training Benchmark (TorchCurves vs EfficientKAN) ===")
    from efficient_kan import KAN as EfficientKAN

    device = "cuda"
    # Paper Fig. 4: [32, W, W, 1], W in {32, 64, 128}, K in {8, 32, 64}, B in {64, 256, 1024}
    # EfficientKAN grid_size = K - spline_order (spline_order=3) so total B-spline coeffs = K
    paper_gpu = {
        (8, 32, 64): 1.2, (8, 32, 256): 1.2, (8, 32, 1024): 1.2,
        (8, 64, 64): 1.1, (8, 64, 256): 1.1, (8, 64, 1024): 2.9,
        (8, 128, 64): 1.1, (8, 128, 256): 1.9, (8, 128, 1024): 3.8,
        (32, 32, 64): 1.2, (32, 32, 256): 1.2, (32, 32, 1024): 0.72,
        (32, 64, 64): 1.2, (32, 64, 256): 1.2, (32, 64, 1024): 0.69,
        (32, 128, 64): 1.2, (32, 128, 256): 1.1, (32, 128, 1024): 0.79,
        (64, 32, 64): 1.1, (64, 32, 256): 1.1, (64, 32, 1024): 0.26,
        (64, 64, 64): 1.2, (64, 64, 256): 0.72, (64, 64, 1024): 0.32,
        (64, 128, 64): 1.2, (64, 128, 256): 0.49, (64, 128, 1024): 0.39,
    }
    rows = []
    torch.manual_seed(42)
    for K in (8, 32, 64):
        for W in (32, 64, 128):
            for B in (64, 256, 1024):
                x = torch.rand(B, 32, device=device, dtype=torch.float32) * 2.0 - 1.0
                y = torch.randn(B, 1, device=device, dtype=torch.float32)

                m_tc = TorchCurvesKAN([32, W, W, 1], num_coeffs=K).to(device)
                m_ek = EfficientKAN([32, W, W, 1], grid_size=K - 3, spline_order=3).to(device)

                tc_ms = time_kan_steps(m_tc, x, y, device)
                ek_ms = time_kan_steps(m_ek, x, y, device)
                ratio = tc_ms / ek_ms
                pub = paper_gpu[(K, W, B)]
                rec = {
                    "K": K, "W": W, "B": B,
                    "tc_ms": round(tc_ms, 4),
                    "ek_ms": round(ek_ms, 4),
                    "ratio": round(ratio, 3),
                    "paper_gpu_ratio": pub,
                }
                rows.append(rec)
                log(f"  GPU KAN K={K:2d} W={W:3d} B={B:4d} | tc={tc_ms:.3f}ms ek={ek_ms:.3f}ms ratio={ratio:.3f} (paper={pub})")
                del m_tc, m_ek, x, y
                torch.cuda.empty_cache()

    max_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    return {"max_vram_mb": max_vram_mb, "cells": rows}


def run_o3_cpu_figs23() -> dict:
    log("=== O3: Figures 2 & 3 CPU B-Spline (vs SciPy) & Legendre (vs NumPy) + Numerical Equivalence ===")
    rng = np.random.default_rng(42)
    bspline_rows = []
    legendre_rows = []
    max_bspline_err = 0.0
    max_legendre_err = 0.0

    # Key subset + full grid across C in {1, 16, 64}, D in {1, 16, 64}, B in {1, 256, 2048}, K in {4, 16, 64}
    for C in (1, 16, 64):
        for D in (1, 16, 64):
            for B in (1, 256, 2048):
                for K in (4, 16, 64):
                    u_np = rng.uniform(-1.0, 1.0, size=(B, C)).astype(np.float32)
                    u_t = torch.from_numpy(u_np)

                    # B-Spline (degree=3) using direct functional evaluation on [-1, 1]
                    bs_mod = tc.BSplineCurve(num_curves=C, dim=D, knots_config=K, degree=3, input_map=lambda x, a, b: x).eval()
                    knots = bs_mod.basis.knots.detach().cpu().numpy().astype(np.float64)
                    coeffs = bs_mod.control_points.detach().cpu().numpy().astype(np.float64)  # (C, K, D)
                    splines = [si.BSpline(knots, coeffs[c], 3) for c in range(C)]

                    with torch.no_grad():
                        y_tc = bs_mod(u_t).numpy()
                    y_sp = np.stack([splines[c](u_np[:, c].astype(np.float64)) for c in range(C)], axis=1).astype(np.float32)
                    err_bs = float(np.max(np.abs(y_tc - y_sp)))
                    max_bspline_err = max(max_bspline_err, err_bs)

                    def bench_fn(fn, n_rep=5):
                        with torch.no_grad():
                            fn()
                            ts = []
                            for _ in range(n_rep):
                                t0 = time.perf_counter()
                                fn()
                                ts.append((time.perf_counter() - t0) * 1000.0)
                        return float(statistics.median(ts))

                    tc_bs_ms = bench_fn(lambda: bs_mod(u_t))
                    sp_bs_ms = bench_fn(lambda: np.stack([splines[c](u_np[:, c]) for c in range(C)], axis=1))
                    bspline_rows.append({
                        "C": C, "D": D, "B": B, "K": K,
                        "tc_ms": round(tc_bs_ms, 4), "ref_ms": round(sp_bs_ms, 4),
                        "ratio": round(tc_bs_ms / max(sp_bs_ms, 1e-9), 3),
                        "max_abs_err": err_bs,
                    })

                    # Legendre (degree = K - 1), coefficients shape is (K, C, D)
                    leg_mod = tc.LegendreCurve(num_curves=C, dim=D, degree=K - 1, input_map=lambda x, a, b: x).eval()
                    lcoeffs = leg_mod.coefficients.detach().cpu().numpy().astype(np.float64)  # (K, C, D)
                    with torch.no_grad():
                        y_ltc = leg_mod(u_t).numpy()
                    # np.polynomial.legendre.legval(x, c) with c shape (K, D) returns (D, B) -> .T is (B, D)
                    y_lnp = np.stack([
                        np.polynomial.legendre.legval(u_np[:, c].astype(np.float64), lcoeffs[:, c, :]).T
                        for c in range(C)
                    ], axis=1).astype(np.float32)
                    err_leg = float(np.max(np.abs(y_ltc - y_lnp)))
                    max_legendre_err = max(max_legendre_err, err_leg)

                    tc_lg_ms = bench_fn(lambda: leg_mod(u_t))
                    np_lg_ms = bench_fn(lambda: np.stack([
                        np.polynomial.legendre.legval(u_np[:, c], lcoeffs[:, c, :]).T
                        for c in range(C)
                    ], axis=1))
                    legendre_rows.append({
                        "C": C, "D": D, "B": B, "K": K,
                        "tc_ms": round(tc_lg_ms, 4), "ref_ms": round(np_lg_ms, 4),
                        "ratio": round(tc_lg_ms / max(np_lg_ms, 1e-9), 3),
                        "max_abs_err": err_leg,
                    })
        log(f"  CPU Figs 2-3 finished C={C} (max_bspline_err={max_bspline_err:.2e}, max_legendre_err={max_legendre_err:.2e})")

    return {
        "max_bspline_abs_err": max_bspline_err,
        "max_legendre_abs_err": max_legendre_err,
        "bspline_cells": bspline_rows,
        "legendre_cells": legendre_rows,
    }


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    summary = {
        "paper": "2611.14516",
        "gpu": gpu_name,
        "cuda_available": torch.cuda.is_available(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": sys.version.split()[0],
        "loadavg_start": list(os.getloadavg()),
    }
    OUT.write_text(json.dumps(summary, indent=2))

    summary["o1_pytest"] = run_o1_pytest()
    OUT.write_text(json.dumps(summary, indent=2))

    summary["o2_fig4_gpu_kan"] = run_o2_fig4_gpu()
    OUT.write_text(json.dumps(summary, indent=2))

    summary["o3_cpu_figs23"] = run_o3_cpu_figs23()
    summary["loadavg_end"] = list(os.getloadavg())
    OUT.write_text(json.dumps(summary, indent=2))
    log("ALL 2611.14516 EXPERIMENTS FINISHED!")


if __name__ == "__main__":
    main()
