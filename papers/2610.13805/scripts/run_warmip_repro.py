#!/usr/bin/env python3
"""
Clean offline reproduction driver for Warm-IP (arXiv:2610.13805).
Imports the official repository benchmark scripts without modifying /work,
redirects outputs to /logs, supports per-suite execution and resumption,
and emits a machine-readable JSON comparison against the paper's reference CSVs.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, "/work/src")
sys.path.insert(0, "/work/scripts")

import numpy as np
import pandas as pd
import psutil

FAIL_KKT_TOL = 1e-3
CHILD_RSS_CAP_BYTES = int(8.5 * 1024 ** 3)


def install_rss_guarded_isolated(mod):
    """Wrap mod._run_isolated so a memory-hungry child is terminated before
    hitting the caja cgroup MemoryMax and killing the parent runner."""
    def _guarded_run_isolated(worker, worker_args):
        import multiprocessing as mp
        import queue as _queue_mod
        ctx = mp.get_context("spawn")
        out_queue = ctx.Queue()
        proc = ctx.Process(target=worker, args=(out_queue,) + tuple(worker_args))
        t_start = time.time()
        proc.start()
        result = None
        timeout = getattr(mod, "SOLVER_TIMEOUT", None)
        while result is None:
            try:
                result = out_queue.get(timeout=0.2)
            except _queue_mod.Empty:
                if not proc.is_alive():
                    break
                try:
                    p = psutil.Process(proc.pid)
                    rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
                    if rss > CHILD_RSS_CAP_BYTES:
                        proc.kill()
                        proc.join()
                        raise RuntimeError(
                            f"terminated by local RSS guard ({rss / 1024**3:.2f} GiB > {CHILD_RSS_CAP_BYTES / 1024**3:.1f} GiB)"
                        )
                except psutil.NoSuchProcess:
                    pass
                if timeout is not None and time.time() - t_start > timeout:
                    proc.terminate()
                    proc.join()
                    raise RuntimeError(f"timed out after {timeout:g} s (terminated)")
        proc.join()
        if result is None:
            raise RuntimeError(
                f"solver process died (exit code {proc.exitcode}), likely a native crash inside the solver library"
            )
        status, payload = result
        if status == "error":
            raise RuntimeError(payload)
        return payload

    mod._run_isolated = _guarded_run_isolated


def summarize_csv(df: pd.DataFrame, solvers: list[str], ref_csv: str | None = None) -> dict:
    out = {"n_instances": int(len(df)), "solvers": {}}
    ref_map = {}
    if ref_csv and os.path.isfile(ref_csv):
        rdf = pd.read_csv(ref_csv)
        for _, r in rdf.iterrows():
            ref_map[str(r["Problem"])] = r

    for s in solvers:
        tcol, kcol, icol, ocol = f"{s}_time", f"{s}_kkt_max", f"{s}_iters", f"{s}_obj"
        times, iters, kkts = [], [], []
        solved = 0
        no_result = 0
        high_kkt = 0
        obj_rel_errs = []
        obj_within_1e4 = 0
        obj_compared = 0

        for _, row in df.iterrows():
            tv = row.get(tcol, np.nan)
            kv = row.get(kcol, np.nan)
            iv = row.get(icol, np.nan)
            ov = row.get(ocol, np.nan)
            has_t = pd.notna(tv) and math.isfinite(float(tv))
            has_k = pd.notna(kv) and math.isfinite(float(kv))
            if has_t:
                times.append(float(tv))
            if pd.notna(iv) and math.isfinite(float(iv)):
                iters.append(float(iv))
            if not has_t or not has_k:
                no_result += 1
            elif float(kv) > FAIL_KKT_TOL:
                high_kkt += 1
                kkts.append(float(kv))
            else:
                solved += 1
                kkts.append(float(kv))
                pname = str(row["Problem"])
                if pname in ref_map and pd.notna(ov) and math.isfinite(float(ov)):
                    ref_r = ref_map[pname]
                    rov = ref_r.get(ocol, np.nan)
                    rkv = ref_r.get(kcol, np.nan)
                    if pd.notna(rov) and math.isfinite(float(rov)) and pd.notna(rkv) and float(rkv) <= FAIL_KKT_TOL:
                        obj_compared += 1
                        denom = max(1.0, abs(float(rov)))
                        err = abs(float(ov) - float(rov)) / denom
                        obj_rel_errs.append(err)
                        if err <= 1e-4:
                            obj_within_1e4 += 1

        n = len(df)
        fails = n - solved
        out["solvers"][s] = {
            "solved": solved,
            "total": n,
            "failed": fails,
            "fail_pct": round(100.0 * fails / n, 2) if n else None,
            "no_result": no_result,
            "high_kkt": high_kkt,
            "n_returned": len(times),
            "mean_time_s": round(float(np.mean(times)), 4) if times else None,
            "median_time_s": round(float(np.median(times)), 4) if times else None,
            "total_time_s": round(float(np.sum(times)), 2) if times else None,
            "mean_iters": round(float(np.mean(iters)), 3) if iters else None,
            "median_kkt_max": float(np.median(kkts)) if kkts else None,
            "obj_compared": obj_compared,
            "obj_within_1e4": obj_within_1e4,
            "obj_max_rel_err": float(max(obj_rel_errs)) if obj_rel_errs else None,
        }
    return out


def run_file_suite(mod, suite_name: str, prefix: str, solvers: list[str], out_csv: str, ref_csv: str, resume: bool):
    from data_loader import select_instances

    install_rss_guarded_isolated(mod)
    mod.SOLVERS = list(solvers)
    mod.OUTPUT_DIR = os.path.dirname(out_csv)
    mod.CSV_PATH = out_csv
    mod.MAKE_PLOTS = False
    mod.SAVE_FIGS = False

    all_names = select_instances("all", None, prefix=prefix)
    existing_rows = []
    done_names = set()
    if resume and os.path.isfile(out_csv):
        edf = pd.read_csv(out_csv)
        existing_rows = edf.to_dict(orient="records")
        done_names = set(str(x) for x in edf["Problem"].tolist())
        print(f"[{suite_name}] Resuming: {len(done_names)}/{len(all_names)} already in {out_csv}", flush=True)

    todo = [n for n in all_names if n not in done_names]
    if todo:
        t0 = time.time()
        # Run in single-problem batches via PROBLEMS so we append cleanly to existing_rows
        for idx, pname in enumerate(todo, 1):
            print(f"\n[{suite_name}] Progress {len(existing_rows)+1}/{len(all_names)}: {pname}", flush=True)
            mod.PROBLEMS = [pname]
            part_csv = out_csv + ".part"
            mod.CSV_PATH = part_csv
            part_df = mod.benchmark_qp_solvers()
            if len(part_df):
                existing_rows.extend(part_df.to_dict(orient="records"))
                pd.DataFrame(existing_rows).to_csv(out_csv, index=False)
            if os.path.exists(part_csv):
                os.remove(part_csv)
        print(f"[{suite_name}] Finished {len(todo)} instances in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"[{suite_name}] All {len(all_names)} instances already complete.", flush=True)

    df = pd.read_csv(out_csv)
    summary = summarize_csv(df, solvers, ref_csv)
    return summary


def run_synthetic_suite(solvers: list[str], out_csv: str, ref_csv: str, resume: bool, skip_problems: set[str] | None = None, in_process: bool = False):
    import run_benchmark_Synthetic as mod

    if in_process:
        mod.ISOLATE_WARMIP = False
        mod.ISOLATE_EXTERNAL = False
    else:
        install_rss_guarded_isolated(mod)
    mod.SOLVERS = list(solvers)
    mod.OUTPUT_DIR = os.path.dirname(out_csv)
    mod.CSV_PATH = out_csv
    mod.MAKE_PLOTS = False
    mod.SAVE_FIGS = False

    all_cfgs = [(i, *cfg) for i, cfg in enumerate(mod.PROBLEM_CONFIGS, 1)]
    existing_rows = []
    done_names = set()
    if resume and os.path.isfile(out_csv):
        edf = pd.read_csv(out_csv)
        existing_rows = edf.to_dict(orient="records")
        done_names = set(str(x) for x in edf["Problem"].tolist())
        print(f"[Synthetic] Resuming: {len(done_names)}/{len(all_cfgs)} already in {out_csv}", flush=True)

    t0 = time.time()
    ran = 0
    for idx, n, m_eq, m_ineq in all_cfgs:
        pname = mod.instance_name(idx, n, m_eq, m_ineq)
        if pname in done_names or (skip_problems and (pname in skip_problems or str(idx) in skip_problems)):
            continue
        ran += 1
        print(f"\n[Synthetic] Progress {len(existing_rows)+1}/{len(all_cfgs)}: {pname}", flush=True)
        mod.PROBLEMS = [idx]
        part_csv = out_csv + ".part"
        mod.CSV_PATH = part_csv
        part_df = mod.benchmark_qp_solvers()
        if len(part_df):
            existing_rows.extend(part_df.to_dict(orient="records"))
            pd.DataFrame(existing_rows).to_csv(out_csv, index=False)
        if os.path.exists(part_csv):
            os.remove(part_csv)
    print(f"[Synthetic] Finished {ran} instances in {time.time()-t0:.1f}s", flush=True)

    df = pd.read_csv(out_csv)
    return summarize_csv(df, solvers, ref_csv)


def run_figures_audit(out_dir: str):
    os.environ["WARMIP_NOSHOW"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import generate_paper_figures as gpf

    fig_dir = os.path.join(out_dir, "shipped_figures")
    os.makedirs(fig_dir, exist_ok=True)
    gpf.FIG_DIR = fig_dir
    gpf.SAVE_FIGS = True
    gpf.SHOW_FIGS = False
    t0 = time.time()
    gpf.main()
    files = sorted(os.listdir(fig_dir))
    return {"status": "ok", "elapsed_s": round(time.time() - t0, 2), "n_files": len(files), "files": files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["mpc", "mm", "synthetic", "imrt", "figures"])
    ap.add_argument("--out-dir", default="/logs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip", default="", help="Comma-separated problem names or 1-based indices to skip")
    ap.add_argument("--in-process", action="store_true", help="Disable child process isolation to avoid duplicating Q in RAM")
    args = ap.parse_args()
    skip_set = set(x.strip() for x in args.skip.split(",") if x.strip())

    os.makedirs(args.out_dir, exist_ok=True)
    os.environ["WARMIP_NOSHOW"] = "1"
    os.environ["MPLBACKEND"] = "Agg"

    summary_path = os.path.join(args.out_dir, f"summary_{args.suite}.json")
    if args.suite == "mpc":
        import run_benchmark_MPC as mod
        res = run_file_suite(
            mod, "MPC", "MPC_",
            ["Warm-IP", "IP", "PIQP", "Clarabel", "OSQP"],
            os.path.join(args.out_dir, "MPC_repro.csv"),
            "/work/results/MPC_solver_benchmark.csv",
            args.resume,
        )
    elif args.suite == "mm":
        import run_benchmark_MM as mod
        res = run_file_suite(
            mod, "MM", "MM_",
            ["Warm-IP", "IP", "PIQP", "Clarabel", "OSQP"],
            os.path.join(args.out_dir, "MM_repro.csv"),
            "/work/results/MM_solver_benchmark.csv",
            args.resume,
        )
    elif args.suite == "synthetic":
        res = run_synthetic_suite(
            ["Warm-IP", "IP", "Clarabel"],
            os.path.join(args.out_dir, "Synthetic_repro.csv"),
            "/work/results/Synthetic_solver_benchmark.csv",
            args.resume,
            skip_problems=skip_set,
            in_process=args.in_process,
        )
    elif args.suite == "imrt":
        import run_benchmark_IMRT as mod
        res = run_file_suite(
            mod, "IMRT", "IMRT_lung_",
            ["Warm-IP", "IP"],
            os.path.join(args.out_dir, "IMRT_repro.csv"),
            "/work/results/IMRT_solver_benchmark.csv",
            args.resume,
        )
    elif args.suite == "figures":
        res = run_figures_audit(args.out_dir)

    with open(summary_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n=== SUMMARY ({args.suite}) ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
