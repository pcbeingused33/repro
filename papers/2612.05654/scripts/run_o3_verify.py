#!/usr/bin/env python3
"""Complete specs build and run TensorLean O3 mechanical proof verification + #print axioms audit.

Runs completely offline inside bin/caja with Lean 4 v4.34.1.
"""
import json
import os
import re
import subprocess
import time
from pathlib import Path

WORK = Path("/work")
PROOFS = WORK / "proofs"
LOGS = Path("/logs")

TARGETS = [
    ("FA2", "Goal", "FA2.flash_bwd_convert_dq_kernel.sm90_0a3cf1ea0b.Goal"),
    ("FA2", "BugDisproof", "FA2.flash_bwd_dot_do_o_kernel.sm90_82bb0af90f.BugDisproof"),
    ("FA3", "Goal", "FA3.prepare_varlen_num_blocks_kernel.sm90_2c4e04aca5.Goal"),
    ("FA3", "BugDisproof", "FA3.FlashAttnFwdSm90.sm90_05d097d619.BugDisproof"),
    ("FA4", "Goal", "FA4.CuSeqlensToBlocksKernel.sm90_74e49652dd.Goal"),
    ("FA4", "Goal", "FA4.CuSeqlensToBlocksKernel.sm100_c7f79fcb39.Goal"),
    ("DeepGEMM", "Goal", "DeepGEMM.pack_fp32_into_ue8m0.sm100_cfe0c7309e.Goal"),
    ("DeepGEMM", "BugDisproof", "DeepGEMM.sm90_fp8_gemm_1d2d_impl.badc1a3c53.BugDisproof"),
    ("DeepGEMM", "BugDisproof", "DeepGEMM.sm100_mqa_logits.sm100_9c944685cd.BugDisproof"),
]


def run_cmd(cmd: list[str], stdin_text: str | None = None, timeout: int = 900) -> tuple[int, str, float]:
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return p.returncode, p.stdout, round(time.time() - t0, 2)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        return 124, out + f"\n[TIMEOUT after {timeout}s]", round(time.time() - t0, 2)


def module_to_path(mod: str) -> Path:
    return PROOFS.joinpath(*mod.split(".")).with_suffix(".lean")


def extract_theorems(mod: str) -> list[str]:
    p = module_to_path(mod)
    txt = p.read_text(encoding="utf-8", errors="replace")
    thms = re.findall(r"#check\s+@([^\s]+)", txt)
    if thms:
        return thms
    # For BugDisproof modules, inspect directly imported Disproof files for theorem names
    imports = re.findall(r"^import\s+([^\s]+)", txt, flags=re.M)
    found: list[str] = []
    for imp in imports:
        ip = module_to_path(imp)
        if not ip.exists():
            continue
        itxt = ip.read_text(encoding="utf-8", errors="replace")
        # Track namespace if any
        ns_m = re.search(r"^namespace\s+([^\s]+)", itxt, flags=re.M)
        ns = ns_m.group(1) + "." if ns_m else ""
        for tm in re.finditer(r"^(?:private\s+)?theorem\s+([^\s:({]+)", itxt, flags=re.M):
            name = tm.group(1)
            if not tm.group(0).startswith("private"):
                found.append(ns + name)
    return found


def check_axioms(mod: str, theorems: list[str]) -> dict:
    if not theorems:
        return {"theorems": {}, "note": "no public theorem names parsed"}
    lines = [f"import {mod}"]
    for t in theorems:
        lines.append(f"#print axioms {t}")
    lean_code = "\n".join(lines) + "\n"
    rc, out, dt = run_cmd(["lake", "-d", str(PROOFS), "env", "lean", "--stdin"], stdin_text=lean_code, timeout=300)
    parsed: dict[str, list[str]] = {}
    for m in re.finditer(r"'([^']+)' depends on axioms: \[([^\]]*)\]", out):
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        parsed[m.group(1)] = axs
    for m in re.finditer(r"'([^']+)' does not depend on any axioms", out):
        parsed[m.group(1)] = []
    return {
        "rc": rc,
        "elapsed_sec": dt,
        "theorems": parsed,
        "raw_output": out.strip(),
    }


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    results = {"specs_build": None, "targets": []}

    print("=== Step 1: Finish lake -d /work/specs build ===", flush=True)
    rc, out, dt = run_cmd(["lake", "-d", str(WORK / "specs"), "build"], timeout=900)
    (LOGS / "o2_specs_build.log").write_text(out, encoding="utf-8")
    results["specs_build"] = {
        "rc": rc,
        "elapsed_sec": dt,
        "tail": out.splitlines()[-10:],
    }
    print(f"specs build rc={rc} in {dt}s", flush=True)
    if rc != 0:
        (LOGS / "o3_verify_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        raise SystemExit(f"specs build failed with rc={rc}")

    print("=== Step 2: Verify 9 proof certificates across FA2/FA3/FA4/DeepGEMM ===", flush=True)
    for lib, kind, mod in TARGETS:
        print(f"-> Building {mod} ...", flush=True)
        rc, out, dt = run_cmd(["lake", "-d", str(PROOFS), "build", mod], timeout=1200)
        entry = {
            "library": lib,
            "kind": kind,
            "module": mod,
            "build_rc": rc,
            "build_elapsed_sec": dt,
            "build_tail": out.splitlines()[-6:],
            "axioms": None,
        }
        print(f"   rc={rc} in {dt}s", flush=True)
        if rc == 0:
            thms = extract_theorems(mod)
            ax = check_axioms(mod, thms)
            entry["axioms"] = ax
            all_axs = sorted({a for lst in ax.get("theorems", {}).values() for a in lst})
            print(f"   #print axioms ({len(ax.get('theorems', {}))} thms): {all_axs} (rc={ax.get('rc')})", flush=True)
        results["targets"].append(entry)
        (LOGS / "o3_verify_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary stats
    passed = sum(1 for t in results["targets"] if t["build_rc"] == 0)
    all_axioms = sorted({
        a
        for t in results["targets"]
        if t.get("axioms")
        for lst in t["axioms"].get("theorems", {}).values()
        for a in lst
    })
    total_thms = sum(
        len(t["axioms"].get("theorems", {}))
        for t in results["targets"]
        if t.get("axioms")
    )
    results["summary"] = {
        "targets_total": len(TARGETS),
        "targets_passed": passed,
        "total_theorems_axiom_checked": total_thms,
        "distinct_axioms_used": all_axioms,
        "has_sorryAx": "sorryAx" in all_axioms,
    }
    (LOGS / "o3_verify_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=== O3 SUMMARY ===", json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
