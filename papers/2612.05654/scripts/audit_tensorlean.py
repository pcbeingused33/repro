#!/usr/bin/env python3
"""Independent static audit of TensorLean lean/ soundness core and proofs/ certificates."""
import json
import re
from collections import Counter
from pathlib import Path

import sys
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("src")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("logs/o1_independent_audit.json")


def strip_lean_comments(text: str) -> str:
    # Handle nested Lean block comments /- ... -/ accurately
    out = []
    i, n, depth = 0, len(text), 0
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if depth == 0:
            if ch == '"' and (i == 0 or text[i - 1] != "\\"):
                in_str = not in_str
                out.append(ch)
                i += 1
            elif not in_str and ch == "/" and nxt == "-":
                depth = 1
                i += 2
            elif not in_str and ch == "-" and nxt == "-":
                while i < n and text[i] != "\n":
                    i += 1
            else:
                out.append(ch)
                i += 1
        else:
            if ch == "/" and nxt == "-":
                depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
    return "".join(out)


def audit_dir(d: Path):
    files = sorted(p for p in d.rglob("*.lean") if ".lake" not in p.parts)
    total_lines = 0
    nonempty = 0
    sorries = []
    axioms = []
    admits = []
    for f in files:
        raw = f.read_text(errors="replace")
        lines = raw.splitlines()
        total_lines += len(lines)
        nonempty += sum(1 for l in lines if l.strip())
        code = strip_lean_comments(raw)
        for lineno, l in enumerate(code.splitlines(), 1):
            if re.search(r"\bsorry\b", l):
                sorries.append({"file": str(f.relative_to(ROOT)), "line": lineno, "text": l.strip()[:120]})
            if re.search(r"\badmit\b", l):
                admits.append({"file": str(f.relative_to(ROOT)), "line": lineno, "text": l.strip()[:120]})
            if re.match(r"^\s*(?:private\s+|protected\s+)?axiom\b", l):
                axioms.append({"file": str(f.relative_to(ROOT)), "line": lineno, "text": l.strip()[:120]})
    return {
        "n_files": len(files),
        "total_lines": total_lines,
        "nonempty_lines": nonempty,
        "real_sorries": len(sorries),
        "real_admits": len(admits),
        "real_axioms": len(axioms),
        "sorry_samples": sorries[:10],
        "admit_samples": admits[:10],
        "axiom_samples": axioms[:10],
    }


def main():
    lean_audit = audit_dir(ROOT / "lean")
    specs_audit = audit_dir(ROOT / "specs")
    goals = sorted((ROOT / "proofs").glob("*/*/*/Goal.lean"))
    disproofs = sorted((ROOT / "proofs").glob("*/*/*/BugDisproof.lean"))
    goals_by_lib = Counter(p.relative_to(ROOT / "proofs").parts[0] for p in goals)
    disproofs_by_lib = Counter(p.relative_to(ROOT / "proofs").parts[0] for p in disproofs)
    res = {
        "lean_core": lean_audit,
        "specs": specs_audit,
        "proofs": {
            "n_goals": len(goals),
            "n_bug_disproofs": len(disproofs),
            "goals_by_lib": dict(sorted(goals_by_lib.items())),
            "disproofs_by_lib": dict(sorted(disproofs_by_lib.items())),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
