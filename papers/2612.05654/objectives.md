# Reproduction Objectives — TensorLean (arXiv:2612.05654)

- **Paper**: *TensorLean: Formal Verification of Production GPU Kernels* (arXiv:2612.05654, Wei Qiang, Ganxiang Yang, Yi Rong, Ronghui Gu)
- **Repository**: `TensorLean/TensorLean` (with submodule `proofs` = `TensorLean/TensorLean.proof@948dc9e985b96bd908e6a716c627393b2a728504`)
- **Toolchain**: `leanprover/lean4:v4.34.1`, `mathlib v4.34.1`, `lean-smt@9abdd01c`
- **Environment**: CPU-only (4 threads, 10 GB RAM cap), 0 GPU units, executed inside an isolated sandbox.

## Verifiable Claims Fixed Before Execution

### O1 — Static Integrity and Artifact Coverage (`proofs/tools/verify.py` + `lean/` Audit)
- **Claim** (README and `proofs/README.md`): The public repository ships the Lean 4 PTX operational semantics and soundness kernel (`lean/`), tensor specifications (`specs/`), and **169 verified kernel instances (`Goal.lean`) + 33 formal bug disproofs (`BugDisproof.lean`)** in `proofs/` spanning FlashAttention-2, -3, -4, and DeepGEMM, with **0 `sorry` / `admit` / `sorryAx` / `Smt.trust`** and **0 forbidden imports** (`Check`, `ErrorBound`, `HB`, `DLF`, `DRF`, `Alias`, `Smt`).
- **Tolerance**: Exact (`0` violations in `verify.py`, exact count `169` `Goal.lean` and `33` `BugDisproof.lean`, plus independent Python audit of `lean/` and `specs/` showing zero real `sorry`/`admit`/custom `axiom`).

### O2 — Full Lean 4 Kernel Build of Soundness Core (`lean/`)
- **Claim** (Table 6, p. 26 and README): The default targets of `lean/` (`PtxSem`, `PtxSemSemantics`, `Frontend`, `Spec`, `Reconstruct`, `ProofCore`) — formalizing PTX operational semantics, weak memory model, Theorems 1–4, and numerical error bounds — compile and type-check cleanly in Lean `v4.34.1` (`lake -d lean build`, offline after fetching Mathlib cache).
- **Tolerance**: Exit code `0`, 0 errors, no `sorry` introduced.

### O3 — Mechanical Lean 4 Verification of Exported Kernel Certificates (`proofs/`) and `#print axioms` Audit
- **Claim** (Table 4, p. 22 and `proofs/README.md`): Exported Lean 4 certificates in `proofs/` are independently checkable by the Lean 4 kernel (`lake -d proofs build <module>`), without trusting the synthesis/SMT engine.
- **Scoped plan (< 2 h CPU)**:
  1. Mechanically verify the README example (`FA2.flash_bwd_convert_dq_kernel.sm90_0a3cf1ea0b.Goal`).
  2. Mechanically verify at least one `Goal.lean` and one `BugDisproof.lean` across **all 4 published libraries** (`FA2`, `FA3`, `FA4`, `DeepGEMM`) — minimum 8 end-to-end certificates.
  3. Run an independent `#print axioms` check in Lean over all verified top-level theorems to confirm they depend solely on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) with zero `sorryAx` or external axioms.

## Out of Scope (Known Differences vs. Table 4)
- The **automated symbolic-execution / SMT proof-synthesis engine** generating certificates from PTX is not included in the public repository; therefore proof synthesis from scratch, Table 8 synthesis timings, and Fig. 22 baseline comparisons cannot be reproduced.
- Table 4 reports `1,180` verified instances and `888` buggy instances (including Liger Kernel: `88` kernels / `1,762` instances), whereas the public `TensorLean.proof` submodule contains `169` `Goal.lean` and `33` `BugDisproof.lean` modules across FA-2/3/4 and DeepGEMM (no Liger Kernel proofs; no `BugDisproof.lean` for FA-4).
