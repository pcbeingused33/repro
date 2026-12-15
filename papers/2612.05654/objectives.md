# Reproduction Objectives — TensorLean (arXiv:2612.05654)

- **Paper**: *TensorLean: Formal Verification of Production GPU Kernels* (arXiv:2612.05654, Wei Qiang, Ganxiang Yang, Yi Rong, Ronghui Gu)
- **Repository**: `TensorLean/TensorLean` (with submodule `proofs` = `TensorLean/TensorLean.proof@948dc9e985b96bd908e6a716c627393b2a728504`)
- **Toolchain**: `leanprover/lean4:v4.34.1` (`lean/lean-toolchain` and `proofs/lean-toolchain`), `mathlib v4.34.1`, `lean-smt@9abdd01c...`
- **Environment**: CPU-only, 0 GPU units, all repo code executed inside `bin/caja`.

## Verifiable Claims Fixed Before Execution

### O1 — Static Integrity and Artifact Coverage (`proofs/tools/verify.py` + `lean/` Audit)
- **Claim** (README and `proofs/README.md`): The repository publishes the PTX operational semantics and soundness theorems in Lean 4 (`lean/`), tensor specifications (`specs/`), and **169 verified instances (`Goal.lean`) + 33 formal bug disproofs (`BugDisproof.lean`)** in `proofs/` covering FlashAttention-2, -3, -4, and DeepGEMM, with **0 `sorry` / `admit` / `sorryAx` / `Smt.trust`** and **0 forbidden imports** (`Check`, `ErrorBound`, `HB`, `DLF`, `DRF`, `Alias`, `Smt`).
- **Tolerance**: Exact (`0` violations in `verify.py` and exact count `169` `Goal.lean` and `33` `BugDisproof.lean`; plus independent audit of `lean/` with no real `sorry` in executable code).

### O2 — Lean 4 Build and Checking of Soundness Core (`lean/`)
- **Claim** (Table 6, p. 26 and README): The default targets of `lean/` (`PtxSem`, `PtxSemSemantics`, `Frontend`, `Spec`, `Reconstruct`, `ProofCore`) — mechanizing PTX semantics, weak memory model, Theorems 1–4, and rounding bounds — build and check in Lean `v4.34.1` (`lake -d lean build`, offline after fetching Mathlib cache with `lake -d lean exe cache get`).
- **Tolerance**: Exit code `0`, 0 errors, no `sorry` introduced.

### O3 — Mechanical Lean 4 Verification of Production Kernel Certificates (`proofs/`) and `#print axioms` Audit
- **Claim** (Table 4, p. 22 and `proofs/README.md`): Exported Lean 4 certificates in `proofs/` are independently verifiable by the Lean 4 kernel (`lake -d proofs build <module>`), without depending on the synthesis/SMT engine.
- **Scoped plan (< 2 h CPU)**:
  1. Verify the README example target (`FA2.flash_bwd_convert_dq_kernel.sm90_0a3cf1ea0b.Goal`).
  2. Verify at least one `Goal.lean` and one `BugDisproof.lean` from **each of the 4 published libraries** (`FA2`, `FA3`, `FA4`, `DeepGEMM`) — minimum 8 end-to-end certificates (more if time per certificate is fast).
  3. Run an independent `#print axioms` check in Lean over verified theorems to confirm they depend only on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) and not on `sorryAx` or external axioms.

## Out of Scope (Known Difference vs. Table 4)
- The **automated SMT synthesis/verification engine** generating certificates from PTX is not published in the repo (only the Lean 4 certificate-checking kernel, specifications, and exported proofs); therefore proof generation from scratch, Table 8 timings, and Fig. 22 baseline comparisons are not reproduced.
- Table 4 reports `1,180` verified instances and `888` buggy instances (including Liger Kernel: `88` kernels / `1,762` instances); the public `TensorLean.proof` submodule contains `169` verified instances and `33` bug disproofs (FA-2/3/4 and DeepGEMM; no Liger Kernel).

## Execution status / deviations (added post-execution, 2026-12-14)
- O1 executed in full across all 202 `proofs/` modules (`169` `Goal.lean`, `33` `BugDisproof.lean`), 140 `lean/` files, and 36 `specs/` files. Note: `FA4` contains 0 `BugDisproof.lean` modules in the submodule, so O3 checked two `FA4` `Goal.lean` modules (SM90 and SM100) and two `DeepGEMM` `BugDisproof.lean` modules (9 certificates total).
- O2 executed in full (`lake -d lean build` 4,020 jobs + `lake -d specs build` 2,690 jobs, `exit 0`).
- O3 mechanically checked 9 of the 202 exported certificates (30 top-level theorems audited with `#print axioms`); an initially attempted large FA-3 certificate (`FA3.FlashAttnBwdPostprocessConvertdQ.f3c61f769c.Goal`) exceeded our 1,200 s timeout and was replaced by `FA3.prepare_varlen_num_blocks_kernel.sm90_2c4e04aca5.Goal`.
