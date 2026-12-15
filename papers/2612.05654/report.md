# TensorLean: Formal Verification of Production GPU Kernels (arXiv 2612.05654)

Repo: `TensorLean/TensorLean@6d255d5dcb2ecf30fdbe3d6a91edb3d5ff33c6a2` (submodule `proofs` = `TensorLean/TensorLean.proof@948dc9e985b96bd908e6a716c627393b2a728504`) · Date: 2026-12-14 · Result: **R3** *(9 of 202 exported certificates mechanically checked by the Lean 4 kernel; all 202 pass the static audit; Table 4 SMT synthesis & Liger Kernel out of scope)*

## What the Paper Claims
TensorLean formalizes PTX operational semantics in Lean 4 (weak memory model, barriers, TMA, SM90/SM100 Tensor Cores), proves soundness metatheorems for its certificate checker (Theorems 1–4, Table 6), and applies a symbolic-execution + SMT engine to verify production GPU kernels across FlashAttention-2/3/4, DeepGEMM, and Liger Kernel (Table 4: `1,180` verified instances, `888` buggy instances). The public repository releases the Lean 4 certificate-checking kernel (`lean/`), tensor specifications (`specs/`), and exported certificates (`proofs/`: `169` `Goal.lean` and `33` `BugDisproof.lean` modules) free of `sorry`, `admit`, and forbidden imports, independently checkable by the Lean 4 (`v4.34.1`) kernel.

## What We Ran
- **Environment**: CPU-only (4 threads, 10 GB RAM cap, 0 GPU). All repository code executed inside an isolated sandbox.
- **Toolchain**: `elan 4.5.0`, `leanprover/lean4:v4.34.1`, `mathlib4 v4.34.1` (prebuilt `.olean` files via `lake -d lean exe cache get`), `lean-smt@9abdd01c`, `cvc5-1.3.2`, `zipperposition-2.1`.
- **O1 (offline static audit)**:
  - Official repository checker: `python3 proofs/tools/verify.py` → `logs/o1_static_verify.txt`.
  - Independent Python audit across `lean/`, `specs/`, and `proofs/` (`scripts/audit_tensorlean.py`) → `logs/o1_independent_audit.json`.
- **O2 (Lean 4 soundness kernel & specification build)**:
  - `lake -d lean build` (`4,020` jobs across default targets: `PtxSem`, `PtxSemSemantics`, `Frontend`, `Spec`, `Reconstruct`, `ProofCore`; `Reconstruct.CertTactic` `696 s`) → `logs/o2_lean_build_final.log` (`exit 0`).
  - `lake -d specs build` (`2,690` jobs across all 36 `CUDA.*` and `CuTe.*` spec modules) → `logs/o2_specs_build.log` (`exit 0`).
- **O3 (offline mechanical verification of exported certificates + `#print axioms` audit)**:
  - `scripts/run_o3_verify.py` checked **9 of 202 exported certificates** spanning all **4 published libraries** (`FA2`, `FA3`, `FA4` on SM90 & SM100, and `DeepGEMM`) — 5 `Goal.lean` (including README example `FA2.flash_bwd_convert_dq_kernel.sm90_0a3cf1ea0b.Goal`) and 4 `BugDisproof.lean` — and ran `#print axioms` in Lean over all **30 exported top-level theorems** → `logs/o3_verify_results.json`.

## Results
Global verdict is **R3** on the pre-registered objectives over the public Lean 4 artifact: **9 of 202 exported certificates were mechanically checked by the Lean 4 kernel (`30/30` theorems using standard axioms only), all 202 pass the static audit (`verify.py`), and `lean/` (`4,020` jobs) + `specs/` (`2,690` jobs) build with exit code `0`**. The full Table 4 aggregate counts (`1,180`/`888`, including Liger Kernel) and Table 8 synthesis timings depend on the unreleased SMT synthesis engine and are marked non-executable (**—**).

| Claim | Published | Obtained | Verdict |
|---|---|---|---|
| **O1a** Official static verifier (`verify.py`) | `169` `Goal.lean`, `33` `BugDisproof.lean`, `0` violations | `169` `Goal.lean` (`FA2`: 54, `FA3`: 80, `FA4`: 17, `DeepGEMM`: 18), `33` `BugDisproof.lean` (`FA2`: 9, `FA3`: 6, `DeepGEMM`: 18), `0` violations (`exit 0`) | ✔ |
| **O1b** Independent audit of `lean/` & `specs/` | Zero `sorry`, `admit`, or custom `axiom` | `lean/`: 140 files, 341,593 lines (`0`/`0`/`0`); `specs/`: 36 files, 11,148 lines (`0`/`0`/`0`) | ✔ |
| **O2** Lean 4 kernel build (`lean/` + `specs/`) | Builds on `lean4:v4.34.1` (`exit 0`) | `lake -d lean build`: `Build completed successfully (4020 jobs)` (`exit 0`); `lake -d specs build`: `Build completed successfully (2690 jobs)` (`exit 0`) | ✔ |
| **O3a** Mechanical Lean 4 check of `proofs/` (min. 8 certs across 4 libs) | Certificates independently checkable via `lake -d proofs build` | **9/202** certificates checked offline (`exit 0`; 9/9 attempted in `o3_verify_results.json`): `FA2` Goal (`4.85 s` cached replay) & BugDisproof (`4.85 s` cached replay); `FA3` Goal (`138.82 s`) & BugDisproof (`158.25 s`); `FA4` Goal SM90 (`83.77 s`) & SM100 (`48.90 s`); `DeepGEMM` Goal (`46.33 s`) & 2 BugDisproof (`40.98 s`, `21.90 s`) | ✔ |
| **O3b** `#print axioms` audit on verified theorems | Standard Lean axioms only, no `sorryAx` | **30/30** theorems depend strictly on `[propext, Classical.choice, Quot.sound]`; `has_sorryAx = false` | ✔ |
| **Table 4 / Table 8 (out of scope in public release)** | 1,180 verified + 888 buggy instances (incl. Liger Kernel) and synthesis timings | Automated SMT synthesis engine and Liger Kernel proofs are not released in the public repository | — |

Checked O3 certificates (all `build_rc=0` and `axioms.rc=0` in `logs/o3_verify_results.json`, standard Lean axioms only):
1. `FA2.flash_bwd_convert_dq_kernel.sm90_0a3cf1ea0b.Goal` (6 theorems: DRF, DLF, Structural, Concrete, Functional, Numerics; `4.85 s` cached build replay, `35.83 s` axiom check).
2. `FA2.flash_bwd_dot_do_o_kernel.sm90_82bb0af90f.BugDisproof` (`not_null_safe_zero_headdim_bwd_crash`; `4.85 s` cached build replay, `5.87 s` axiom check).
3. `FA3.prepare_varlen_num_blocks_kernel.sm90_2c4e04aca5.Goal` (6 theorems; `138.82 s` build, `8.89 s` axiom check).
4. `FA3.FlashAttnFwdSm90.sm90_05d097d619.BugDisproof` (`not_reads_land_paged_kv_seqlen_k_int32_overflow`, `not_terminates_issue3193`; `158.25 s` build, `7.55 s` axiom check).
5. `FA4.CuSeqlensToBlocksKernel.sm90_74e49652dd.Goal` (4 theorems; `83.77 s` build, `5.59 s` axiom check).
6. `FA4.CuSeqlensToBlocksKernel.sm100_c7f79fcb39.Goal` (4 theorems; `48.90 s` build, `3.76 s` axiom check).
7. `DeepGEMM.pack_fp32_into_ue8m0.sm100_cfe0c7309e.Goal` (5 theorems; `46.33 s` build, `3.12 s` axiom check).
8. `DeepGEMM.sm90_fp8_gemm_1d2d_impl.badc1a3c53.BugDisproof` (`not_accumulating_einsum_spec_issue476`; `40.98 s` build, `7.78 s` axiom check).
9. `DeepGEMM.sm100_mqa_logits.sm100_9c944685cd.BugDisproof` (`uncommitted_tcCp_smem_war_race_issue528`; `21.90 s` build, `3.62 s` axiom check).

## Differences Between Paper and Code
1. **Unreleased SMT synthesis engine**: The public repo provides the Lean 4 certificate checker (`ProofCore`), specs, and exported certificates, but omits the symbolic-execution/SMT proof generator (§§3–5). Proof generation from PTX, Table 8 timings, and Fig. 22 baseline comparisons cannot be run.
2. **Public `proofs/` coverage vs. Table 4**: Table 4 reports 1,180 verified + 888 buggy instances including Liger Kernel (88 kernels / 1,762 instances), while `TensorLean.proof` contains 169 `Goal.lean` and 33 `BugDisproof.lean` modules across FA-2/3/4 and DeepGEMM (no Liger Kernel proofs; 0 `BugDisproof.lean` for FA-4).
3. **Undocumented native build prerequisites in `lean/`**: The README lists `lake exe cache get && lake build`, but `lean-smt`/`cvc5` also requires network access during the first `lake build` (to fetch `cvc5-1.3.2` and `zipperposition-2.1`), `unzip` on `PATH`, and `libc++` headers (`libc++-dev`) for `clang -stdlib=libc++` to compile `cvc5/ffi.o`.

## Required Fixes
Zero edits to repository source (`git diff` empty). Within the local sandbox environment, we provided a minimal Python `unzip` shim and locally extracted `libc++-18-dev` headers so Lean's bundled `clang` could compile `cvc5/ffi.o` without root privileges.

## Limitations
- Within the CPU budget, O3 mechanically checked 9 of the 202 exported proof modules (spanning all 4 libraries and both `Goal` and `BugDisproof` proofs); the remaining 193 modules were checked only by the static audit (`verify.py` + `audit_tensorlean.py`). An initially attempted large FA-3 proof (`FA3.FlashAttnBwdPostprocessConvertdQ.f3c61f769c.Goal`) exceeded our 1,200 s per-target timeout and was replaced by `FA3.prepare_varlen_num_blocks_kernel.sm90_2c4e04aca5.Goal`.
- The two `FA2` modules had already been compiled in an earlier build step, so `logs/o3_verify_results.json` records cached build replay times (`4.85 s`) rather than cold build times.

## Cost
- **Hardware**: Local CPU (4 threads, 10 GB RAM cap, 0 GPU).
- **Peak disk**: **19 GB** before cleaning `tmp/` and `.lake` build caches.
- **Authors notified**: [TensorLean/TensorLean#15](https://github.com/TensorLean/TensorLean/issues/15) (verified `OPEN`, 2026-12-14).
