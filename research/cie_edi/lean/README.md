# EDI — Lean 4 formalization of CIE-EDI01–04 (EDI-M01)

```
lean-toolchain      leanprover/lean4:v4.24.0 (core only, no dependencies)
EDI/Basic.lean      NAND expressions, evaluation, size, equivalence
EDI/O01…O17_*.lean  one module per proof obligation (see ../LEDGER.md)
EDI/CertData.lean   AUTO-GENERATED from ../handoff results (scripts/gen_certificates.py)
EDI/Certificates.lean  kernel-checked facts about the recorded EDI01/03/04 runs
EDI/E05_LiveEdit.lean  EDI05 live-cost transaction policy (E5.a–f)
EDI/E05_Sparse.lean    sparse-store exactness criterion (P5.4)
EDI/E05CertData.lean   AUTO-GENERATED from edi05_state.npz (scripts/gen_edi05_certificates.py)
EDI/E05_Certificates.lean  C5.a/C5.b kernel certificates (target EDI05Cert, not in the default build)
EDI/Audit05.lean    #print axioms for the C5 theorems
EDI/Audit.lean      #print axioms for every theorem (not part of the library target)
EDI/Deps.lean       direct theorem dependency listing (not part of the library target)
logs/               build.txt, axioms.txt, deps.txt
```

Build with `lake build`. The EDI05 state certificates use `lake build EDI05Cert`. For the audit and regeneration steps, see `../REGRESSION.md`.

The companion documents are:
- `../LEDGER.md` (status of each theorem)
- `../CORRESPONDENCE.md` (Python ↔ Lean audit)
- `../COUNTEREXAMPLES.md`
- `../ARCHITECTURE.md` (changes justified by proofs)
