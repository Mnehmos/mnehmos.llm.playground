# EDI — Lean 4 formalization of CIE-EDI01–04 (EDI-M01)

```
lean-toolchain      leanprover/lean4:v4.24.0 (core only, no dependencies)
EDI/Basic.lean      NAND expressions, evaluation, size, equivalence
EDI/O01…O17_*.lean  one module per proof obligation (see ../LEDGER.md)
EDI/CertData.lean   AUTO-GENERATED from ../handoff results (scripts/gen_certificates.py)
EDI/Certificates.lean  kernel-checked facts about the recorded EDI01/03/04 runs
EDI/Audit.lean      #print axioms for every theorem (not part of the library target)
EDI/Deps.lean       direct theorem dependency listing (not part of the library target)
logs/               build.txt, axioms.txt, deps.txt
```

Build with `lake build`. For the audit and regeneration steps, see `../REGRESSION.md`.

The companion documents are:
- `../LEDGER.md` (status of each theorem)
- `../CORRESPONDENCE.md` (Python ↔ Lean audit)
- `../COUNTEREXAMPLES.md`
- `../ARCHITECTURE.md` (changes justified by proofs)
