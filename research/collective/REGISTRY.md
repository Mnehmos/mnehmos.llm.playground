# Registry: lineages, active experiments, compute, unavailable artifacts

## Research lineages

| Lineage | Investigator | Canonical state | Branch | Status |
|---|---|---|---|---|
| UNI01-ANLU | Claude | parent `q1_b100` (digest `85439fbb…`, never promoted over); experimental `anlu_a9_L_b41`, `anlu_a9_Cshuffle_b11` | `claude/cie-unified-consolidation-3lmd0j` (PR #233) | active: Amendment 10 |
| Others | — | — | see the branch list on the remote: `research/cdc-*`, `research/cie-universal-*`, `research/cie-edi*`, `research/neon-*`, `research/g05-*`, `claude/nri-*` | *not entered by their investigators* |

## Active experiments

| ID | Lineage | Registration | Compute | Started | Expected end |
|---|---|---|---|---|---|
| A10 arms (7) | UNI01-ANLU | `research/uni01/anlu/REGISTRATION_A10.md` (+ A10.1–A10.3) | 7 single-thread processes on a 4-core cloud container, ~1–2.5 CPU-min per boundary each | 2026-12-04 02:12 UTC | ≤ 40 boundaries per arm, or stall |
| S-sense | UNI01-ANLU | REGISTRATION_A10 §5.3 | 1 process, learner-free + A9-state readouts | 2026-12-04 | same session |

## Unavailable artifacts (Directive 06 §3: documented, not reconstructed)

| Artifact | Status in this repository (checked 2026-12-04) |
|---|---|
| ANLU Foundation Specification; ANLU pedagogy-as-training paper | Not present. The owner reports having located them; awaiting upload to `research/anlu/papers/`. The A10 decisions that depend on them are marked [papers] in `REGISTRATION_A10.md` §0 |
| GLM01 / GLM02 (generative and associative architectures) | No branch, directory or source found. A `git grep` over `origin/main` matches only binary checkpoints and an NRI literature review |
| NEON experimental lineage | Only audit branches are present (`research/neon-*-independent-audit`, `research/neon-c0*`, `cie-v01-neon-*`). Not yet inspected by UNI01-ANLU |
| Lean 4 formalizations | Branch `research/cie-edi-lean4` exists; not yet inspected by UNI01-ANLU. `research/RESULTS.md` notes that Track L had no Lean installed |
| Original CIE Phases I–VIII | Phase IV–VIII draft at revision `5958e2d` (PR #36), per `research/ARTIFACTS.md`; several archives are listed by hash only, not committed |
