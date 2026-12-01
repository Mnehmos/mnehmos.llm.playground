# CIE-IM01 Stage 0 — what was recovered, what was reproduced, and what is carried forward

**Rule.** A finding is carried forward as an *established mechanism* only if Claude reproduced or re-executed it
(tier R/E). Everything else is carried forward as a *hypothesis to test* (tier report).

## Reproduced or re-executed by Claude (in this repository)

| finding | evidence | how it is used in IM01 |
|---|---|---|
| Exact programmed arithmetic in ReLU networks (hats and thresholds; exhaustive qualification) | NRI doc 53/54 (`research/nri/sci/construct.py`) | IM-P cell: an exact ReLU full adder, comparator and multiplexer with integer weights |
| Compiled computational graphs, registers, shared operators, routing | NRI docs 57–60 | the microcode as an oblivious schedule over a shared cell; compiled-register lesson: an installed computation must be *accessible* to be used (PR #61 also reports this) |
| Function-preserving reorganisation exists, but raw-coordinate drift false-alarms on it | doc 68 §68.2 (rotations, permutation and rescaling exact; h-drift false alarms) | Stage 4 compression uses exact function-preserving transforms; preservation is measured functionally, never by coordinates |
| Capacity reclamation of certified-dead units (exact, no growth) | doc 70 (corrected `reclaim_fixed`: Δlogit = 0 on 18/18) | Stages 5–6: dead-unit certification over a complete finite domain |
| Complete-domain self-distillation enables native in-place acquisition with exact preservation (hybrids at 3 seeds; trained ≈ 0.99) | doc 70 §70.1, 1b-R | Stage 5 acquisition mechanism for IM-T and IM-H |
| Sparse Jacobian / kernel-projection preservation is gamed by finite observations | doc 70 §70.3 | not used as a preservation mechanism |
| Gradient masking under AdamW does not freeze weights (weight decay and historical momentum move them) | doc 70 §70.7 | frozen components are excluded from optimizers, never masked |
| Developmental capacity is exhausted (null space shrinks by 13 per head; dead units used up by one task) | doc 70 §70.4 | Stage 6's motivating question (renewable freedom through consolidation) |
| A single ordinary update destroys programmed/hybrid TinyTyped functions; dense monitoring detects it | doc 68 | IM-P is not developed by unconstrained gradient steps |
| Universal-01 row-space theorem (readout refit iff row(Y) ⊆ row(F′)) | `runs/u2/theorem.json` | Stage 4/6 consolidation: when refit can preserve outputs |
| R2 single-output ceiling: incompatible objectives on one output | doc 64 §64.8, confirmed by PR #61 | IM keeps separate interfaces per computation |

## Report-tier only (indexed in `RECOVERY_INDEX.md`; not reproduced here)

| track | findings carried forward as hypotheses |
|---|---|
| A (A14–A18) | expansion dominates fixed-width development; native embedding arithmetic found by ordered pair search (e₁₄ = 2e₁₀ − e₁₃); developmental memory and structural investment |
| B (B11–B20r15) | native reuse search; packed caches; sparse identification theorem; adaptive stopping; repair economics; depth-3 path rarity |
| C (C08–C38) | primitive and procedure discovery; observation geometry; compiled semantic actions; packed acquisition; semantic orbits; ordered rewrites |
| S (S02–S10, S01-Neon) | consolidation audits; continuation; finite-check and statistical-power results |
| V (V01-3 … V01-12) and Neon-V | structural certificates; partial certification; expenditure allocation; scoped incremental verification with a probe lower bound |
| J (J01) | independent audit; exact verification; synthetic transfer diagnostic |
| Neon (B01, C01, N01) | independent audits with mathematical corrections |
| Specialist (Universal-04 … 10-utility) | developmental-feasibility theory (first-order preserving descent iff P_ker ∇ℓ ≠ 0, with counterexamples); reachability concatenation bound; external-readout persistence; Sherman–Morrison preflight |
| Supplementals 02–12 | informative observations can beat training; finite observations cannot separate hypotheses that agree on all observations; equivalence; scale transfer |
| H | not identifiable in this repository; not recovered |

Where a later IM stage relies on one of these, that stage's registration states the assumption and tests it.

## Historical models not continued as canonical IM models

The 18 TinyTyped learners and their optimizer states (PR #54) remain preserved and unmodified. They are not the IM
canonical models: their task is a finite modular domain, which cannot express the magnitude, length and depth
generalisation that IM requires (`IM01_REGISTRATION.md` §0). Nothing in IM01 is described as a continuation of them.
