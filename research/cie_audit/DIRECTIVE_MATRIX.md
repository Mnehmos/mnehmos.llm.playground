# Universal Neural Research Directive — coverage matrix

The owner's directive (29 November 2026) asks that every major investigation:
- samples purely **trained (T)**, fully **programmed (P)** and **hybrid (H)** networks, plus procedural, recurrent,
  self-modifying and alternative architectures where relevant;
- applies this to **learners** and to **developmental optimiser networks**;
- investigates **transitions** between types (T → P consolidation, P → trainable development, H → fully-trainable
  release);
- justifies every omission.

This matrix records the current coverage, and the omissions and their reasons. It is updated with each registration.

**Matched resources available in this repository.**
- Same architecture and task: TinyTyped, d = 64, 4 heads, MLP 256, **69,831 parameters**, on the 9,126-prompt
  dimensional task.
  - **T:** 36 historical role-swap networks (`runs/zoo_swap`), bitwise reconstructible; 5 G05 S15 parents (uploaded,
    hash-verified).
  - **P:** Design C, Design L and the balanced-gain R1 variants (`sci/construct.py`, `sci/robust.py`); the Track C
    polynomial-attention C, an *alternative attention function*, verified.
- **H:** built in the same shell (programmed encoder plus trained decoder), and the d = 128 dual-task hybrids of
  Phases VII–VIII (different task).
- **Alternative architectures:** Track C polynomial attention (same task); graph-compiled networks of varying width;
  the 96 factorial networks (a different, modular-conversion task).
- **Not available locally:**
  - recurrent native cells (S02/S03), the B07–B12 native lineages and the A-series consolidation endpoints — their
    archives have not been uploaded;
  - self-modifying networks — none exist in the record.

| topic | T | P | H | transitions | optimiser networks | status / omission justification |
|---|---|---|---|---|---|---|
| observability, interpretability | ✓ (Phases II–V) | ✓ (VI) | ✓ (VII–VIII) | — | — | Covered retrospectively. Transitions are not studied; the T → P instrument comparison is planned in R2-adjacent work. |
| representational geometry, accessibility | ✓ | ✓ | partial | — | — | Phase IX (doc 62) adds availability, accessibility, sensitivity and reuse across CV+/CV− (P/T encoders). |
| generalisation, discovery | ✓ | ✓ (exact) | ✓ (VIII Q) | — | — | Unfamiliar-rule discovery is open in all types (Phase IX §62.U samples T and H). |
| developmental dynamics, controllability | ✓ (IV, S15, R2) | ✓ (R2) | ✓ (R2) | H → T release (R2) | — | **R2 done (doc 64).** Functional step size is unmatched across types (§64.5); R2b proposed. |
| preservation, continual plasticity | ✓ (U2, historical endpoints + optimizer states) | ✓ (U2) | ✓ (U2) | H → T release (R2, U2) | U2: programmed, researcher-directed ADS; trained/hybrid as method selection | **Universal-02 (docs 65–66):** replay, EWC, GPM, refit, transport, expansion, supplied vs observed. Joint success only by structural expansion. In-run trained ADS deferred. Universal-01 polynomial arm blocked (archives). **Universal-10 (docs 69–70):** native in-place acquisition with exact preservation via complete-domain self-distillation (H, T approx.), bitwise-exact reclamation (P), constructive kernel projection gamed by finite observations, persistent lineages. **Universal-03 Stage 1 (docs 67–68):** preventive/reactive/predictive supervision with dense monitoring, within-run trained and hybrid supervisors, optimizer-state arms, validated diagnostics; 0/422 joint at 500 updates. |
| reorganisation, consolidation | T reported (A11, B12: archives missing) | ✓ (G2 compiler) | — | T → P: **blocked** | — | Exact T → P consolidation of these trained networks failed historically (doc 54 decoder transplants). B12/A11 artifacts are needed for native evidence. |
| acquisition economics | ✓ (Gap 01, replayed) | ✓ (VIII costs) | ✓ (VIII) | — | — | Gap 01 is procedural/sparse-pursuit, not a neural learner. |
| **consequence prediction** | S15 (T, replayed); U3-C | **R2**; U3-C | **R2**; U3-C | **R2**, U3-C (released H) | **R2, U3-C:** first/second-order, preview, trained, hybrid | **Done (doc 64).** p3 transfers in all types; Taylor fails outside T acquisition; learned predictors fitted on T transfer poorly; type ordering confounded. |
| learned / programmed / hybrid optimisation | partial (Gap 01 B: missing) | — | — | — | **R2 predictors** | The Gap 01 B archives (frozen learned controllers) are not uploaded. |
| autonomous / recursive improvement | — | — | — | — | — | Gated on R2 (audit §7). R2 criterion met only by an executed rollout (p3), not by any cheaper predictor; the R2 outcome is capped for P/H (doc 64 §64.8). Not attempted. |

**Categories omitted from R2, with reasons.**
- **Recurrent native networks:** no matched-task recurrent learner exists locally (S02/S03 and B08–B12 archives are
  missing). R2 will be extended when they arrive.
- **Self-modifying networks:** none exist in the record. Building one is a separate registration, not a silent
  addition.
- **Procedural programs:** the C10–C12 programs execute via external dispatch on missing B07 weights, and are not
  weight-space learners.
- **T → P consolidation:** no exact consolidation of these trained networks exists (doc 54).
