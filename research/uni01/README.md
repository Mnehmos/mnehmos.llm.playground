# CIE-UNI01 — Unified Computational Intelligence

From December 3, 2026 the program has **one principal researcher, one persistent
intelligence, one mathematical library, one developmental history and one evaluation
curriculum**. Earlier lineages are preserved as scientific foundations and experimental
controls. They are not continued as parallel canonical learners. Codex remains available
as an independent auditor without an experimental lineage of its own.

Scope note: this charter is a proposal under test. It has not yet been established that
NGD, EDI and the conversational mechanisms can share representations economically. Q0 below
is the first measurement of that question.

## The canonical state

```
S_t = (θ_t, K_t, G_t, Ω_t, M_t)          S_{t+1} = D(S_t, e_t)
```

| Component | Meaning | Must be preserved across rollback |
|---|---|---|
| θ | learned parameters | yes |
| K | persistent computational knowledge | yes |
| G | structure: dependencies, caches, geometry | yes |
| Ω | developmental control: optimizer moments, counters, schedules, RNG, curriculum position | yes, since identical weights with different Ω have different futures (Agent L L11-52) |
| M | developmental experience: append-only ledger of events, verdicts and state digests | append-only; a rejected event is still recorded |

The developmental operator `D` is supervised by the researcher at first. Making it
progressively endogenous is the program's long-term objective (UNI07–UNI08).

## Operating rules

1. **One canonical lineage.** Temporary branches start from full snapshots of the canonical
   state, are used for matched controls, and are either promoted by a transaction or
   discarded. Discarded branches stay in the record.
2. **Register before executing.** Hypotheses, criteria, controls and decision rules are
   committed before the run. Changes are amendments with their motivation, never edits.
   Test sets that have been inspected lose sealed status and are labelled as such.
3. **Transactional development.** Snapshot S → speculative change → independent
   verification → commit, or rollback of the whole state including Ω and RNG.
4. **Origin labels on every capability:** programmed, trained, discovered or hybrid. A
   programmed discovery mechanism is not an autonomously discovered one.
5. **Generalization levels:**
   - G0 reproduction
   - G1 unfamiliar examples
   - G2 composition
   - G3 unfamiliar families
   - G4 autonomous expansion
   - G5 transferable development
6. **Complete accounting.** Record execution, acquisition, observation, verification,
   maintenance and failure costs. Net value is judged under a common resource model, not by
   parameter count or a single benchmark.
7. **Consolidate mechanisms, not weight files.** Existing representations are not assumed
   compatible.

## Research cycle

Observe → investigate → formalize (Lean where it carries weight) → construct → experiment
(matched temporary branches) → verify (native behaviour, generalization, preservation,
causality, cost) → consolidate, then continue the same intelligence.

## Canonical state

The canonical state is given by [`state/CANONICAL.json`](state/CANONICAL.json):
`q1_b100`: 1,325 accepted gradient updates plus one promoted direct edit, with 145,880 learned
parameters. Full checkpoints are in
`state/`, saved and restored bitwise by [`state_io.py`](state_io.py):

| State | Accepted updates | Learned parameters |
|---|---|---|
| `q0_run1_final` | 1,250 | 144,407 |
| `q1_b025` | 1,275 | 145,352 |
| `q1_b050` | 1,300 | 145,880 |
| `q1_b075` | 1,325 | 145,880 |
| `q1_b100` | 1,325 + direct edit (type factor ×2) | 145,880 |

Promotion decisions are recorded in [`q1/decisions.jsonl`](q1/decisions.jsonl) and in each
state's ledger M.

## Research priorities (revised after the Q0 review)

1. Recover and preserve missing historical artifacts. This needs files supplied from
   outside the repository; see the recovery list below.
2. Diagnose and repair semantic representation **(Q1, active)**.
3. Establish reusable contextual binding.
4. Establish compositional language comprehension.
5. Develop grounded, non-templated language generation.
6. Internalize computational routing and execution.
7. Internalize observation and developmental intervention.
8. Qualify autonomous cumulative improvement.

Passing repository checks is not scientific qualification. Each stage is qualified only
by its registered criteria.

**Formalization.** LeanNCD is a parallel formalization dependency candidate and does not
block empirical work. The first target is compositional preservation under structural
edits: the zero-row and zero-head insertions used in Q1 preserve the network function
exactly, so a localized edit could be certified without re-testing the whole system.

## Three geometries

The program distinguishes:
- **representational geometry**, h = R_θ(x): how distinctions are organized in activations;
- **computational geometry**, y = F_θ(x): how representations realize computations;
- **developmental geometry**, θ_{t+1} = θ_t + Δθ: how movement in parameter space acquires or
  modifies capability.

External foundation for the third: Tenenbaum and McCoy,
[arXiv:2611.17314](https://arxiv.org/abs/2611.17314). They report that adaptations from a shared
meta-learned initialization compose additively into executable networks, but not across
independent initializations. That locality is consistent with the single-lineage rule. UNI01-Q2
measures this geometry in the persistent learner, and LeanNCD is its candidate formal
counterpart: certified preservation under composed edits.

## Roadmap

| Stage | Objective | Status |
|---|---|---|
| UNI01 | Architectural consolidation: one recoverable persistent intelligence | Recovery registry done; Q0 integrated baseline executed |
| UNI02 | Native computation through learned and constructed pathways | open: Q0 arithmetic is constructed, call scheduling is host |
| UNI03 | Contextual grounding: language access to computation | **critical path**; Q1 closed, not qualified on novel constructions (test C/D about 10%) |
| UNI04 | Cumulative acquisition with incumbent preservation | Q0: replay-gated acquisition preserves exactly on training constructions |
| UNI05 | Economical computational observability | open |
| UNI06 | Verified native construction and reorganization | open |
| UNI07 | Developmental judgment | open |
| UNI08 | Meta-development | open |

## Phase I recovery: lineage registry

Generated by [`recovery.py`](recovery.py) into [`RECOVERY.json`](RECOVERY.json), which lists
every branch with its SHA and date. These are the canonical heads as of this charter:

| Lineage | Branches | Canonical head | Contribution to the unified system |
|---|---:|---|---|
| EDI | 11 | `research/cie-edi08` `ca17607a3c` | exact execution, certified memory, admission, dependency-local refinement |
| EDI-Lean | 2 | `research/cie-edi-lean4` `3769753d0f` | Lean 4 obligations and kernel certificates |
| CNP / CPU01 | 10 | `research/cie-bench36-proof-directed-investigation` `dbac0c489b` | constructed ReLU arithmetic, stored-program execution, proof-directed termination |
| NGD | 8 | `research/cie-ngd01-update200` `dd92426fc7` | provisional learned integration backbone; episodic and mutable binding; Lean |
| T05 | 30 | `research/cie-t05-replay-step700` `658efcca15` | learned language development; replay lineage diverges from step 425 |
| IM | 1 | `claude/awesome-archimedes-9foebw` `9e5efa472a` | trained/programmed/hybrid native procedure execution |
| M01 | 3 | `research/cie-m01-v2` `f516c45d98` | conventional neural mathematics baseline |
| CDC | 54 | `research/cdc-c38-semantic-orbits` `c214741505` | developmental controllability, representation discovery |
| NEON | 14 | — (audits) | governing mathematical principles |
| Universal | 59 | — (studies and audits) | developmental economics, judgment, preservation |
| G05 | 4 | — | observability and controllability |
| NRI | 9 | — | original representation interpretability |

**Not recoverable from this repository** (must be supplied before they can be used):
- GLM01 / CCCR-Net (local commit 0aaf75a)
- Agent L L11 archives (CIE-L11-51.zip, CIE-L11-52A.zip)
- CIE-T02-audit.zip and CIE-T04-step50.zip
- The full CPU01-CHK07 and BENCH36 archives
- The original T05 step-525 binary

## Experiments

| ID | Question | Result |
|---|---|---|
| [Q3](q3/REPORT.md) | Does the learner acquire the intended relationships, or training-consistent confounds, and which experience removes them? | Six arms (conventional, random expansion, balanced counterfactual, active disagreement, direct restructuring, active plus block-local protection) under matched expenditure (800 sentences, 100 updates), 3 seeds, supervised every 25 updates. **Only the cue confound "now" ⇒ REV is removed** (C, D and F by b1/b2; E by a compiled rule at b0). Control probes show the K-membership 'confound' is a construction failure (gap ≈ 0). Argument order and REV-from-frame-structure stay at ≤ 0.23 and ≤ 0.6 on novel frames against controls of 1.0: **construction generalization remains the obstruction**. Removing "now" unmasks a dependency on it. Continued training costs C/D (A: 127/130 → 96/99). Only block-local protection holds them (138/129). E's semantically wrong rule collapses C/D (22/21) while incumbent measures stay unchanged. Novel-frame paraphrase distance rises 25–80% with effective rank stable. No arm meets the prerequisites; `q3test` sealed; no promotion. |
| [ANLU Stage O](anlu/REPORT.md) | Can a dictionary-first curriculum (WordNet, 1,206 words / 1,210 concepts) establish lexical identity, type, definitions, synonymy, equivalence, hierarchy and polysemy as internalized, causal, reusable structure, with scaffolds withdrawn on demonstrated competence? | Substages O1–O5 gated on dev, supervised every 25 updates (68 boundaries), C-shuffle and C-frozen controls to b59, 8 registered amendments. O1 met at b16, O2 at b33, O3 at b51 (Am. 7–8). **O4 stalled** (held-out direct is-a 0.76 against 0.90; 2-hop 0.86 never trained); O5 not reached (contextual sense at chance). The genus word is read causally (ablation −0.25 against −0.02; substitution +0.39 against +0.10). **C-shuffle passes O1–O3 sooner with wrong definitions:** those gates certify association and structural synonymy, and definition content matters for the hierarchy (0.74 against 0.58) and about a quarter of synonymy. C-frozen cannot internalize type (0.60; 1.00 scaffolded). The scaffold was never withdrawn. C/D 127/130 → 58/52, G held under protection. `q1_b100` stays canonical; lineage saved as `anlu_o_b068`; Amendment 9 proposed, not executed. |
| [ANLU Amendment 9](anlu/REPORT_A9.md) | Do the conceptual representations from the dictionary-first route generalize, discriminate contextual senses, and causally participate in downstream computation, beyond association? Which registered interventions help? | Dictionary v2 (SemCor senses, relations, 505 held-out definitions, compositions); 8 qualification instruments with causal tests; 10 screen arms × 2 seeds; lineage L with C-shuffle, C-frozen and C-conv at matched expenditure; amendments A9.1–A9.3. **No intervention qualifies.** Sense choice never beats the frequency prior: the original objective taught word identity, SemCor teaches the prior, and the evidence is thin (a learner-free kNN gains +0.017). **L's definition knowledge is trunk-carried and causal:** G2a 0.89, against 0.01 for C-shuffle and 0.39 for C-frozen; C-conv's refit erodes from 0.51 to 0.25. Q1 unseen definitions are small (MRR 0.039, chance 0.003). Hierarchy is weak (G4a 0.71). The A9.1 coarse-sense gate is mostly part of speech (A9.3). Claim 2 is not supported. L stalled at b41. |
| [ANLU Amendment 10](anlu/REPORT_A10.md) | Can the educated trunk explain what it has learned through free-running generation, and is the decoder consuming acquired concepts or memorizing language? | Tied open-vocabulary GRU decoder; G1–G7 with causal tests; 7 matched arms (educated vs untaught, correct vs shuffled, frozen vs trainable, structured vs conventional, conditioned vs no access, attention); A10.1–A10.5. **At Hd 64, no generative gate passes.** Output is grammatical phrase formation without semantic content (G2 top-10 ≤ 0.05). Generation without the semantic curriculum erodes A9 G2a (0.887 → 0.702). D-attn collapsed until clipped (A10.3). **Diagnosis (A10.4):** access works (a decoder trained on concept-trained trunks retrieves 0.75–0.88 of 128 definitions, against 0.11 for the untaught trunk), shuffled definitions are nearly as decodable, and Hd 64 cannot hold about 1,000 definitions (0.17) while Hd 128 reaches 0.98. **A10.5 (Hd 128, complete):** G-L generates trained-concept definitions at G2 MRR 0.050 (about 3.5× Hd 64, 50× the untaught trunk), and causal tests confirm the decoder consumes c. The conventional arm matches its generation but erodes A9 G2a to 0.628, so the curriculum preserves knowledge rather than driving generation. Unseen definitions and contextual sense fail in every arm: the bottleneck is now S-2 (Q06). P1, P3 and P4 hold; P2 is refuted (mis-specified). |
| [Q2](q2/REPORT.md) | Does developmental movement in parameter space compose? | Phase A/B (measurement). In a persistent learner, displacement includes **inherited optimizer momentum** (‖d‖ = 4.73 with zero gradient), which dominated the first pass. Corrected objective directions are nearly orthogonal and compose almost additively (residual ≤ 0.03). However, joint gradient training is equally additive (cos ≥ 0.99 to the sum), so this is not evidence of special geometry. Only binding and invariance give large directions, and they interfere. **Phase C1–C4** (optimizer-aware): under fresh Adam, joint vs arithmetic diverge by 48%, so Phase B additivity depended on inherited Ω. Binding's Phase A gain was drift-borne. Projecting the invariance update off a sketched incumbent-sensitive subspace (<5% of its norm) keeps the paraphrase gain (ratio 0.66 → 0.11–0.13), leaves incumbent decisions unchanged, and raises dev C/D to 126–148 versus ordinary training's 60–91 (G falls slightly). The sketch costs 1.8M token passes. **C5** (four compounding interventions, seven protection arms): the paraphrase-ratio gain proved to be denominator expansion (absolute paraphrase distance rises). Protection is decisive once interventions compound (unprotected C+D 257 → 3; protected 146–203; random subspace = none). Recomputing protects best (180× training cost per intervention); block-local reuse ends at parent C+D with G 200 at no maintenance cost. Randomized rank-384 sketches of the same state overlap only 0.35. No candidate meets the q2test prerequisites. Dev only; `q2test` sealed; no promotion. |
| [Q1](q1/REPORT.md) | Which source of novelty breaks the learner, and where in R → B → C? | **Closed; sealed test measured once:** C 0 → 21/200, D 0 → 19/200 (dev 127/130), E 127 → 148, G 164 → 200. Q1-a, c, d met; **Q1-b, Q1-e not met.** Dev development exposed and partly removed a K-membership shortcut (invariance 0.54 → 0.84). Direct edit and gradient correction were promoted. The s02 effect was a favourable draw. Paraphrase convergence (S14) transfers to unseen frames but costs competence. |
| [Q0](q0/REPORT.md) | Can one persistent state learn, store, execute, compose, revise and propagate the charter's dax/wug task? | Dialogue exact; mechanism criteria 99.5–100% on training constructions with controls failing as predicted; replay-gated Phase B preserves exactly; rollback bitwise. **Held-out constructions fail (0/200)**: language interface is the binding obstruction. 3/10 registered criteria met. |
