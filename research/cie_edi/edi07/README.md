# CIE-EDI07 — endogenous proof construction (lemma memory)

Stacked on EDI06S (`../edi06s/`). Directive: *continue into EDI07 with endogenous proof
construction as a mechanism for reducing the future cost of computational investigation.
Autonomous recursive self-improvement remains excluded.*

**Result in one paragraph.**
- The machine now constructs, certifies, stores and reuses its own lemmas. Every stored
  lemma is a universal identity:
  - checked independently (`rule_tt`);
  - kernel-certified (Lean C7);
  - sound when reused at other `n` (transfer).
- With lemmas, **41–70% fewer exhaustive checks** are needed (58–66% on the fresh
  phase B workloads), with 0 pair errors in every sound configuration.
- They do **not** reduce the future cost of investigation in activations. Every learning
  configuration cost 4–22% more than the matched no-lemma baseline.
- The mechanism is measured, not assumed:
  1. lemmas only replace **equivalence** checks, and almost only the **cheap** ones
     (small support);
  2. refutations, and the refinement they trigger (up to 73% of all activations at
     n = 10), are untouched;
  3. matching and instantiation cost more than the cheap checks they replace.
- This is a negative result about cost and a positive result about soundness and reuse.

## 1. What was built (`edi07.py`)
`EDI07` subclasses `EDI06S`. With `learn=False, use_rules=False` it reproduces EDI06S bit
for bit (`results/regress.json`).

| Mechanism | Origin | Where |
|---|---|---|
| **Dependency analysis.** Cones of the new node N = NAND(a, b) and of the class c by backward marking; shared and exclusive parts. | programmed | `_learn` |
| **Abstraction (scope).** The frontier of the exclusive parts becomes formal variables. LHS = N's exclusive DAG, RHS = c's exclusive DAG (or a variable). Bounds: `k ≤ KV = 6` variables, `≤ EP = 12` nodes per side. | programmed | `_learn` |
| **Generalization certificate.** Both sides on all `2^k` formal assignments. On failure, deepen through shared frontier nodes. If no internal frontier node is left, the result is `instance_only` and nothing is learned. | programmed | `_formal_equal` |
| **Consolidation.** Duplicate CAM, 64 rule slots, skip when full (no reclamation). | programmed | `_store_rule` |
| **Use.** Discrimination index → class-level match (unordered, consistent bindings) → RHS by structural-hash lookup only → merge without observation. | programmed | `_apply_rules` |
| **Justification record.** `n_just` (leaf / built-in / strash / learned rule / check / complete observation / refuted new class), and `n_rule`. | programmed | `_write` |
| **The lemmas themselves.** | **discovered** (from the machine's own check-proved merges; none supplied) | `results/rules_n*.json` |

Nothing is trained. Selecting, ordering and bounding are programmed. The content of the
lemma memory is discovered.

## 2. Experiments
- **Workloads.** `reference06s.workload(n, seed, 64)`, 208 random circuits per phase.
  - Phase A uses the EDI06S geometry workload (seed `6000+n`).
  - Phase B is a fresh workload (seed `7000+n`) on the **restored** machine (save → load),
    so phase B measures the *future* cost after learning.
- **Configs** (`run.py learn n`).
  - S2: EDI06S selective, no lemmas.
  - L: learn and use.
  - L_noindex: L without the discrimination index.
  - L_sgate: lemmas only for checks of joint support ≥ 6. **Exploratory**: the
    threshold was chosen after the n = 6 cost diagnostic.
  - X_gen_cut: **negative control**, rules stored without the generalization
    certificate.
- **Independent verification.**
  - `edi06s/run.audit` uses reference truth tables for every pair, node, class, check
    and point.
  - `run.rule_tt` re-evaluates every exported rule.
  - Lean C7 kernel-checks the exported memories.

### 2.1 Learn (results/learn_n{6,8,10}.json)

| n | config | A act (G) | A checks | A rule hits | B act (G) | B checks | B rule hits | pair err A/B | unsound A/B | rules (valid) |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | S2 | 12.34 | 451 | 0 | 11.62 | 544 | 0 | 0/0 | 0/0 | 0 (0) |
| 6 | L | 13.80 | 134 | 317 | 14.20 | 184 | 360 | 0/0 | 0/0 | 64 (64) |
| 6 | L_noindex | 14.10 | 134 | 317 | 14.91 | 184 | 360 | 0/0 | 0/0 | 64 (64) |
| 6 | L_sgate | 14.21 | 450 | 1 | 12.06 | 544 | 0 | 0/0 | 0/0 | 64 (64) |
| 6 | X_gen_cut | 9.31 | 66 | 510 | 9.15 | 43 | 654 | **181/161** | **71/69** | 12 (**6**) |
| 8 | S2 | 26.66 | 496 | 0 | 25.36 | 425 | 0 | 0/0 | 0/0 | 0 (0) |
| 8 | L | 29.13 | 222 | 274 | 27.36 | 177 | 248 | 0/0 | 0/0 | 64 (64) |
| 8 | L_noindex | 29.52 | 222 | 274 | 27.96 | 177 | 248 | 0/0 | 0/0 | 64 (64) |
| 8 | L_sgate | 29.74 | 492 | 4 | 26.01 | 424 | 1 | 0/0 | 0/0 | 64 (64) |
| 8 | X_gen_cut | 11.20 | 64 | 766 | 8.68 | 30 | 713 | **137/164** | **61/81** | 6 (**4**) |
| 10 | S2 | 46.24 | 417 | 0 | 51.95 | 326 | 0 | 0/0 | 0/0 | 0 (0) |
| 10 | L | 48.50 | 245 | 172 | 54.40 | 119 | 207 | 0/0 | 0/0 | 62 (62) |
| 10 | L_noindex | 48.90 | 245 | 172 | 54.81 | 119 | 207 | 0/0 | 0/0 | 62 (62) |
| 10 | L_sgate | 48.91 | 416 | 1 | 53.02 | 325 | 1 | 0/0 | 0/0 | 64 (64) |
| 10 | X_gen_cut | 13.19 | 56 | 899 | 9.04 | 1 | 705 | **253/156** | **76/60** | 1 (**0**) |

- **Soundness.** In every sound config (S2, L, L_noindex, L_sgate), at every `n` and in
  both phases:
  - 0 pair errors and 0 unsound pairs;
  - every audit passes (`report07.py`).
  - Save → load reproduces the state hash, and the settings are restored.
- **Learned lemmas are all universal.** For L, L_noindex and L_sgate,
  `rules_formally_valid = rules` at every `n`.
- **The generalization certificate is load-bearing.** Without it (X_gen_cut):
  - invalid rules are stored;
  - they fire hundreds of times;
  - they merge inequivalent circuits (up to 81 unsound pairs).

  The low activation count of X_gen_cut is the cost of being wrong. The Lean witness is
  `instance_not_general`.
- **The index changes cost, not decisions.** L and L_noindex make identical decisions
  (same checks, same hits). The index saves 0.3–0.7 G per phase in `rule_match`.

### 2.2 Where the cost goes (the mechanism of the negative result)
Region sums from `learn_n*.json`. The lemma overhead is
`rule_index + rule_match + rule_rhs + learn*`, a lower bound (see §5).

| n | phase | S2 check region (G) | L check region | L lemma overhead | S2 refine share of activations |
|---|---|---|---|---|---|
| 6 | A | 1.48 | 1.20 | 1.78 | 34% |
| 6 | B | 1.94 | 1.07 | 3.54 | 22% |
| 8 | A | 2.02 | 2.13 | 2.39 | 56% |
| 8 | B | 2.14 | 1.54 | 2.65 | 53% |
| 10 | A | 2.24 | 2.45 | 2.06 | 69% |
| 10 | B | 2.12 | 2.26 | 2.32 | 73% |

Check counters split by verdict (S2 → L; `eval_lanes_check` is the number of lanes
evaluated by checks):

| n | phase | equal checks | refuted checks | check lanes | lanes per check |
|---|---|---|---|---|---|
| 6 | A | 400 → 83 | 51 → 51 | 53,636 → 39,160 | 119 → 292 |
| 6 | B | 537 → 177 | 7 → 7 | 58,528 → 47,500 | 108 → 258 |
| 8 | A | 390 → 116 | 106 → 106 | 277,692 → 262,476 | 560 → 1,182 |
| 8 | B | 397 → 149 | 28 → 28 | 284,436 → 266,528 | 669 → 1,506 |
| 10 | A | 250 → 78 | 167 → 167 | 1,237,092 → 1,224,680 | 2,967 → 4,999 |
| 10 | B | 266 → 59 | 60 → 60 | 1,343,384 → 1,333,488 | 4,121 → 11,206 |

**Reading.**
1. **Rules never touch refutations.** The refuted-check counts are identical. A learned
   equivalence cannot refute anything, so the refinement that follows a refutation is
   unchanged. That refinement is the dominant cost at n ≥ 8.
2. **Rules replace the cheap equivalences.**
   - At n = 10 phase B, 78% of the equal checks disappear but only 0.7% of the check
     lanes. The equivalences that recur in matching form have small supports.
   - The expensive ones (large support, large cones) either exceed the rule bounds
     (`too_large`: 18, 21 and 22 attempts at n = 6, 8, 10) or do not recur.
3. **Matching is not free.** Each pending node is matched against the indexed rules by
   per-rule register reads. The `rule_match` and `rule_rhs` costs exceed the check cost
   saved.
4. **The support gate inverts the trade-off but finds nothing to reuse.** L_sgate tries
   lemmas only where checks are expensive, which cuts the matching cost by 3–5×. But
   equivalences with joint support ≥ 6 almost never recur in matching form: 1–5 hits per
   run.

### 2.3 Transfer (results/transfer.json)
Source: one machine learns at n = 6 on the phase A workload (59 rules). Its memory is
migrated through H_init into fresh machines at n = 8 and n = 10, which ingest the phase B
workloads (seed `7000+n`).

| n | config | act (G) | checks (equal / refuted) | rule hits | migrated rules used | pair errors | unsound |
|---|---|---|---|---|---|---|---|
| 8 | T0 none | 25.97 | 428 (325 / 103) | 0 | — | 0 | 0 |
| 8 | T1 migrated, use only | 27.60 | 213 (110 / 103) | 215 | 20 of 59 | 0 | 0 |
| 8 | T2 migrated + learn | 27.71 | 195 (92 / 103) | 233 | 20 of 59 | 0 | 0 |
| 8 | T3 learn only | 28.24 | 205 (102 / 103) | 223 | — | 0 | 0 |
| 10 | T0 none | 46.33 | 410 (239 / 171) | 0 | — | 0 | 0 |
| 10 | T1 migrated, use only | 47.97 | 233 (62 / 171) | 177 | 18 of 59 | 0 | 0 |
| 10 | T2 migrated + learn | 48.08 | 227 (56 / 171) | 183 | 18 of 59 | 0 | 0 |
| 10 | T3 learn only | 48.18 | 232 (61 / 171) | 178 | — | 0 | 0 |

- **Proof reuse across domains is sound and effective in count.**
  - Lemmas learned on 6-input circuits are used on 8- and 10-input circuits with no
    error, as `migrate_preserves` predicts: universality does not depend on `n`.
  - Migration alone (T1) removes about as many checks as learning locally (T3), at
    lower activation cost, because it pays no learning cost.
  - Migration plus learning (T2) gives the fewest checks.
- **The cost picture is unchanged.**
  - Activations are +6.3% (n = 8) and +3.5% (n = 10) for T1 over T0.
  - The refuted checks (103, 171) are identical in every arm.

### 2.4 Corrupted-lemma control (results/controls.json)
A memory learned at n = 6 (59 rules, all valid) is migrated into a fresh machine, and a
fresh workload is ingested. In the corrupted arm, one heavily used rule (slot 0, `k` = 2,
35 uses in the source) has its RHS root redirected to another formal variable. This is a
labelled adversarial intervention.

| arm | pair errors | unsound pairs | checks | rule hits | rules valid |
|---|---|---|---|---|---|
| intact | 0 | 0 | 214 | 221 | 59/59 |
| corrupted | 69 | **11** | 217 | 225 | **58/59** |

- **The machine uses a migrated rule without re-checking it.** This is the `MemOK`
  precondition of `migrate_preserves`, and A16 in `../ARCHITECTURE.md`.
- **External checks catch the corruption:**
  - the independent `rule_tt` (58/59);
  - Lean `edi07_corrupt_rejected` (C7).

## 3. Verdict taxonomy (the three-way distinction)
- **Verified equivalence.** Built-in rule, structural hash, learned rule (certified
  universal identity plus class match), support-reduced exhaustive check, or complete
  observation with distinct points.
- **Refuted.** A signature lane, or a check counterexample (which becomes a new point).
- **Unresolved.** Signature agreement on incomplete points. It never merges; it
  triggers a check (EDI06S `sig_insufficient`).
- **Instance-only.** The instance is true but its cut abstraction is not an identity. It
  is recorded and not learned (`partial_identity_not_stable`).
  - **Diagnostic** (`diagnostics/`): every `instance_only` frontier seen at n = 6
    contained the **constant node** `const1`, which the abstraction treats as a
    variable.
  - The same failing instance was re-analysed 5 times. There is no negative cache.

## 4. Assessment against the directive
- **Endogenous proof construction: achieved, at the scale tested.**
  - Lemmas are constructed by the machine from its own proofs, certified by its own
    gate-level formal check, stored persistently, and reused across circuits, across
    a save/restore boundary and across `n`.
  - Reflexivity, symmetry, transitivity, congruence and substitution are the `Equiv`
    calculus (O11/O15). Instantiation is substitution (`rule_apply_sound`).
  - Dependency validation is the cone analysis; scope is the cut.
  - Counterexamples come from the instance-vs-generalization refutation and from check
    refutations.
- **Reducing the future cost of investigation:**
  - **Achieved** in the number of investigations: 58–66% fewer exhaustive checks in
    phase B.
  - **Not achieved** in activations: +4.7% to +22% in phase B.
  - The measurement locates why. Future cost is dominated by **refutation and
    refinement**, which equivalence lemmas cannot reduce.
  - A mechanism that reduces it would need knowledge about *distinctness*: for example,
    reusable separating points, or lemmas that predict refutation. EDI06S's selective
    observation is one partial instance.
- **Proof-directed investigation that avoids unnecessary work:** only in the counting
  sense above. Choosing *when* to use lemmas, by measured cost, is judgment and belongs
  to EDI08.

## 5. Limitations and disclosures
- **Accounting.** Rule construction (frontier, renumbering, deepening loop) and matcher
  control flow run in host Python on gate-read values. They are **not charged**
  (`HOST_CHANNELS.md`). Lemma costs are therefore lower bounds, and the negative cost
  result is conservative.
- **Exploratory parameter.** SGATE = 6 was chosen after the n = 6 diagnostic.
- **Bounds.** KV = 6, EP = 12 and 64 slots are supplied. There is no reclamation, and
  learning stops when the memory is full (`learn_skipped_full`).
- **Superseded runs.** A first learn run analysed candidates before testing for a free
  slot, wasting learn cost when the memory was full. Those logs and rule files are in
  `logs/superseded/` and `results/superseded/`. Fixed: learning is skipped when no slot
  is free.
- **Scale.** n ≤ 10, 208 circuits per phase, one seed per phase. These are not
  statistical claims.
- **Simulation.** NumPy gate simulation, under the simulator's cost model.

## 6. Reproduction
See `../REGRESSION.md` §8. `python3 -I report07.py` must print `ALL PASS`, and
`sha256sum -c SHA256SUMS` must pass. Lean: `LEAN_HANDOFF.md` §5.

## 7. Resource accounting (wall clock, one core each, this container)
- Sums of per-config wall times: `learn 6` 1,124 s, `learn 8` 1,961 s and `learn 10` 2,541 s.
  The three ran concurrently on a 4-core container (`seconds` per row in `learn_n*.json`).
- `regress`: 278 s. `transfer`: 1,375 s for the eight rows, plus the n = 6 source run. `controls`: a few minutes.
- `lake build EDI07Cert`: 9 s.
- Clean default `lake build`: 43 s, 31 jobs.
- State per machine: the lemma memory is 19,072 bits (64 rule registers; `lemma_bits` in
  `learn_n*.json`), on top of the EDI06S node, point and class registers.
