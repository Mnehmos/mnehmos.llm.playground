# EDI07 capability ledger

Labels are those of `../edi06s/CAPABILITY_LEDGER.md`.
- **Origin:** programmed, trained (EDI07 has none) or discovered.
- **Evidence:**
  - T = Lean theorem;
  - K = kernel certificate on a persisted state;
  - X = experiment against the independent reference;
  - R = regression.

**Retained.**
- With the lemma memory off, EDI07 reproduces EDI06S bit for bit (R, `results/regress.json`).
- The EDI06 regress and controls run through EDI07 with decisions identical to the recorded
  EDI06 results (R).
- Every EDI06S capability is therefore retained in the same machine.

## New capabilities

| # | Capability | Mechanism | Origin | Evidence |
|---|---|---|---|---|
| 1 | Endogenous lemma construction from its own proofs | After each check-proved merge: dependency analysis (cone marking), exclusive cut, formal variables at the frontier | **Programmed mechanism; discovered content.** The rules are not supplied: they come from the machine's own verified merges. | X `learn_results`, n = 6, 8, 10 |
| 2 | Generalization certificate (instance ≠ identity) | Both sides evaluated on all `2^k` formal assignments; deepening through shared nodes on failure | programmed | T `instance_not_general`, `table_identity_subst`, `deepen_sound`; X `rules_formally_valid = rules`; K C7; control `gen_cut` unsound at every `n` |
| 3 | Persistent lemma memory | 64 rule registers (`r_*`), saved and restored with the machine | programmed | X `persistence_identical`, `settings_restored` |
| 4 | Proof-directed resolution (no observation) | Class-level matching, then RHS by structural-hash lookup only, then merge | programmed | T `rule_apply_sound`, `rule_resolves_candidate`; X 0 unsound pairs; checks −58% to −66% in phase B |
| 5 | Three-way verdicts with recorded justification | `n_just` (leaf / built-in / strash / learned rule / check / complete observation / refuted new class); `n_rule` | programmed | X `node_justifications`; signature agreement alone never merges (EDI06S `sig_insufficient`) |
| 6 | Cheap selection of applicable lemmas | Discrimination index on the root-child descriptors | programmed | X same decisions, lower `rule_match` cost (L vs L_noindex) |
| 7 | Cross-domain proof reuse | `migrate_rules` (H_init): a memory learned at n = 6 is used at n = 8 and n = 10 | programmed channel; discovered content | T `migrate_preserves`; X `transfer` |
| 8 | Distinguishing verified equivalence, unresolved agreement and instance-only truth | `instance_only` is recorded and not learned; unresolved goes to a check | programmed | T `partial_identity_not_stable`; X `learn_results` |
| 9 | Full cost accounting of the lemma machinery | Regions `learn`, `learn_verify`, `learn_store`, `rule_index`, `rule_match`, `rule_rhs`, `rule_gate` | — | `results/learn_n*.json`. Lower bounds only: see the `HOST_CHANNELS.md` disclosure. |

## Remaining external dependencies
1. **Task supply (H_env):** the circuits and their order.
2. **Migration precondition.** Migrated rules are trusted. `MemOK` of the source is
   discharged by C7 (external), not by the receiving machine (P7.3).
3. **The bounds are supplied:** rule capacity 64, `KV` = 6 variables and `EP` = 12
   nodes per side. There is no reclamation: when the memory is full, learning stops.
4. **Choosing whether to use lemmas at all is not endogenous.** The machine applies
   every indexed rule. The measurement (README) shows that this choice matters, and
   making it is judgment (EDI08).
5. **Independent verification** stays external: `reference06s.py`, `run.rule_tt` and
   Lean C7.

## Negative results and limitations
- **Fewer investigations, not lower cost.**
  - In every phase and at every `n`, lemmas reduce the number of exhaustive checks.
  - They do **not** reduce total activations. Lemma matching and RHS instantiation cost
    more than the checks they replace (README §4).
  - At n = 10, refinement after *refuted* checks is about 73% of all activations. A
    rule can only replace an *equivalence* proof, never a refutation.
- **The support gate (L_sgate) is ineffective.**
  - Equivalences whose joint support reaches 6 variables rarely recur in matching form:
    1–5 rule hits per run at n = 6–10, against 172–360 per phase for L.
  - The gate itself costs gate reads at every attempt.
  - The SGATE value was chosen after the n = 6 diagnostic, so L_sgate is exploratory.
- **Constants are not pattern constants.**
  - Identities such as `NAND(x, ·) ≡ 1` end as `instance_only` (diagnostic).
  - The same failing instance is re-analysed each time it recurs; there is no negative
    cache.
- **Cost accounting excludes host-side rule-construction bookkeeping** (disclosed).
- **No saturation, no e-graph rebuilding, no rule reclamation**, and no rules for
  refutation (no "lemma for distinctness").
- **NumPy simulation** of the gate machine, under the simulator's cost model.
