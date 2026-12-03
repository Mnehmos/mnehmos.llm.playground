# EDI07 → Claude / Lean 4 mathematical handoff

This document follows `../edi06s/LEAN_HANDOFF.md`. Formal results concern **models**. They
touch the implementation only through:
- a kernel certificate about **persisted lemma memories** (C7); or
- experiments against the independent reference (`../edi06s/reference06s.py`, and
  `run.rule_tt` for exported rules).

**No theorem here proves the NumPy machine correct.**

## 1. Model theorems (default build; `lean/EDI/E07_Lemma.lean`, `O15_Abstraction.lean`)
Axioms are listed in `lean/logs/axioms07.txt`. All are among `propext`,
`Classical.choice` and `Quot.sound`; there is no `sorryAx`.

| Theorem | Statement | Role in EDI07 | Status |
|---|---|---|---|
| `instance_not_general` | `NAND(x, NAND(x, x)) ≡ 1` holds, but its cut abstraction `NAND(v₀, NAND(v₁, v₁)) ≡ 1` does not | Why a verified instance must be **re-certified** on its own formal table before it is stored. The `gen_cut` control skips this step and is unsound. | Refutation (counterexample) |
| `table_identity_subst` (O15) | Two expressions over variables `< k` with equal `2^k` tables are equivalent under **every** substitution | The generalization certificate (`_formal_equal`) makes a rule a universal identity | Proved |
| `partial_identity_not_stable` (O15) | An identity that holds only on part of the assignments is not stable under substitution | Instance-only results are not learned | Proved |
| `general_gives_instance` | A certified rule, substituted with the frontier, re-proves the instance it came from | Learning never loses the proof it started from | Proved |
| `subst_subst`, `deepen_sound` | Substitution composes; a deepened cut instantiates to the same instance | Deepening the cut through shared nodes is sound | Proved |
| `rule_apply_sound` | A universal rule, a match up to class equivalence, and exact classes together give node ≡ RHS instantiated with **any** class members | Matching on class ids, not terms, is sound | Proved |
| `rule_resolves_candidate` | If the instantiated RHS is the unresolved candidate, the node may merge into it | Proof-directed verdict: **no observation** needed | Proved |
| `MemOK`, `store_preserves` | Storing a certified rule preserves "every stored rule is an identity" | Lemma-memory invariant | Proved |
| `migrate_preserves` | Any sub-memory of a `MemOK` memory is `MemOK`, at any `n` | Cross-domain reuse (transfer) is sound **given** `MemOK` of the source | Proved |
| `corrupt_breaks` | A memory holding a non-identity is not `MemOK` | Any decision procedure for `MemOK` must reject the corrupted control | Proved |

Reflexivity, symmetry, transitivity, congruence and substitution of `Equiv` are those of
O11 and O15 (EDI-M01). EDI07 uses them as the proof calculus behind `rule_apply_sound`.

## 2. Kernel certificate C7 (`lake build EDI07Cert`)
- **Files.**
  - `lean/EDI/E07_Certificates.lean`: the statements, `lemmaOK`, and `lemmaOK_universal`;
  - `lean/EDI/E07CertData.lean`: generated data.
- **Generator.** `lean/scripts/gen_edi07_certificates.py` unfolds each exported rule's two
  NAND DAGs into `Expr` trees. This is plain re-indexing; nothing about the rule is
  trusted.
- **Input.**
  - `edi07/results/rules_n{6,8,10}.json`: the memory of config L after phase B at each
    `n`;
  - `edi07/results/rules_corrupted.json`: the `controls` memory with one RHS root
    redirected.
- **`lemmaOK (k, l, r)`** decides three things:
  - `l.VarsLt k`;
  - `r.VarsLt k`;
  - `tt k l == tt k r`.
- **Theorems.**
  - `edi07_n{6,8,10}_checked`: every stored rule passes `lemmaOK` (`decide +kernel`).
  - `edi07_n{6,8,10}_universal`: through `table_identity_subst`, every stored rule is
    sound under every substitution, i.e. at every site where the machine may apply it,
    in any circuit, at any number of inputs.
  - `edi07_corrupt_rejected`: the corrupted memory fails.
- **Axioms.** See `lean/logs/axioms07cert.txt`; the build record is in
  `lean/logs/edi07cert_build.txt`.
- **Scope.** C7 certifies the persisted rule registers. It does **not** certify:
  - the matcher, which is `rule_apply_sound` plus the experimental audit;
  - the class ids the matcher binds to, which are certified by C6S-style certificates
    only for the EDI06S states.

## 3. Hypotheses vs implementation

| Mechanism | Theorem | Hypothesis | Holds in EDI07? |
|---|---|---|---|
| Generalization certificate | `table_identity_subst` | Both sides only use formal variables `< k`, and their `2^k` tables are equal | X `rules_formally_valid = rules` for every learning config at n = 6, 8, 10. K C7. |
| Gen-cut control | `instance_not_general` | The certificate is skipped | X unsound pairs at every `n`; invalid stored rules (`results/summary.json`) |
| Matching on classes | `rule_apply_sound` | Bindings are consistent, and class ids are exact (FR) | X 0 pair errors and 0 unsound pairs in every sound config; EDI06S FR audits pass |
| RHS by strash only | `rule_resolves_candidate` + `strash_congr` | Lookups hit only existing canonical nodes | By construction (no node creation in `_instantiate`); X audit |
| Memory invariant | `store_preserves` | Only certified rules are stored | X, K |
| Migration | `migrate_preserves` | **The source memory is `MemOK`** | Not checked by the receiving machine (`HOST_CHANNELS.md`). K C7 for the exported memories; the `controls` experiment shows the violation. |

## 4. Open obligations
1. **P7.1, matcher refinement.** The class-id matcher (`_match`, unordered at every
   pattern node, consistent bindings) is shown sound in the model by
   `rule_apply_sound`. A slot-level refinement proof is open.
2. **P7.2, constants in patterns.** Frontier constants are abstracted as variables
   (`diagnostics/instance_only_probe.out`), which makes identities such as
   `NAND(x, ·) ≡ 1` unlearnable. A pattern language with constants would need
   `table_identity_subst` restricted to substitutions that fix them. This is easy to
   state, but it is not done.
3. **P7.3, internal migration check.** `migrate_rules` could re-run `_formal_equal` on each
   incoming rule. That would discharge `MemOK` endogenously (a programmed check, the same
   gate cost as learning verification). Not implemented.
4. **P7.4, cost model.** There is no theorem about cost. Whether lemmas reduce
   activations is an empirical question, and the answer at these sizes is **no**
   (README §4).

## 5. Build
```bash
cd research/cie_edi/lean
lake build                                       # default library incl. E07_Lemma
lake env lean EDI/Audit07.lean                   # axioms of the EDI07 model theorems
python3 -I scripts/gen_edi07_certificates.py N6=../edi07/results/rules_n6.json \
  N8=../edi07/results/rules_n8.json N10=../edi07/results/rules_n10.json \
  Corrupt=../edi07/results/rules_corrupted.json
lake build EDI07Cert                             # C7 and the corrupted-memory control
lake env lean EDI/Audit07Cert.lean               # axioms of C7
```
