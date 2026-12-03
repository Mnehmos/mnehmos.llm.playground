# EDI07 host channels and causal influence

EDI07 keeps the EDI06S interface (`../edi06s/HOST_CHANNELS.md`). The machine's only
transition is still `tick(self, env=None)`, and it takes no host-decision argument.

| Channel | Interface | What crosses | Change from EDI06S |
|---|---|---|---|
| **H_init** | `EDI07(..., rule_cap, kv, ep, learn, use_rules, index, rule_min_support, gen_cut)` | Configuration constants. `learn`, `use_rules`, `index` and `rule_min_support` are architecture switches used **only** for matched comparisons. `gen_cut` is a **negative control** only. | New constructor arguments. |
| **H_init (lemma migration)** | `migrate_rules(other)` | Another machine's rule registers (`r_*`), use counters zeroed. | New. **Trust boundary:** the receiving machine does **not** re-verify migrated rules. Their soundness is the precondition `MemOK` (Lean `migrate_preserves`). It is discharged externally by C7 for the exported memories. The `controls` experiment shows what happens when the precondition is violated. |
| **H_init (seeded points)** | `p0` | as EDI06S (pairwise-distinct precondition enforced) | — |
| **H_clock** | calling `tick` | 1 bit per transition | — |
| **H_env** | `tick(('ckt', gates, out))` and the EDI05/EDI06 packets | as EDI06S | — |
| **H_obs** | `observe()`, `state_hash()`, `halted()`, `check_log`, **`learn_log`**, `counters` | Read-only copies | `learn_log` is new: an observation-only record of each learning attempt. It is never read by the machine. |

## Decisions taken inside the machine
Everything from EDI06S, plus the following.
- **Rule use**, after the built-in rules and a structural-hash miss:
  - discrimination-index bits over the rule registers;
  - per-rule register read;
  - matching on class ids (node fetches and id equality through gates);
  - RHS instantiation by structural-hash CAM lookups only;
  - merge into the RHS class, or fall through to the EDI06S signature path.
- **Learning**, after every `merge_checked`:
  - free-slot test (learning is skipped when the memory is full);
  - cone marking for N and c, shared and exclusive masks;
  - child reads;
  - formal truth tables of both sides on 2^k lanes (the generalization certificate);
  - duplicate CAM;
  - rule store.

## Host computation that is *not* charged (disclosure)
These steps run in host Python on values that were read through gates.
- **Rule construction** in `_learn`: frontier set, sorting, renumbering into pattern
  references, and the deepening loop.
- **Matcher control** in `_match`: recursion and the binding dictionary.

Their branch conditions depend only on gate-read pointers, so the computation is
deterministic and endogenous: there are no host decisions in the sense of O17. It is,
however, **not costed as activations**. The `learn`, `rule_match` and `rule_rhs` region
costs are therefore **lower bounds**. Every lemma-memory cost comparison in the README is
already unfavourable to lemmas, and this disclosure makes it more so.

## Causal-influence statement
- With `learn=False, use_rules=False`, EDI07 reproduces EDI06S bit for bit (n = 6, S2 and
  S2+retain: identical outcome trace and every EDI06S field equal; `results/regress.json`).
  So the new registers have no influence when they are disabled.
- The EDI06 regress and controls run through EDI07 with decisions identical to the
  recorded EDI06 results.
