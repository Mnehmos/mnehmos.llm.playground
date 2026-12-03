# EDI08 host channels, causal influence and the native-execution boundary

EDI08 keeps the EDI07 interface (`../edi07/HOST_CHANNELS.md`). The machine's only
transition is still `tick(self, env=None)`, and it takes no host-decision argument.

| Channel | Interface | What crosses | Change from EDI07 |
|---|---|---|---|
| **H_init** | `EDI08(..., lazy, judge, jq, jt, cost_ratio, neg_cache, nc_size, learn_gate, const_pat, reclaim, shadow, explore)` | Configuration constants. Every switch is an architecture switch used for matched comparisons. `jt` (B3 threshold) is calibrated **offline** on a separate calibration seed (`results/judge_calibration_n*.json`); `jq` (B2 attempt probability) is matched **offline** to B4's realised attempt rate. Both are therefore exogenous constants, declared as such. | New constructor arguments. |
| **H_init (knowledge admission)** | `admit_rules(other, mode)` | Another machine's rule registers. | **Trust boundary closed** for `full` / `incremental` / `lazy`: the receiver verifies structure (gates) and semantics (`2^k`-lane formal certificate, gates) before a rule may justify anything. `trusted` remains as the EDI07 control. |
| **H_init (knowledge carry-over)** | `run.carry(src, ...)` | `r_*`, `j_*`, `nc_*` registers of a machine **the experiment itself ran**, copied into a fresh workspace (judgment held-family phases, history arms). | New. Used only to give every held family an identical starting knowledge state. The copied rules were certified by the source machine (they are its own learned or admitted rules). |
| **H_init (history arms)** | assignment of `j_*` registers in `run.exp_history` | Genuine / fresh / shuffled / frequency-matched / association-free judgment statistics. | New, experimental intervention (Exp I). |
| **H_clock** | calling `tick` | 1 bit per transition | — |
| **H_env** | `tick(('ckt', gates, out))` | as EDI06S | — |
| **H_obs** | `observe()`, `halted()`, `check_log`, `learn_log`, **`dec_log`**, **`admit_log`**, `counters`, **`shadow_ticks`** | Read-only copies. | `dec_log`, `admit_log` and `shadow_ticks` are new. None of them is read by the machine. |

## Diagnostic instrumentation that is *removed* from the accounting

`shadow=True` runs, after each rule hit, the exhaustive check the hit replaced
(`_shadow_check`). Its activations, regions, counters, check-log entry and scratch
state are restored afterwards; only `shadow_ticks` and the decision log record its
cost. Shadow runs make the **same decisions** as non-shadow runs (no machine register is
written by the shadow check). The B7 oracle and the equality-lemma ceiling are computed
from these logs and are **diagnostic, not attainable policies**.

## Host computation that is not charged as gate activations

These steps run in host Python on values that were read through gates. Their branch
conditions depend only on gate-read values, so they are deterministic functions of machine
state; **that does not make them native neural execution** (directive §11).

| Host decision | Where | Status in EDI08 |
|---|---|---|
| Cone traversal order (which marked node next) | `_cone` | Gate-native selection (`_last` priority encoder); the Python `while` loop that iterates is host scheduling. |
| Topological order of the cone, list reversal | `_cone`, `_lane_eval`, `_check` | Host list; values read through gates. |
| Rule-construction bookkeeping: frontier set, sorting, renumbering, deepening loop | `_learn`, `_learn08` | Host; `host_ops += len(body) + len(frontier)` per attempt (declared unit cost). |
| Matcher recursion and binding dictionary | `_match` | Host; `host_ops += 1` per call (declared unit cost). Node fetches and id equalities are gates. |
| Admission loop scheduling over pattern positions | `_struct_ok` | Host loop; `host_ops += 4·EP` per record. The validity predicates are gates. |
| Lane-completion candidate loop (exact mode) | `_observe_stage` | Host loop; each iteration's selection (`first`), validity read and completion are gates. |
| Per-rule attempt loop | `_apply_rules` | Host loop over the gate-computed index bits; `host_ops += 1` per rule. |
| `dec_log`, `admit_log`, `learn_log` | everywhere | Observation only. |

`host_ops` is reported in every result row. It is **not** converted into activations
because no defensible conversion exists: a host step can stand for anything from one gate
to a whole sub-machine. The native-execution boundary criterion (§14.10) is therefore
**not met**, and is reported as not met.

## Causal-influence statement
- With every EDI08 switch at its default, EDI08 makes EDI07's decisions
  (`results/regress.json`: identical outcome trace, every EDI07 field equal at n = 6, L).
  Activations differ by +0.60% (the `r_q` mask and the attempt popcount in the rule
  index).
- With `learn=False, use_rules=False`, EDI08 reproduces EDI06S's decisions and every
  EDI06S field. Activations differ by **+0.55%**: the overhead is EDI07's
  justification-register write (`n_just`, `n_rule`; region `write`, +63.8 M at n = 6),
  present since EDI07 and **not disclosed in EDI07** ("bit for bit" there referred to state
  and decisions). This is a correction to the EDI07 record.
- The EDI06 regress and controls run through EDI08 with decisions identical to the
  recorded EDI06 results.
