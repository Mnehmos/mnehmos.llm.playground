# EDI06S host channels and causal influence

EDI06S keeps the EDI06 interface (`../edi06/HOST_CHANNELS.md`). The machine's only
transition is still `EDI06S.tick(self, env=None)`, and there is no host-decision argument.

| Channel | Interface | What crosses | Change from EDI06 |
|---|---|---|---|
| **H_init** | `EDI06S(n, cap, modules, nodes, kc, circuits, policy, retain, rules, pmax, p0, support_cut)` | Configuration constants. `policy`, `retain` and `rules` are architecture switches used **only** for matched comparisons. `support_cut` is a **negative control** only. | New constructor arguments. |
| **H_init (seeded points)** | `p0` | Up to `pmax` initial observation points (`n` bits each). | New. **Precondition: the points are pairwise distinct.** The constructor refuses duplicates (`ValueError`); see "Soundness finding" below. Only the S2_p32 ablation and the `sig_trust` control use it. |
| **H_clock** | calling `tick` | 1 bit per transition | — |
| **H_env** | `tick(('ckt', gates, out))` | One circuit of at most `kc` NAND gates over references `0 … n+1+kc` (≤ `kc · 2 · RB` bits) | New. The load datapath validates every reference against the gate index (`cfault` on failure) and writes the circuit buffer. It decides nothing else. |
| **H_env** | the EDI05/EDI06 packets (`load`, `txn`) | unchanged | Used by the regressions only. |
| **H_obs** | `observe()`, `state_hash()`, `halted()`, `node_bits()`, the per-tick result dict, `check_log` | Read-only copies | `check_log` is an observation-only copy of each check's inputs and outcome. It is written for the independent audit and is never read by the machine. |

## Decisions taken inside the machine (all gate-computed)
- **Scheduling:** env `ckt` > ingestion of the next gate > the EDI06 datapaths.
- **Ingestion stage**, per gate:
  - resolution through `gmap`;
  - canonical child order;
  - the five built-in rules;
  - structural-hash CAM hit;
  - signature and candidate CAM;
  - complete-observation test (`all(pact)`);
  - check, merge or refine.
- **Check inputs:**
  - joint support (OR of the support registers);
  - support ranks;
  - lane patterns;
  - cone marking by backward pointer traversal;
  - cone-local scratch evaluation;
  - lane comparison and counterexample selection (first differing lane).
- **Refinement:** first free point slot, then a one-lane resimulation of every
  representative.
- **Retention and extraction:** member write (with `retain`) and `c_best` update by
  cone-size comparison.

Python `if` statements in the ingestion path branch only on gate-computed bits. The
`check_log` and `counters` dictionaries are written as observations and are never read
back by any decision.

## Soundness finding (H_init precondition)
- **What happened.** In the first S2_p32 run at n = 4, the seeded `p0` list (drawn
  independently, with replacement) held 7 distinct points among 8.
- **Consequence.**
  - After 8 refinements all 16 point lanes were active, but they covered only 15 distinct
    assignments.
  - The count test `all(pact)` therefore declared complete observation, and the machine
    made 115 complete-observation merges.
  - 2 circuit pairs were merged unsoundly. The independent audit caught them
    (`output_class_function_correct` 203/208).
- **Mathematics.**
  - `count_complete_needs_distinct` (Lean): a full register with a duplicated point does
    not certify equivalence.
  - `cex_fresh` (Lean): refinement points can never duplicate an active point.
  - So pairwise-distinct seeded points are exactly the missing precondition.
- **Fix.**
  - The constructor enforces the precondition.
  - The experiment driver de-duplicates seeds, keeping their order.
  - The audit checks `active_points_distinct` on every final state.
- **Record.** The superseded results are kept in `results/superseded/` and
  `logs/superseded/`.

## Causal controls (`results/controls.json`, n = 4 unless stated)
1. **Observation does not interfere.** Copying the full state after every one of 628
   ticks leaves the state-hash trace unchanged.
2. **The environment is causal.** A different circuit stream changes the trace from the
   first tick.
3. **Checkpoint restore.** Restoring at tick 74 and continuing for 555 ticks reproduces the
   uninterrupted trace exactly.
4. **`sig_trust` (negative control).** Over 8 near-collision trials at n = 6 (`f` against
   `f ⊕ minterm`), signature trust merges unsoundly in 7 and selective in 0.
5. **`support_cut` (negative control).** One support variable of the check is dropped.
   - For `t = x₀x₁` against `g = x₀x₁ ∨ x₁x₃`: the intact check refutes (support 3,
     counterexample `0101`), while the cut check wrongly reports *equal* (support 2).
   - On the 208-circuit n = 6 workload, the cut caused **0** errors. Which mechanism
     protected each affected check was not isolated. The control shows the wire is
     load-bearing on a targeted instance, not on that workload.

## What this does not establish
- The circuits, and their order, are chosen by the experimenter. EDI06S does not generate
  its own tasks.
- Noninterference is shown at the Python interface of a NumPy simulation. It is not shown
  for a physically separate host.
