# CIE-EDI08 — developmental judgment, consequential knowledge and economic investigation

Stacked on EDI07 (`../edi07/`, pinned `research/cie-edi07` = 334a6bc), which is stacked
on EDI06S (de41eea). The same persistent machine is extended; no new canonical computer.
Autonomous recursive self-improvement remains excluded.

All numbers below are recomputed by `report08.py` from `results/*.json` into
`results/summary.json` and **`results/TABLES.md`** (every table in full, with seed ranges).

## Result in brief (KISS)

1. **Trust boundary closed.** A receiving machine now certifies incoming knowledge itself
   (structure + `2^k`-lane semantics, through gates) before any rule may justify a merge.
   - Corrupted memories (semantic, structural, both) are quarantined: 0 pair errors and
     0 unsound pairs in every `full` / `incremental` / `lazy` run. Under `trusted`
     admission, the same single corruption gives 69 pair errors / 11 unsound pairs (n = 6)
     and 45 / 5 (n = 8).
   - Cost: +2.6 M activations for 59 rules (≈ 0.02% of a phase).
   - Kernel certificate **C8**: every receiver verdict equals the Lean kernel's verdict,
     in both directions (`E08_Certificates.lean`).
2. **The mechanism that pays: dependency-local refinement.** A refuted check's own
   scratch values at the counterexample are written as the new observation lane **only
   for the refuted pair's cone**; other lanes are completed lazily, on demand.
   - Decisions are **identical** to the eager machine in every run (outcome traces
     equal), explained by `magree_total_iff` / `local_refine_separates` (Lean).
   - Activations relative to eager: **0.83 (n = 6, phase A), 0.60–0.63 (n = 8),
     0.40–0.46 (n = 10)**. The refinement region falls from 70–74% of all activations
     (n = 10) to 0.7–1.0%.
   - Negative: at n = 6 phase B, where only ~2 points are added, laziness costs more than
     it saves in one of three seeds (ratio 1.155). Break-even is explained below.
3. **Equality lemmas cannot pay here, and now we know why.** The shadow-check ceiling
   (every replaced check saved, attempts free) is **8–10% (n = 6), 3–5.5% (n = 8),
   2.7–2.9% (n = 10)** of the exact base, and it *shrinks* as n grows. Real lemma use
   costs +10–21%. No judgment policy beats lemmas-off (B0) on any family at n = 8 or
   n = 10 (mean over seeds). This covers programmed, learned and hybrid policies, with or
   without acquisition judgment. The best come within 0.2–2.1% on held families.
4. **Judgment does something, but not enough.**
   - Every judged policy beats always-attempt (B1) everywhere.
   - The hybrid (B6) also beats rate-matched random (B2) in 7 of 8 (n, family) cells.
   - Where lemmas apply (Fnear), the best policy is **trained**: per-bucket experience
     plus acquisition judgment (B5A), at 1.021 (n = 8) and 1.011 (n = 10).
   - Where hardly any lemma applies (Frand, Fvar), the offline-calibrated fixed threshold
     (B3) is cheapest; it almost never attempts.
   - No judged policy beats all fixed controls everywhere (criterion 8).
   - Genuine developmental history has the lowest mean cost on Fnear (3 seeds), but loses
     there in one seed. It loses on Fvar and Frand in every seed.
5. **Constants (P7.2) fixed; reclamation sound; knowledge concentrated.** Constant-aware
   patterns remove every constant-frontier `instance_only` failure; 33–44% of learned
   rules are never used and the top 10% carry 60–68% of uses; a 16-rule memory is cheaper
   than a 64-rule one.

Qualification (§14), each criterion separately: **met** — 1 native semantic correctness,
2 historical preservation, 3 endogenous validation integrity, 6 reduced dominant
refinement expenditure. **Not met** — 4 held-family transfer (sound but not useful), 5
positive net savings (met at n ≥ 8 in every seed, not at n = 6 phase B), 7 economically
justified acquisition, 8 judgment better than fixed controls, 9 genuine history benefit,
10 native execution boundary. Details in §9.

## 1. What was built (`edi08.py`, `class EDI08(EDI07)`)

| Mechanism | Origin | Where | Lean |
|---|---|---|---|
| **Transactional admission** — staged slot; gate-level structural test (`k ≤ KV`, references to variables `< k` / earlier nodes / constant refs, contiguous prefix, internal LHS root, RHS root node/variable/constant); semantic test (`_formal_equal`, all `2^k` lanes); quarantine bit `r_q`; modes `trusted` (control) / `full` / `incremental` (certificate reuse first, bit-identical certified rule) / `lazy` (semantics at first match) | programmed | `admit_rules`, `_struct_ok`, `_sem_ok` | `admit_sound`, `admit_reuse`, `lazy_sound`; K C8.1 |
| **Partial signatures** — lane validity bits `n_sval`; masked candidate test | programmed | `_masked_candidates` | `masked_complete`, `new_class_sound` |
| **Dependency-local refinement** — new lane written for the refuted check's cone only, from the check's scratch values at the counterexample (no re-simulation) | programmed | `_check`, `_refine` | `local_refine_separates`, `sigok_update` |
| **Exact lane completion** — before comparison, missing lanes of the pending node and of each candidate (id order) completed by cone-local evaluation with memo write-back | programmed | `_observe_stage`, `_lane_eval` | `magree_total_iff`, `sigok_nand` |
| **Judgment over use** — `always` (B1), in-machine LFSR `random` (B2), `fixed` support threshold (B3), programmed log-domain cost model (B4), per-support-bucket experience registers `j_*` (B5), B4 + learned per-rule exclusion (B6) | programmed (B4); **trained on own experience** (B5 registers; B6 per-rule `r_att/r_hit`) | `_judge`, `_judge_model`, `_judge_update`, `_check_stat` | `attempt_pays_iff`, `log_compare_sound` (hypothesis not met, see LEAN_HANDOFF) |
| **Judgment over acquisition** (`judge_learn`) — the same model decides whether to learn from a check-proved merge | programmed (B4A) / trained (B5A, B6A) | `_learn_gated` | `attempt_pays_iff` |
| **Failure certificates** — negative cache keyed by immutable node ids (ring buffer) | programmed | `_learn_gated` | `analysis_append_stable` |
| **Constant-aware abstraction** — frontier constants become pattern constants `CREF0/1` | programmed | `_learn08`, `_match`, `_instantiate`, `_formal_equal` | `const_subst_fixed`, `const_rule_universal`; K C8.2 |
| **Reclamation** — least-used rule not referenced by any `learned_rule` justification | programmed | `_store_rule08`, `_reclaim_victim` | `rule_reclaim_preserves`, `reclaim_referenced_breaks` |
| **Diagnostics** — shadow checks (cost removed from accounting), decision / admission logs, B7 oracle | — | `_shadow_check`, `dec_log`, `admit_log` | — |

Nothing is trained by gradient. "Trained" above means: registers updated by the machine
from its own decisions' outcomes (counts), read back by its gate-level judgment.

## 2. Experiments (`run.py`)
- **Workloads.** `reference06s.workload(n, seed, 64, ...)`. Standard family as EDI07
  (phase A seed `6000+n+1000·s`, phase B `7000+n+1000·s`). Held families (judgment,
  history), never seen in phase A: **Fvar** (`bases=40, variants=5`: equivalent
  variants), **Fnear** (`near=60`: near-collisions), **Frand** (`randoms=200`).
- **Seeds.**
  - 0–2: lazy (n = 6, 8, 10), judgment (n = 8) and history (n = 8).
  - Seed 0 only: judgment at n = 10.
  - 0–1: acquisition (n = 6, 8).
- **Observation width.** Every experiment uses `pmax = 256` observation lanes, except
  judgment at n = 10.
  - At n = 10 the held families need more than 256 distinguishing points. The 256-lane
    run stopped with "observation point register full"
    (`logs/judge_10_0_p256_capacity.log`), which is a capacity limit, not a soundness
    failure.
  - n = 10 judgment therefore runs at `pmax = 1024 = 2^n`, which cannot overflow because
    every refutation adds a new point. It is tabulated as `n10_p1024`.
- **Independent verification.** `audit08` = EDI06S reference audit, with representative
  signatures checked on every *valid* lane and lane coverage reported; `_rule_tt08`
  re-evaluates every exported rule (constants included); C8 for admission verdicts and
  constant memories; the certificate generator independently re-checks well-formedness.
- **Matched budgets.** Every arm of a comparison has the same workload, node capacity,
  rule capacity and start state; held-family phases start from an identical carried
  knowledge state (`run.carry`: `r_*`, `j_*`, `nc_*` registers, fresh workspace).

## 3. Trust boundary (§3)
See TABLES "Admission". In every `full`, `incremental` and `lazy` run: 0 pair errors, 0
unsound pairs, every enabled certified rule independently valid; C8.1 proves the
receiver's verdicts agree with the kernel for all offered rules at n = 6 and n = 8.
- **Costs** (activations, n = 6, 59 rules): trusted 8.08 M; full 10.70 M; lazy 8.86 M
  (+0.4 M deferred certification during use); incremental 17.48 M with an empty receiver.
- **Certificate reuse** pays only with overlap: re-admitting a memory the receiver already
  certified costs 6.79 M incrementally (all 59 reused, nothing stored) against 10.70 M for
  full re-certification — and full re-admission stores redundant copies until the memory
  is full (5 duplicates, 54 dropped). With a receiver that learned on a *different*
  workload, only 8/59 (n = 6) and 3/43 (n = 8) are reusable and incremental costs more
  than full (the duplicate CAM costs more than a `2^k ≤ 64`-lane re-certification).
- **Lazy admission leaves unverified residents.** In the multi-corruption run one corrupt
  rule was never matched, so never certified: it stays resident (53 enabled vs 52) and
  can never justify a merge (`lazy_sound`). This is the designed semantics; it costs a
  slot.
- **Bug found and fixed:** the structural test rejected sound constant-RHS rules
  (`NAND(x, NAND(x,x)) = 1`) — a completeness bug. Fixed; regression
  `diagnostics/const_admission_probe.py`.
- MemOK is now discharged **endogenously** for `full` / `incremental` / `lazy`. C8 is an
  *external* scientific control on that endogenous verification, not part of it.

## 4. Cost geometry and the economic ceiling (Exp A)
TABLES "Region shares". On the eager machine refinement dominates and grows with n (34%
n = 6 A → 57% n = 8 → 70–74% n = 10). On the exact base **no region dominates**: write
8–26%, signature 11–23%, built-in rules 11–21%, observe 8–17%, check cone 8–16%,
completion 6–9%. The economic ceiling of each intervention class under perfect selection
is therefore bounded by a single region's share:
- **equality lemmas**: by `equality_lemmas_cannot_refute` they can only replace *equal*
  checks; the measured value of all replaced checks (shadow) is 8–10% / 3–5.5% / 2.7–2.9%
  of the exact base at n = 6 / 8 / 10 — before paying for index, match, instantiation,
  learning or judgment;
- **refinement** (before EDI08): up to 73% — the target Exp D took.
- **Accounting correction (v2).** EDI07 and early EDI08 runs charged two cone markings to
  `check_cone`: learning's dependency analysis and EDI06S's best-member update.
  - v2 charges them to `learn_cone` and `best_cone`. Totals were never affected.
  - Every v1 result file was rerun under v2; the originals are kept in
    `results/accounting_v1/`.
  - `diagnostics/accounting_v2_compare.py` (`logs/accounting_v2_compare.txt`) checks all
    120 phases. Totals, every other region, counters, audits and decisions are identical,
    and `check_cone(v1) = check_cone + learn_cone + best_cone (v2)` exactly. The reruns
    are therefore also a determinism check.
  - EDI07's `learn` region was therefore an under-statement, as its README already warned
    for host bookkeeping.

## 5. Dependency-local refinement and distinction knowledge (Exp C, D)
**Mathematics.** A refuted check produces a *distinction certificate*: a point where the
pair differs, and the values of their whole cone there. `local_refine_separates`: writing
that lane only for the cone permanently separates the pair; `masked_complete`: no true
equivalent is lost by invalid lanes; `magree_total_iff`: completing the two compared
signatures reproduces the eager decision. Inequality is not substitution-stable
(`ineq_not_stable`); a reusable distinction needs a realizability precondition
(`cond_ineq_subst`) or a dependency argument (`dependency_certificate`).

**Implementation consequence.** The refuted pair never recurs as a candidate (the
separating lane is persistent), so refutation knowledge needs no separate memory: *the
lane is the distinction certificate*. Its cost is now proportional to the refuted cone,
not to the node table.

**Measured** (TABLES "Dependency-local refinement"): exact/eager 0.83 (n = 6 A), 1.03
(n = 6 B, one seed 1.155), 0.60 / 0.63 (n = 8), 0.45 / 0.42 (n = 10; range 0.40–0.46); retain variants
alike. Valid-lane coverage 64–83%.

**Break-even (negative result at n = 6 phase B).** Laziness adds a per-ingestion tax
(masked comparison, validity reads, completion: ≈ +2.1 G at n = 6 s2 phase B) and saves
work proportional to points added × table size. Phase B at n = 6 adds ~2 points (eager
refinement costs only 0.75 G there), so the tax wins. At n ≥ 8 refinement is frequent and
expensive, and laziness wins in every seed and phase.

## 6. Judgment (Exp B) and history (Exp I)
TABLES "Judgment" gives ratios to B0: mean [min, max] over 3 seeds at n = 8, and one seed at
n = 10 with `pmax = 1024`.
- **B1 (always):** +10–19% (n = 8), +5–11% (n = 10).
- **B4 (cost model) and B6 (hybrid):** +1.3–5.6% on held families.
  - B6 is never worse than B4 and beats B2 in 7 of 8 cells (not n = 10 Fvar).
  - B4 is not reliably better than B2: it is equal or worse on Fnear (both n) and on
    n = 10 Fvar.
- **B5 (learned, per-bucket experience):** +2.5–12.6%.
  - With acquisition judgment (B5A) it is the best policy on Fnear: 1.021 [1.019, 1.023]
    at n = 8 and 1.011 at n = 10.
  - It is the only policy that beats all three fixed controls in half the cells.
- **Acquisition judgment and the cost model (B4A, B6A).** It makes them over-attempt on
  Fnear at n = 8, because a smaller memory looks cheaper to search.
- **B3 (offline-calibrated threshold).**
  - It is calibrated on a separate seed; the threshold is 8 at n = 8 and 10 at n = 10.
  - It almost never attempts on Fvar and Frand: +0.2–0.9% there, except n = 8 Fvar
    seed 2 at +6.6%.
  - Its whole overhead is learning: with 0 attempts, every shared region is identical to
    B0, and the excess is `learn_cone` plus bookkeeping. Acquisition is not governed by
    use-judgment.
- **B7 oracle (diagnostic).**
  - It makes optimal attempt/skip choices on B1's own trajectory, with B1's acquisition
    fixed.
  - It is still above B0 except once (n = 8 Fvar, min 0.996).
  - It is not a global bound: B5A beats it on Fnear (n = 8 and n = 10) because it changes
    acquisition.
- **History** (TABLES "Developmental history", n = 8, 3 seeds).
  - Genuine `j_*` statistics are compared with fresh, shuffled, frequency-matched,
    association-free, best-fixed and always arms. Every arm has the same endogenously
    admitted rule memory.
  - Genuine history has the lowest mean on Fnear (23.46 G vs 23.73 G fresh), but loses
    to association-free in seed 2.
  - It loses on Fvar and Frand in every seed. Experience mostly makes the machine attempt
    more.
  - The claim "history helps" is **rejected** as a general claim.

## 7. Acquisition, knowledge geometry, constants (Exp E, F, G)
TABLES "Acquisition", "Knowledge geometry".
- Negative cache: sound (append-only ids), removes repeat abstraction failures; ≈ 0
  activation effect.
- Learn gate (support ≥ 4): fewer, larger rules; cheaper than L but above S2_exact.
- Constant patterns: `instance_only` 6 → 0 (n = 6), 10 → 0 (n = 8); constant rules are
  universal (C8.2); cost neutral.
- Capacity 16 vs 64: cheaper; reclamation at capacity 16 learns 215–309 rules over time
  and costs more than not reclaiming. Knowledge is concentrated (top 10% ≈ 2/3 of uses;
  33–44% never used; few duplicates up to renaming/commutativity; 3–7 subsumed).

## 8. Native control (Exp H)
`HOST_CHANNELS.md`. Host loop scheduling, matcher recursion and rule-construction
bookkeeping remain Python on gate-read values; counted as `host_ops` at declared unit
cost, not converted to activations. Determinism is not native execution: criterion 10 is
not met.

## 9. Qualification (§14)
`results/TABLES.md` "Qualification criteria" (generated; evidence strings included).

## 10. Reproduction
```bash
cd research/cie_edi/edi08
python3 -I run.py regress
python3 -I run.py admit
for n in 6 8 10; do for s in 0 1 2; do python3 -I run.py lazy $n $s; done; done
for s in 0 1 2; do python3 -I run.py judge 8 $s; python3 -I run.py judgeacq 8 $s; python3 -I run.py history 8 $s; done
python3 -I run.py judge 10 0 1024; python3 -I run.py judgeacq 10 0 1024    # pmax = 1024 (see §2)
for n in 6 8; do for s in 0 1; do python3 -I run.py acquire $n $s; done; done
python3 -I run.py knowledge
python3 -I diagnostics/const_admission_probe.py
python3 -I report08.py          # summary.json, TABLES.md, SHA256SUMS
cd ../lean && lake build && lake env lean EDI/Audit08.lean
python3 -I scripts/gen_edi08_certificates.py $(cat ../edi08/logs/gen08_args.txt)
lake build EDI08Cert && lake env lean EDI/Audit08Cert.lean
```
Wall clock (4 cores): lazy n = 10 ≈ 30 min per seed; judgment n = 8 ≈ 45 min per seed;
the full set ≈ 8 h. `sha256sum -c SHA256SUMS` checks every non-log file.

## 11. Limitations
- NumPy simulation of the gate machine under the simulator's cost model; no theorem about
  cost (P8.2).
- Host control outside the gates (criterion 10).
- Judgment constants `LM, LL, LR` derived once from EDI07 n = 6 measurements; B3's
  threshold and B2's rate are offline-matched constants.
- Capacity limits (not soundness failures):
  - `S2_retain` at n = 10 seed 0 exceeds the 1536-node table, so the retain variant has
    2 seeds at n = 10.
  - n = 10 judgment needs `pmax = 1024` (§2) and has one seed.
- The B7 oracle and the ceiling assume additive costs on a fixed trajectory.
