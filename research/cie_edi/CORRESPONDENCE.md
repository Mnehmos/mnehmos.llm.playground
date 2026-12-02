# Implementation correspondence audit — EDI01–04

Audited against the Python sources in `handoff/EDI0{1..4}/` (extracted from the original
archives; SHA-256 manifest `handoff/SHA256SUMS`, all 29 entries OK). All four checkpoints
were replayed from fresh extractions of the original zips, and the replays reproduced their
`results.json`/`transfer.json` byte-identically (see `REGRESSION.md`).

Levels of correspondence used below:
- **Refinement (F):** the Lean definition is proved equal to the gate construction, or
  mirrors it operation by operation.
- **Model:** the Lean definition is a mathematical abstraction of the Python state. Agreement
  is argued here, not proved.
- **Certificate (K):** the recorded output is checked in Lean.
- **Empirical:** only the Python assertions support it.

## Shared gate substrate (`Gates`, identical in EDI02/run.py and EDI04/gates.py)

| Python | Lean | Level |
|---|---|---|
| `N(a,b) = (2-a-b>0)` | `neuron (-1) (-1) 2`, `neuron_realizes_nand` | F |
| `NOT/AND/OR` as NAND compositions | `Expr.not/and/or` simp lemmas | F |
| `XOR` = 4 NANDs | `xor_four_nand` | F |
| `mux(s,a,b)` | `mux_nand` | F |
| `less` (MSB-first, lt/eq scan) | `lessAux`, `lessAux_correct` | F |
| `any` (pairwise OR, odd lengths padded with 0) | `anyMatch` (list `any`) | Model: padding with 0 is OR-neutral |
| `eq = NOT(any(XOR))` | `==` on lane lists | Model |
| `first` (Hillis–Steele prefix OR → one-hot) | `firstFree` | **Empirical** at gate level |

## EDI01 — neural development (quotient enumeration)

- **Neural part:** NAND execution on lane vectors and the equality check. The equality uses
  pairwise OR reduction with no padding, so it is only safe for power-of-two lane counts.
  That always holds here (`2^n`). Other counts behave unpredictably: 3 lanes happens to
  work through NumPy broadcasting, while 5 lanes raises a shape error.
- **Host part:** enumeration order, the `seen` index of exact semantic vectors, program
  storage, and retention. The results file states this (`limitations`).
- **Lean:**
  - `cands`/`rawLayers` (O5) model the enumeration order: size-`d` candidates are
    `nand a b` for `a ∈ layer i`, `b ∈ layer d−1−i`.
  - `processCands`/`qrun` (O3) model "skip if key seen".
  - **Certificates** `edi01_quotient_n2/n3` reproduce the recorded layer sizes and unique
    counts exactly.
- **Transfer (`transfer.py`):**
  - The rule extraction (keep witnesses with `size(lhs) > size(rhs)`) is a *supplied*
    algorithm.
  - The rules themselves are *discovered* collisions.
  - The rule encoding is: `0,1` formal variables, `2,3` constants, pairs = NAND.
  - Lean `tryRules`/`rewriteF` mirror `match`/`subst`/`rewrite`, with one deliberate
    divergence. Python refuses a rule whose RHS has a variable unbound by the match. Lean
    instead substitutes the variable itself. That is still sound, because the identity is
    universal (`identity_subst`). None of the 19 recorded rules has an unbound RHS variable.
  - **Certificates:**
    - `edi01_rules_sound`: all 19 rules are valid and reducing.
    - `edi01_transfer_sound`: rewriting is sound for every expression of any width. This
      replaces the 1000-sample test with a theorem.

## EDI02 — recurrent semantic memory (bank)

- `Bank.step(s,c,p)`:
  - `match = v ∧ eq(key, s)`
  - `better = match ∧ less(c, cost)`
  - `new = ¬any(match)`
  - `free = first(¬v)`
  - `write = better ∨ (new ∧ free)`
  - All slots are updated in parallel from the old state.
- Lean `bankStep` = `mapIdx (writeAt …)` with exactly this `writeAt`. This is a refinement
  modulo `first ↦ firstFree`.
- **Proved:**
  - rejected-state equality (`bank_rejected`)
  - frame (`bank_frame`)
  - the exact finite-map case split (`bank_step_cases`)
  - key-uniqueness preservation (`bank_uniq_preserved`)
  - comparator correctness (`lessAux_correct`)
- **Host interface:**
  - The host supplies the candidate key `s`, cost `c`, program id `p`, and the clock.
  - In the "native NAND execution" section, the host also enumerates the candidates (it
    composes `g.N(a,z)` from host-held layers).
  - The accept/replace/full decisions are gate-computed from (state, input).
  - So EDI02 is closed *for decisions* with the candidate stream as explicit environment
    (O17 `noninterference` with `E` = candidate), and *not closed* for candidate
    generation.

## EDI03 — endogenous construction (semantic-address memory)

- **State:**
  - `v[cap]`, `c[cap][8]`, `a[cap][w]`, `b[cap][w]`, `leaf[cap]`, `pc[w]`, `changed`,
    `halt`, where `w = 2^n` and `cap = 2^w`.
  - The address of an entry *is* its truth table: MSB-first bits of the lane vector, with
    `x₀ = 0011` = 3 and `x₁ = 0101` = 5 for n = 2.
- **Tick at `pc`:** for every `j`:
  - target `s_j = NAND(pc, j)` bitwise (Lean `opN cap x y = (cap−1) xor (x and y)`)
  - candidate cost `c[pc] + c[j] + 1` via two ripple adds with carry-out flags
  - the candidate is valid iff `v[pc] ∧ v[j] ∧ ¬overflow`
  - per-target tournament (ties → lower `j`)
  - write iff `¬halt ∧ match ∧ (¬v ∨ cc < c)`
  - all writes in parallel
  - `pc++`; on wrap, `halt |= ¬changed`
- **Lean:**
  - `cand`/`best`/`writeBit`/`step3` (O8). `cand` requires `v pc ∧ v j ∧ op pc j = k ∧
    c pc + c j + 1 < B` with `B = 256`, matching the two overflow flags.
  - `tournament_eq_argmin` proves the tournament equals the left-biased argmin used by
    `best`.
  - `step3_is_Step` connects it to the O7 invariants.
- **Modelled, not refined at gate level:**
  - the ripple-carry adder (as `+` with a `< 256` guard)
  - the address-equality decoder (as `op pc j = k`)
  - `changed`/`halt` (as `sweep`/`rounds`: one round = `cap` ticks, and the round's
    changed flag = `sweep.2`)
  - the `¬halt` write gate, which is absorbed by stopping at the first no-change round
- `edi03_nochange_round_optimal` covers **every** no-change round, so it applies to the
  round where Python halts.
- **Certificates:**
  - `edi03_n1_optimal`, `edi03_n2_optimal` check the *recorded* halted states directly.
    The recorded tables are closed, witness-sound (their own `a`/`b` pointers) and therefore
    exactly Bellman-optimal. This needs no trust in the Python `reference`.
  - `edi03_n2_xor_tree_five`: XOR/XNOR tree cost 5. O14 gives a 4-gate DAG.
- **Host interface:**
  - The host initializes the leaves, clocks, and reads `halt`.
  - `edi03_noninterference`: the tick reads no host decision.
  - The `steps < 1000` guard in `main` is a host-side watchdog. The proved ranking bound
    (`cap·B` rounds = `cap²·B` ticks) is larger than 1000 for n = 2, so the bound does
    **not** justify the watchdog. The recorded runs halted after 2 rounds (8 and 32
    ticks), and `edi03_n2_optimal` certifies the table they halted with.

## EDI04 — neural controller edit

- **Modules:**
  - Each module is 8 NAND gates over wires `0,1` (inputs), `2` (0), `3` (1).
  - Gate `i` is wire `4+i`.
  - Random prefix gates read `rng.integers(4+i)`, so there are no forward references.
  - Gates 4..7 are `(3+i, 3+i)`: two double negations of wire 7.
  - The initial output is wire 11.
- **Machine:**
  - `choose = ¬done₁ ∧ (done₀ ∨ out₀ < out₁)`. Lean `chooseOne` is identical.
  - Target `= read(v, old)` over 4 lanes.
  - `valid = eq(v, target) ∧ keys < old`.
  - `pick = first(valid)`.
  - Commit on `found`, else set `done`.
  - Lean `firstEq`/`edit`/`tick` mirror this, with `findFrom` as the left-to-right first
    (`firstEq_spec`).
- **Neural read:**
  - `read(values, addr)` sums over the *existing* wires only, so a forward reference reads
    0.
  - Lean `wires` uses `getD … false` and `forward_reference_reads_zero` exhibits the
    hazard. The recorded programs are well formed (`edi04_trials_correct`).
- **Certificates:** `edi04_trials_correct` covers all 120 trials × 2 modules.
  - The commit equals the recorded output.
  - It is the earliest 4-lane-equivalent wire.
  - The second transaction rejects. This is the trace pattern `(1,1,0,0)` in every trial,
    explained by `edit_idempotent`.
  - The live NAND cone strictly decreases in every recorded trial. This is not a theorem
    for general modules (`address_proxy_counterexample`).
- **The 32 random caller contexts per trial:** `local_certificate_global` proves the
  replacement sound in *every* caller, so these tests are subsumed.
- **Scope:** EDI04 edits output references of synthetic predicates. It does not edit the
  optimizer/editor logic itself, and nothing here concerns recursive self-improvement.

## Summary of correspondence gaps (honest list)
1. Gate-level `first` (EDI02/EDI04): empirical.
2. EDI03 ripple adder, equality decoder, `changed`/`halt` latches: modelled arithmetically.
3. NumPy broadcasting semantics in general: not formalized. Each construction used is
   transcribed by hand.
4. EDI01 host-side enumeration is outside the neural machine by design (stated in its own
   results).
