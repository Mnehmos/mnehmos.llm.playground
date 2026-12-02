# EDI06 host channels and causal influence

EDI06 keeps the EDI05 interface unchanged (`../edi05/HOST_CHANNELS.md`). The machine's only
transition is `EDI06.tick(self, env=None)`. It has no host-decision argument.

| Channel | Interface | What crosses | Change from EDI05 |
|---|---|---|---|
| **H_init** | `EDI06(n, cap, cb, modules, k, layered, sketch)`; `init_leaves()` | Configuration constants; the n+2 leaf lane vectors | `layered` and `sketch` are architecture switches, used **only** for matched controls. The empty initial sketch mask is a constant. |
| **H_init (migration)** | `results/main.json` → `migration` | The 488 module records of the persisted EDI05 machine are copied into program memory before the first tick. | New. This is initialization from a previous checkpoint, not a decision. The copy is verified equal to the EDI05 sources. |
| **H_clock** | calling `tick` | 1 bit per transition | — |
| **H_env** | `tick(('load', prog, out))` | One module program (68 bits) | The load datapath also records the original program in `prog0`. |
| **H_env** | `tick(('txn', s, c, p))` | One bank transaction | Used only for the EDI02 regression. |
| **H_obs** | `observe()`, `state_hash()`, `halted()`, the per-tick result dict | Read-only copies | — |

## New decisions taken inside the machine
- **Admission level:** the `lvl` register. A candidate is admitted only when its cost
  equals `lvl`.
- **Level start and row start:** gate searches find the first row and the first column
  that can reach `lvl`.
- **Row end and level end:** these are gate comparisons. Closure happens when the store
  is full, when `lvl > 2·top + 1`, or when the level adder overflows.
- **Sketch matching:**
  - the compare is restricted to the masked lanes;
  - a full-lane certificate runs on each sketch-matched slot;
  - a failed certificate (a collision) adds the first separating unmasked lane to the
    mask.
- **Witness-DAG update:** `reach[w] = reach[a] OR reach[b] OR {w}`, and
  `dag[w] = popcount(reach[w] AND NOT leaf)`.
- **Reorganization:**
  - the scheduler orders actions env > construct > edit > reorg, and picks the module with
    the largest live cost;
  - the store lookup is certified;
  - the witness circuit is compiled (prefix ranks, then a slot→wire map, then gate
    selection);
  - load validity, the 4-lane certificate and a strictly smaller live cost are checked;
  - the result is commit or rollback.

Python `if` statements in `tick` branch only on gate-computed bits (clock gating). Two
datapaths are also restricted by persistent or computed state:
- lane gating by the mask register;
- certification only on slots whose sketch matched.

That is internal gating. Host data never decides it.

## Causal controls (`results/controls.json`, n = 2)
1. **Observation does not interfere.** Copying the full state after each of 193 ticks
   (2,079,189 bits observed) leaves the state-hash trace unchanged.
2. **The environment is causal.** A different module stream changes the trace from
   tick 147. That is the first tick after construction, when loading begins.
3. **Checkpoint restoration.** Restoring at tick 60 (mid-construction) and continuing
   reproduces the uninterrupted trace exactly.
4. **Certificate blocks a corrupted witness.**
   - This is a labelled adversarial intervention. After construction, one stored witness
     pointer is redirected to another valid leaf, which makes it unsound.
   - With the certificate active, the reorganization is refused and the module keeps its
     function.
   - With the certificate wire cut (the `cert_cut` negative control), the machine commits a
     program that computes the wrong function.
   - So the certificate, not the compiler, authorizes the change.

The EDI05 positive control for host decisions (`HostDecidedEDI05`) shows that the trace
comparison would detect a host decision channel. EDI06 adds none.

## What this does not establish
- The content and order of `env` are chosen by the experimenter. EDI06 does not generate
  its own tasks.
- Noninterference is shown at the Python interface of a NumPy simulation. It is not shown
  for a physically separate host.
