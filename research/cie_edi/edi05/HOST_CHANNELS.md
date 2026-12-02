# EDI05 host channels and causal influence

`machine.py` exposes exactly four ways for the host to interact with the machine. Nothing
else in the harness touches machine state. The machine's only transition is
`EDI05.tick(self, env=None)`.

| Channel | Interface | Information that crosses | Causal influence on the trace | Endogenous? |
|---|---|---|---|---|
| **H_init** | `EDI05(n, cap, cb, modules, k)`; `init_leaves()` | Configuration constants: widths and capacities. The n+2 leaf lane vectors (`x_i`, 0, 1) at cost 0, written once. | Determines the initial state. | No, by design. This is initialization. |
| **H_clock** | calling `tick` | 1 bit per transition ("advance"). | Determines how many transitions happen. It cannot select which datapath runs. | No, by design. These are the execution resources. |
| **H_env** | `tick(('load', prog, out))` | One module program: K·2·WB + WB = **68 bits** for K=8. | Causal (positive control below). The machine decides where the program goes, whether it is valid, and when and how it is edited. | Environmental input. |
| **H_env** | `tick(('txn', s, c, p))` | One bank transaction: W + 8 + 16 bits. | Causal. Used **only** to replay the EDI02 regression stream. Construction never uses it. | Environmental input. |
| **H_obs** | `observe()`, `state_hash()`, `halted()`, per-tick return dict | Read-only copies of state and decision bits. | **None** (control below). | n/a, observation only |

## Decisions taken inside the machine
Every decision below is computed by NAND gates from (state, env packet):
- **Action selection** among load / txn / construct / edit / idle.
- **Construction pair sweep:** the `(i, j)` registers, the end-of-round test, and the closure latch.
- **Candidate validity:** whether both operands are valid and there is no adder carry.
- **Memory decisions:** match, strictly better, new, the first free slot, write, and full.
- **Module placement:** the first free module slot. Loads are refused when program memory is full.
- **Load validity:** the forward-reference and output-range checks, which set the fault flag.
- **Module scheduling:** a tournament that picks the largest measured live cost, ties going to the lowest index.
- **Edit certificate:** 4-lane equality.
- **Edit cost:** a live-cone reachability sweep plus popcount.
- **Edit choice and outcome:** an argmin tournament, then commit or rollback, then setting `done`.
- **Knowledge lookup:** an associative match of a finished module's function against the store.

Python `if` statements in `tick` branch only on the gate-computed action bits. This is
clock gating, so that only the chosen datapath's activations are counted. They never
branch on host data, and `env` is examined only to raise the two packet-type bits.

## Causal controls (`results/controls.json`)
1. **Observation does not interfere.**
   - Run A observes nothing. Run B copies the full state after every one of 489 ticks
     (590,712 bits read).
   - The per-tick state-hash traces are identical.
2. **The environment is a genuine causal channel.** Replacing the module stream changes the
   trace from tick 0. The channel is real and is accounted for as input.
3. **Positive control for host decisions.**
   - The `HostDecidedEDI05` variant, used only as a control, accepts a host-supplied
     module choice, as EDI01's host scheduling did.
   - Two different host choice streams produce different traces, so the test detects a
     host decision channel when one exists.
   - EDI05's `tick` has no such parameter.
4. **Checkpoint restoration.** After saving at tick 200 and restoring into a fresh machine,
   every subsequent state hash is identical to the uninterrupted run's.
5. **Capacity refusal.** With 2 module slots, the third load is refused (`load_rejected = 1`)
   instead of overwriting.

## What this does not establish
- **Simulation runtime:** the gate datapaths run in NumPy. The noninterference shown is for
  the Python-level interface. A physically separate host was not tested.
- **Information content of the environment:** the content of `env` (which programs arrive,
  and in which order) is chosen by the experimenter. EDI05 does not generate its own
  editing tasks. This remains an external dependency (see `CAPABILITY_LEDGER.md`).
