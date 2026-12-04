# Universal qualification matrix (Directive 06 §19)

Each cell is backed by an artifact, or marked *unassessed* or *not entered*. The UNI01-ANLU column was entered by its investigator on 2026-12-04, at A10 boundaries G-L b12 and controls b9.

The owner's comparative capability table, in the Directive 06 message, is **not** copied here: its NEON and GLM cells await their investigators' artifact-backed entries.

| ID | Capability | UNI01-ANLU (Claude) | Evidence / gap | Other lineages |
|---|---|---|---|---|
| Q00 | Reproducible initialization, transactional state | **Qualified** | `state_io` digests; parent digest asserted every boundary; A10 init checks bitwise; transactional rollback used (A10.3) | not entered |
| Q01 | Native autoregressive generation | **In training** | Free-running greedy from `<s>`; `</s>` rate 0.97; repetition 0.12–0.14 (gate ≤ 0.05) | not entered |
| Q02 | Elementary mathematical execution | Not in this lineage | UNI01 Q-series (`research/uni01/q0–q3`) concerns NGD/EDI consolidation; not re-qualified here | not entered |
| Q03 | Lexical and conceptual representation | **Partial** | ANLU-A9-1: G2a 0.92; unseen-definition MRR 0.039 | not entered |
| Q04 | Contextual semantic discrimination | **Not established** | ANLU-A9-2 (falsified mechanism); ANLU-S-1 (information weak); ANLU-A10-4 (instrument caveat) | not entered |
| Q05 | Entity and variable binding | Unassessed | — | not entered |
| Q06 | Directed computational accessibility | **Partial** | Trunk knowledge is causal for retrieval (A9-1). Decoder: a focus-only activation patch changes 90% of outputs, but content transfer is ~2–6% (A10.2); D-attn (directed transport) under test | not entered |
| Q07 | Compositional computational execution | Not established | G4 compositions: head hit 0.02–0.05 | not entered |
| Q08 | Concept-grounded language generation | **In training** | A10 G2 top-10 0.02–0.04 (gate 0.60); matched controls running | not entered |
| Q09 | Conversational grounding and memory | Unassessed | two-turn dialogue planned for the A10.x curriculum | not entered |
| Q10 | Structural generalization | Not established | G5 yes/no at chance; G2u ≈ 0 | not entered |
| Q11 | Extrapolation | Unassessed | — | not entered |
| Q12 | Acquisition of unfamiliar concepts | Not established | G2u (held-out definitions) ≈ 0 | not entered |
| Q13 | Autonomous intermediate representation discovery | Unassessed | — | not entered |
| Q14 | Reusable procedure discovery | Unassessed | — | not entered |
| Q15 | Cumulative preservation | **Partial** | C/D/G panel G 197–200 and incumbent 1.000 under protection and replay; semantic erosion without its curriculum (A10-2) | not entered |
| Q16 | Modular architectural development | **Qualified (insertion)** | Function-preserving insertion of heads (A9) and decoder (A10), bitwise; post-training compatibility partial (A10-2) | not entered |
| Q17 | Transferable developmental judgment | Unassessed | — | not entered |
| Q18 | Endogenous observation and verification | Unassessed | — | not entered |
| Q19 | Autonomous intellectual development | Unassessed | — | not entered |

**Most consequential bottleneck for UNI01-ANLU: Q06/Q08 accessibility.** The decoder demonstrably reads the trunk's concept state (activation patching), yet emits frame words rather than concept content. Under the Directive 06 §11 diagnosis list, this is computational inaccessibility or optimization, not missing knowledge: the trunk retrieves definitions at 0.92. The A10 arms are the registered test, and they separate the candidate causes:

**Update (2026-12-04, A10.4 D1; ledger ANLU-A10-5).** The diagnosis is revised.
- **Access is not the bottleneck** for trained concepts: a decoder trained in isolation reaches top-1 0.875 from the educated trunk, against 0.109 from the untaught trunk.
- **The binding constraint is exposure dose.** About 2.8 define exposures per word at the stall; at matched dose, K = 1024 agrees with K = 128.
- **The stall criterion was insensitive.**

Contextual-sense accessibility (ANLU-S-2) remains open as the Q06 bottleneck for **unseen-context** generalization.

**Update (2026-12-04, A10.5; ledger ANLU-A10-6).** The bottleneck is now **ANLU-S-2, contextual-sense accessibility (Q06)**.
- **What is no longer binding.** At Hd 128, trained-concept generation works at a low level: G-L reaches G2 MRR 0.050, with causal tests confirming that the decoder consumes c. Decoder capacity is no longer binding.
- **What still fails.**
  - Unseen definitions (G2u) stay below the word-alone baseline in every arm.
  - Contextual sense (G3) never exceeds the no-access floor.
  - The trunk holds sense information (S-1) that neither readout nor decoder uses.
- **Next intervention:** the S-2 routing study.
- conditioning (G-L vs D-attn);
- trunk plasticity (G-L vs G-frozen);
- access at all (vs G-noacc).
