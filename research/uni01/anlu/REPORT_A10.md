# UNI01-ANLU Amendment 10: report (Hd 64 phase, A10.4 diagnosis, A10.5 at Hd 128)

**Status (2026-12-04).** The A10 phase is complete: all seven arms were stopped by the registered stall rule. The A10.4 diagnosis is complete. A10.5, the matched re-run at Hd 128, is complete (§5).

Registration: `REGISTRATION_A10.md` §1–§12. Supervision log: `SUPERVISION_A10.md`. Fixed developmental panel: `DEVELOPMENT_A10.md`. Collective records: `research/collective/LEDGER.md` (ANLU-A10-1 to A10-5, S-1, S-2).

## 1. What was built

The decoder D is the smallest autoregressive decoder that consumes the A9 educated trunk.
- **Structure.** A GRU, conditioned on c = [mean of trunk states; trunk state at the concept word].
- **Output.** Tied through the trunk's own lexical space, so it is open-vocabulary at 8.8k output parameters, against 371k for an untied output layer.
- **Generation.** Free-running greedy generation only: no templates and no answer prefixes.
- **Judging.** A learner-free TF-IDF judge.
- **Qualification.** G1–G7 with causal tests (substitution, focus-activation patching, c ablation, focus ablation) every 4th boundary.

**Complete parameter counts** (`results/a10/params.json`). The trunk has 142,336 parameters and the A9 learner 181,254.

| Decoder | Total | Recurrent | Conditioning (Wu-c + Wc0) | Output (tied) |
|---|---|---|---|---|
| Hd 64, c | 96,117 | 12,288 | 65,600 | 8,821 |
| Hd 64, attn | 128,885 | 12,288 | 65,600 (+32,768 attention) | 8,821 |
| Hd 64, prefix (no access) | 30,581 | 12,288 | – | 8,821 |
| **Hd 128, c (A10.5)** | **211,061** | 49,152 | 131,200 + 32,896 | 11,893 |
| Hd 256, c (A10.4c only) | ~514,700 | 196,608 | ~262,000 | 18,037 |

## 2. A10 phase (Hd 64): results at each arm's stop

| Arm | Stop | A9 G2a | G2 MRR | G2 top-10 | G2u MRR (word alone 0.017) | G3 | G5 bal. | Distinct-2 | Subst. follows |
|---|---|---|---|---|---|---|---|---|---|
| G-L | b14 | **0.920** | 0.014 | 0.030 | 0.011 | 0.230 | 0.505 | 0.063 | 0.147 |
| G-conv | b22 | 0.702 | 0.019 | 0.050 | 0.005 | 0.253 | 0.488 | 0.104 | 0.140 |
| G-frozen | b31 | 0.887 | 0.012 | 0.040 | 0.008 | 0.263 | 0.518 | 0.092 | 0.127 |
| G-orig | b22 | – | 0.001 | 0.000 | 0.001 | 0.220 | 0.487 | 0.012 | 0.017 |
| G-shuf | b10 | – (shuffled) | 0.003 | 0.007 | 0.001 | 0.028 | 0.499 | 0.040 | 0.050 |
| G-noacc | b14 | 0.887 | 0.001 | 0.000 | 0.003 | 0.275 | 0.528 | 0.032 | – |
| D-attn | b15 | 0.921 | 0.007 | 0.020 | 0.003 | 0.150 | 0.506 | 0.048 | 0.080 |

**No generative gate passed in any arm.**
- **G1:** end-of-sequence was reached, but outputs were repetitive (distinct-2 ≤ 0.10).
- **G2:** top-10 ≤ 0.05.
- **G2u:** below the word-alone baseline everywhere.
- **G5:** at chance.

What the phase did show:
- **Grammatical phrase formation without semantic understanding.** Answers are always well-formed: every G5 answer is "yes" or "no", and responses have frame structure ("X is a kind of Y"). Their content is not reliably about the concept. This is the distinction the owner asked us not to confuse, and the instruments kept it.
- **Concept access matters, but at tiny levels.** Only the educated-trunk arms with concept access retrieve trained concepts at all.
- **The decoder reads the concept state.** Patching the focus state changes the output 98–99% of the time, but it transfers content only 9–15% of the time.
- **G3 is reachable without trunk access** (G-noacc 0.275), so G3 is not, on its own, evidence of contextual sense use (ANLU-A10-4).
- **Generation without the semantic curriculum erodes semantic knowledge.** G-conv's A9 G2a fell 0.887 → 0.702, while G-L rose to 0.920 (ANLU-A10-2). The C/D/G preservation panel did not detect this.
- **The attention arm collapsed.** D-attn had an exploding gradient at b5 that damaged the trunk. The A10.3 clip and rollback fixed it (ANLU-A10-3).

## 3. Why the arms stalled: the A10.4 diagnosis

The registered composite (`gen_satisfaction`) was saturated by G1_eos (about 0.95) and by a chance-level G5. Training loss was still falling. Each define word had been seen only about 2.8 times. Following the directive ("do not default to more training or more parameters without diagnosis"), A10.4 registered diagnostic D1 before any change.
- **What D1 does.** It freezes the trunk, trains only the decoder on a fixed set of K define items, and measures whether the free-running definition retrieves the right concept.

| Conditioning source (Hd 64, 600 updates) | K = 128 | K = 1024 |
|---|---|---|
| G-L b14 (educated, c) | **0.875** | 0.029 |
| G-frozen b14 | 0.852 | 0.023 |
| D-attn b15 | 0.758 | 0.023 |
| G-shuf b10 (shuffled definitions) | 0.750 | 0.011 |
| G-noacc b14 (word tokens only) | 0.297 | 0.001 |
| G-orig b22 (untaught trunk) | 0.109 | 0.002 |

**Capacity curve (A10.4c).** Fresh decoders on the frozen G-L b14 trunk, K = 1024, N = 4800 (S_top1):

| Hd | 1200 | 2400 | 3600 | 4800 |
|---|---|---|---|---|
| 64 | 0.050 | 0.106 | 0.159 | 0.170 |
| 128 | 0.352 | 0.800 | 0.683 | **0.981** |
| 256 | 0.975 | 0.996 | 0.996 | 0.996 (two transient collapses: u 1500 → 0.32, u 4100 → 0.26, both recovered within 300 updates) |

The dose-matched Hd 64 run (inherited decoder) plateaued at 0.15.

**Conclusions** (registered readings, §11.1–§11.2):
1. **Access works.** A decoder can consume concept identity from any concept-trained trunk, about 8× more readily than from the untaught trunk and 3× more than from the word's tokens.
2. **Decodability does not certify correct content.** Shuffled-definition training is nearly as decodable. Correct content has to be shown on unseen generalization (G2u, G3).
3. **The A10 bottleneck was decoder capacity.** Hd 64 cannot hold about 1,000 definitions at any dose tested. The §5.0 pilot chose Hd 64 using a composite that was saturated at b4, and this diagnosis overrides that choice.
4. **Dose was a secondary limit, and the stall criterion was insensitive.** Both are corrected in A10.5: cyclic define coverage, and a stall signal built from G2 MRR, dev NLL and G2u perplexity.
5. **Optimization caveat.** At low loss, Hd 128 and Hd 256 show transient collapses with recovery (for example 0.988 → 0.322 → 0.995). A10.5 flags these boundaries in supervision.

## 4. Developmental record

The fixed 24-prompt panel (12 train, 12 unfamiliar) is regenerated at every results commit (`DEVELOPMENT_A10.md`).
- **The Hd 64 trajectory.** Empty outputs at b0. Frame babble by b1–b2 ("the kind of a part of a part of …"). Then stable frame-filled phrases with only occasional concept content.
- **Lexical emergence:** present, as content words from the right semantic field.
- **Grammatical emergence:** present, as consistent definitional and relational frames.
- **Conceptual emergence:** weak. The rare correct genus words appear only in educated-access arms.
- **Compositional emergence:** absent (G4 head top-10 ≤ 0.026).

## 5. A10.5: the matched re-run at Hd 128

Six arms were run from their registered A10 starts.
- **Decoder:** a fresh Hd 128 decoder (211,061 parameters).
- **Coverage and stopping:** cyclic define coverage, the corrected stall signal, and a length cap of 40 boundaries.
- **Stops:** G-shuf stopped by stall at b20. Every other arm reached the cap, with G-L still slowly improving.

| Arm | A9 G2a | G2 MRR (peak) | G2 top-10 | G2u MRR (word alone 0.017) | G3 | Subst. follows | Patch follows | Zero-c drop | Distinct-2 |
|---|---|---|---|---|---|---|---|---|---|
| G-L | **0.958** | **0.050** (0.052) | 0.083 | 0.010 | 0.285 | 0.25 | 0.18 | 0.048 | 0.164 |
| G-conv | 0.628 | 0.047 (0.054) | **0.117** | 0.010 | 0.318 | 0.26 | 0.17 | 0.045 | 0.188 |
| G-frozen | 0.887 | 0.023 (0.034) | 0.060 | 0.006 | 0.282 | 0.19 | 0.12 | 0.022 | 0.145 |
| G-noacc | 0.887 | 0.010 (0.015) | 0.020 | 0.005 | **0.333** | – | – | – | 0.184 |
| G-shuf | – | 0.005 (0.006) | 0.010 | 0.001 | 0.070 | 0.06 | 0.07 | 0.005 | 0.094 |
| G-orig | 0.001 | 0.001 (0.004) | 0.000 | 0.006 | 0.207 | 0.05 | 0.05 | 0.001 | 0.023 |

**Registered predictions (§12):**
- **P1 holds.** At b20 the educated arms beat G-noacc by 4.5× (G-L) and 3.46× (G-frozen), and G-orig by 25× and 19×.
- **P2 is refuted as stated, and was mis-specified.** G-shuf learns the shuffled definitions and is scored against the true dictionary (§264), so G2 cannot reward it. The registered ordering G-L ≫ G-shuf holds.
- **P3 holds.** Generation without the semantic curriculum erodes A9 G2a, 0.887 → 0.628, more than at Hd 64 (0.702). G-L rises to 0.958.
- **P4 holds.** Form saturates by b1–b4 in every arm (G5 well-formed 1.00), and G5 stays at chance throughout. Only the semantic gates discriminate arms.

**Readings.**
1. **Capacity and dose were real limits.** Against the Hd 64 run, G-L gains about 3.5× on G2 MRR (0.014 → 0.050), 1.7× on substitution-follows (0.147 → 0.250), and 2.6× on distinct-2.
   - The decoder consumes concepts more and memorizes language less.
   - It remains far below the isolated-decoder ceiling (D1 Hd 128: 0.98), which was measured on 1,024 items. The full curriculum spreads exposure across 2,010 define words and the other tasks.
2. **The semantic curriculum buys preservation, not generation.** G-conv matches G-L on trained-concept generation while losing 29% of its A9 G2a. The educated start plus decoder training produces the retrieval, and the continued curriculum keeps the knowledge intact. Trunk plasticity helps: G-frozen reaches about half of G-L.
3. **No arm explains unseen material.**
   - G2u is below the word-alone baseline everywhere.
   - G3 never exceeds the no-access floor (G-noacc 0.333). Contextual sense is reachable from word tokens and frame statistics alone, without the trunk.
   - This is the S-2 contextual-sense accessibility bottleneck (Q06). With decoder capacity removed as a cause, it is now the binding constraint.
4. **Samples** remain grammatical frames with weak content, for example "define rush → move or move", "define escape → move from a certain or an that a certain" (G-frozen) and "define child → a one of time of time". In the owner's terms: grammatical phrase formation is present; semantic understanding is present only as weak retrieval of trained concepts.

No generative gate (G1–G7) passes in any arm.

## 6. Next

1. **The contextual-sense accessibility intervention (ANLU-S-2)** is the registered next study. It must be registered before execution. The question is whether sense information present in the trunk can be routed to the definition readout and the decoder, measured on G3 against the G-noacc floor and on G2u.
2. **Generation should continue with G-L (Hd 128)**, because only that arm both generates and preserves. G-conv is retired as a lineage (P3).
3. **The curriculum progression** (multi-sentence explanations, two-turn dialogue) stays deferred (§9.4). The decoder is no longer capacity-bound, but unseen-concept explanation (G2u) is not yet above baseline.
