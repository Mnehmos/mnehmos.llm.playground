# UNI01-ANLU Amendment 10: supervision log

Every boundary is 25 updates. Each one is inspected before the next decision, and the generated output is read, not just scored. Full per-boundary records, including samples, probes, gradient and Adam norms, are in `results/a10/<arm>/b<t>.json`.

## Pre-training (2026-12-04)

**Gradient check** (`tests/gradcheck_a10.py`): the worst relative error is 8.1e-8. It covers every decoder block and the trunk path (W1, b1) for c, attn and prefix.

**Initialization checks** (`tests/a10_init.py`, results in `results/a10/init_checks.json`):
- The registered entropy check failed as specified. It is corrected under A10.1 (REGISTRATION_A10.md §8).
- After the correction, every configuration is within 0.002 nats of the prior's CE.
- The A9 measures are bitwise unchanged.
- G-orig's start carries `q1_b100`'s trunk exactly.

**Pilot b0:** D answers every prompt with an immediate `</s>`, which is its prior's top token. This exposed two scoring defects: empty output scored as the MFS sense, and an empty `</s>` counted as fluent. Both were fixed under A10.1 before any update. With the fixes, b0 reads zero on every generative milestone. The A9 G2a reading is 0.887, matching L at b41. CDG = 82/71/200.

## §5.0 pilot: Hd ∈ {64, 128} on G-L, b1–b4

The output was read at every boundary. Six of the 24 probes per boundary:

| b | Hd 64 | Hd 128 |
|---|---|---|
| 1 | "define research → the the of"; "what kind of thing is distance → is is a kind of" | "define research → the part of the"; "… distance → part is a kind of" |
| 2 | "define escape → kind to the"; "another word for attack → kind" | "define escape → have or the or the or the or"; "define impel → make or" |
| 3 | "define escape → make a sense"; "… distance → part is a kind of something" | **"define escape → move in a"; "define impel → move in"**: the first word-specific content (a verb genus); "… distance → describes is a kind of change" |
| 4 | "define research → the the of the the of the"; "define escape → have a" | "define impel → move or"; "define research → a part of the part of the" |

**Stage reached.** Both are at the frequent-word stage:
- task frames are learned ("X is a kind of Y", "move in …");
- word-specific content is barely emerging;
- yes/no sits at chance (the first token is usually not yes/no);
- loss falls steadily, from 5.63 at the prior to 4.52 (Hd 64) and 4.44 (Hd 128).

**Preservation:**
- A9 G2a rose from 0.887 to 0.89–0.91 (the semantic objectives continue);
- C/D/G = 85/72/198;
- G stays at 198, two below the start value of 200, within the alarm threshold of 190.

**Selection at b4.** Generative satisfaction was 0.323 for Hd 64 and 0.328 for Hd 128, a difference of 0.005 < 0.02. **The registered rule adopts Hd = 64** (`results/a10/hd.json`).

Caveat: both pilots are near the floor at b4, so the pilot does not establish sufficiency. Hd 128 has lower loss and repetition, and it was first to produce a correct genus. Under the owner's "add capacity only when limits are experimentally established", Hd is the first capacity revisit if G-L stalls.

G-L continues from the Hd 64 pilot, which used the identical procedure and seeds: b0–b4 are copied, and training resumes at b5. The other six arms start at b0. All seven run concurrently.

## Arms, b0–b6 (G-L) / b0–b2 (others)

**Preservation.**
- G stays at 197–200 and incumbent at 1.000 in every arm. The registered alarms are untouched.
- G-L's D dipped from 71–73 to 66 at b5–b6, with G back at 200. This is watched, not acted on.

**First substantive finding: generative training erodes the educated trunk unless the semantic curriculum continues.**

| Arm | Trunk | Semantic objectives | A9 G2a b0 → b1 → b2 |
|---|---|---|---|
| G-conv | trainable | no | 0.887 → 0.764 → 0.747 |
| G-L | trainable | yes | 0.887 → 0.889 → 0.902 |
| G-frozen | frozen | no | 0.887 (unchanged by construction) |

So the decoder's gradient, flowing through c into a trainable trunk, overwrites definition structure that only the dictionary objectives maintain. G-conv will therefore fail G7 (G2a must stay within 0.05 of start). It continues to its registered stop, because G7 is a gate, not an alarm.

This is the owner's accessibility question seen from the other side: the decoder is not merely reading the trunk, it is reshaping it. Whether the reshaping is useful for generation is answered by G-conv against G-frozen on the G-milestones.

**Generation at b2.** Every conditioned arm is at the frequent-word stage. Generative satisfaction:
- G-L at b6: 0.347;
- G-frozen: 0.289;
- G-noacc: 0.286;
- G-conv: 0.284;
- G-orig: 0.252;
- G-shuf at b1: 0.249.

G-noacc, which has no trunk access, never repeats a token 3 or more times (repetition 0.000), but is otherwise similar. It is too early to separate the arms on content.

## D-attn collapse (b5) → A10.3

At b5, D-attn's output degenerated:
- b4: "the kind of the", "people is a kind of part";
- b5: "the of a", empty responses;
- b6: "the the or the or the or the or…".

At the same time, the mean gradient norms jumped 20–30× and the Adam state ~30×. The A9 knowledge in the trunk was damaged (G2a 0.890 → 0.746) through the attention path.

The diagnosis is an exploding gradient. Considered and rejected: more training (it would compound the damage), capacity (the norms show a numerical event, not saturation), and the curriculum (identical across arms).

Intervention: clip plus rollback (REGISTRATION_A10.md §10). D-attn resumes from b4.

**Also noted for the report: G3 does not isolate concept access.** G-noacc reached G3 = 0.278 at b6 (same-POS minor 0.163) with no trunk access, above G-L (0.220). So the G3 contextual-sense reading is attainable from surface statistics of the prompt sentence alone. G3 claims must be made against G-noacc, never in absolute terms, together with the context-ablation and activation-patching tests.

**A10.3 verified by a matched counterfactual (D-attn b5 re-run from the b4 checkpoint).** The re-run uses the same boundary RNG and the same curriculum and replay draws. Only the clip differs.
- The clip engaged on 2 of 25 updates, with a largest pre-clip generative norm of 31.5. The healthy arms' norms are about 1.
- A9 G2a is 0.894 with the clip, against 0.746 without.
- Generative satisfaction is 0.285, against 0.104.
- The decoder Adam norm is 0.53, against 13.9.

So the collapse was caused by rare gradient spikes in the attention pathway, and clipping removes them. The unclipped b6–b7 readings that appeared in the arm log (G2a 0.658) are the pre-rollback run, preserved in `results/a10/D-attn.collapsed/`.

## Stall review (G-L b14 to G-conv b22): the stops reflect the metric, not arrested development

| Arm | Stopped | Gen loss b2 → last | G1_ppl_G2u b2 → last | G2 top-10 last |
|---|---|---|---|---|
| G-L | b14 | 4.78 → 3.91 | 333 → 294 | 0.030 |
| G-conv | b22 | 4.79 → 3.81 | 331 → 281 | 0.050 |
| G-frozen | running | 4.79 → 3.79 (b25) | 333 → ~285 | 0.02–0.05 |
| G-noacc | b14 | 4.91 → 3.97 | 309 → 245 | 0.000 |
| D-attn | b15 | 4.98 → 4.47 | 336 → 315 | 0.020 |
| G-orig | b22 | 5.06 → 4.46 | 360 → 301 | 0.000 |
| G-shuf | b10 | 4.88 → 4.45 | 303 → 274 | 0.007 |

- **What the language looks like (G-L b14).** Fluent-shaped: G1_eos 0.95, every G5 answer well formed, a yes rate of 0.48, distinct-2 0.063, repetition 0.105. Barely content-bearing: G2 F1 0.044.
  - This is grammatical phrase formation, not semantic understanding.
  - Modifier influence of 0.92 shows that the phrase changes the output, but G4 head hit is below 0.1.
- **Unseen definitions.** G-noacc has the lowest perplexity on unseen definitions (245): a prefix language model learns definition style from the prompt tokens alone. Its concept retrieval is still zero, so the educated-trunk arms are the only ones that retrieve trained concepts at all.
- **Why the rule fired.** The composite is dominated by a saturated G1_eos and chance-level G5. Each define word had been seen about 2.8 times by b14.
- **What happens next.** Before anything resumes, A10.4 (registration §11) runs diagnostic D1 to separate the exposure, capacity and access explanations.

## A10.4 diagnosis: what limits generation (D1, A10.4b)

**Decoder-only training on a fixed set of definition items (S_top1 = the free-running definition retrieves the right concept):**

| Source of conditioning | K = 128, 600 updates | K = 1024, 600 updates |
|---|---|---|
| G-L b14 (educated, trainable) | 0.875 | 0.029 |
| G-frozen b14 | 0.852 | 0.023 |
| D-attn b15 | 0.758 | 0.023 |
| G-shuf b10 (shuffled definitions) | 0.750 | 0.011 |
| G-noacc b14 (word tokens only) | 0.297 | 0.001 |
| G-orig b22 (untaught trunk) | 0.109 | 0.002 |

**Dose-matched run** (G-L b14, K = 1024): 0.029 / 0.047 / 0.109 / 0.161 / 0.150 at 600 / 1200 / 2400 / 3600 / 4800 updates. It plateaus near 0.15 after about 300 exposures per item, while K = 128 reaches 0.875 at the same dose.

**Decoder size** (b4, K = 1024, 600 updates): Hd 128 reaches 0.073 against 0.022 for Hd 64.

What the diagnosis shows:
1. **Access works.** Through c, the decoder can consume the educated trunk's concept identity, 8× more readily than from the untaught trunk.
2. **Correct content is not what makes concepts decodable.** Shuffled-definition training gives nearly the same decodability.
3. **Hd = 64 cannot store about 1,000 definitions**, even at matched dose. The main arms, with 2,010 define words plus contextual, relational and dialogue tasks, were therefore capacity-bound and dose-starved together. The saturated composite hid both.
4. **Next:** A10.4c measures the capacity curve (fresh Hd 64 / 128 / 256 on the frozen G-L b14 trunk) before A10.5 re-runs anything.

## A10.5 supervision (Hd 128, cyclic coverage): interim reading at G-L b11, G-orig/G-noacc b15

| Arm | Boundary | G2 MRR | G2 top-10 | G2u MRR | G3 | G4 head top-10 | dev G2 NLL |
|---|---|---|---|---|---|---|---|
| G-L | b11 | 0.017 | 0.037 | 0.006 | 0.242 | 0.022 | 4.94 |
| G-noacc | b15 | 0.003 | 0.010 | 0.004 | 0.278 | 0.013 | 4.74 |
| G-orig | b15 | 0.001 | 0.000 | 0.001 | 0.170 | 0.000 | 5.63 |

**What the generated text shows (G-L b11).**
- Each definition is built on the right frame for its part of speech. Nouns get "a/the N of …" and verbs get "move …" or "ask …".
- Some definitions hit the semantic field or the genus:
  - define child → "a woman of the human of the"
  - define fellow → "a person of the person of the"
  - define rush → "move or kind or move"
  - define natural_covering → "a natural of the ability …"
- Most outputs are filler frames ("a part of the part of …"), some with long repetition loops ("no no no …", "the value of the value …").
- This is still grammatical phrase formation with weak conceptual content. It is not semantic understanding.

**Two cautions about the instruments:**
1. **Dev NLL rewards definition style, not concept content.** G-noacc reaches a lower teacher-forced NLL than G-L (4.74 vs 4.94) while retrieving about 5× less (MRR 0.003 vs 0.017). NLL therefore stays only a stall signal. It is not a qualification metric, and it is never read as evidence of understanding.
2. **G3 is reachable without concepts.** G-orig fluctuates between 0.02 and 0.25 and G-noacc reaches 0.278. As registered in ANLU-A10-4, G3 counts only relative to the G-noacc floor.

**Early check against P1** (formal check at b20). At its b11, G-L's G2 MRR is about 5× G-noacc's and about 17× G-orig's. The direction holds, but the absolute level is far below the D1 ceiling (0.98 at K = 1024). That fits a dose deficit: cyclic coverage has delivered only about 3 to 4 exposures per define word so far.

### A10.5 P1 reading at b20 (G-L, G-noacc, G-orig; G-frozen still queued)

| Arm b20 | G2 MRR | G2 top-10 | G2u MRR (word alone 0.017) | G3 | Substitution follows | Patching focus: changed / follows | Zero-c MRR drop | A9 G2a |
|---|---|---|---|---|---|---|---|---|
| G-L | **0.021** | 0.033 | 0.008 | 0.290 | 0.160 | 0.993 / 0.097 | 0.020 | **0.937** |
| G-noacc | 0.005 | 0.010 | 0.006 | 0.295 | – | – | – | 0.887 |
| G-orig | 0.001 | 0.000 | 0.001 | 0.158 | 0.040 | 0.860 / 0.020 | 0.000 | 0.001 |

**P1 holds for G-L at the letter.** G-L is 4.2× G-noacc and 21× G-orig on dev G2 MRR, against a registered bar of 3×. The G-frozen half of P1 is pending. Read at the level of substance, it is a weak pass:
- **Retrieval stays tiny.** Absolute retrieval is around 2% MRR, against the 0.98 D1 ceiling at the same Hd. The gap between "decodable from a fixed set" and "learned inside the full mixed curriculum" is the open problem.
- **No generalization yet.** G2u stays below the word-alone baseline in every arm.
- **No contextual-sense advantage.** G-L's G3 (0.290) equals G-noacc's (0.295). The decoder does not yet use the trunk's contextual sense, which is consistent with the S-2 bottleneck.
- **Causal tests: the decoder consumes the concept state but conveys little.**
  - Zeroing c costs exactly G-L's whole G2 MRR (0.020 of 0.021). Retrieval therefore runs through c.
  - Patching the focus state changes the output 99% of the time but carries the donor's content only 10%. The concept state steers the output, but its content gets through weakly.
- **Semantic preservation holds and improves.** G-L's A9 G2a is 0.937, the highest of any generative arm so far, against 0.920 at A10 G-L. Generative training with the semantic curriculum does not erode the trunk.

The probes at b20 show the same picture as b11. Verbs take "move …" frames (escape → "move from", impel → "move with"), nouns take "the act of something", and kind-questions take "X is a kind of Y" with the wrong Y. That is grammatical phrase formation with weak concept content.

### A10.5 final readings at b40: G-L, G-noacc, G-orig

All three arms stopped at the MAXB = 40 length cap. None was stopped by the stall rule. G-L was still slowly improving.

| Arm b40 | G2 MRR | G2 top-10 | G2 genus | G2u MRR (word alone 0.017) | G3 | G4 head top-10 | Distinct-2 | Substitution follows | Patching focus: changed / follows | Zero-c MRR drop | A9 G2a |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-L | **0.050** | **0.083** | 0.067 | 0.010 | 0.285 | 0.026 | 0.164 | **0.250** | 0.990 / **0.183** | 0.048 | **0.958** |
| G-noacc | 0.010 | 0.020 | 0.047 | 0.005 | **0.333** | 0.009 | 0.184 | – | – | – | 0.887 |
| G-orig | 0.001 | 0.000 | 0.000 | 0.006 | 0.207 | 0.006 | 0.023 | 0.053 | 0.863 / 0.050 | 0.001 | 0.001 |

**Against the Hd 64 A10 G-L arm** (stopped at b14): G2 MRR 0.014 → 0.050, top-10 0.030 → 0.083, substitution follows 0.147 → 0.250, distinct-2 0.063 → 0.164.

**Reading.**
1. **Capacity plus dose moved trained-concept expression about 3.5×,** as the A10.4 diagnosis predicted. Causal use of the concept state also grew:
   - Patching the donor concept's focus state now carries its content 18% of the time, against 10% at b20.
   - Zeroing c removes essentially all of G2.

   The decoder is consuming acquired concepts more, not memorizing language more. The evidence: G-noacc, with lower NLL (4.01 vs 4.17), retrieves 5× less.
2. **Absolute level is still far below the decodability ceiling.** The ceiling was 0.98 on a fixed set at the same Hd. The gap between a decoder trained on definitions alone and one trained on the full mixed curriculum is not closed by 40 boundaries.
3. **No generalization: the G2u gate fails in every arm.** Unseen definitions stay below the word-alone baseline, so what G-L expresses is trained-concept identity, not compositional definition of new concepts.
4. **No contextual-sense use: G3 fails relative to its floor.** G-L (0.285) is below G-noacc (0.333). The contextual-sense signal is not reaching the decoder, which matches the ANLU-S-2 bottleneck (Q06). This is now the binding constraint for G3 and arguably for G2u.
5. **Semantic preservation is the best of any generative arm** (A9 G2a 0.958). The educated trunk keeps improving under generative co-training with the semantic curriculum.
6. **Text: grammatical frames, weak content.** Examples:
   - "define rush → move or move"
   - "define fellow → a person to the person of the action of something"
   - "define child → a one of time of time"

   Grammatical phrase formation is established. Semantic understanding is not.

## A10.5 P1 complete: G-frozen at b20

At b20, G-frozen's dev G2 MRR is 0.0165, against 0.0048 for G-noacc and 0.00085 for G-orig.
- **Ratios.** That is 3.46× G-noacc and 19.4× G-orig, so **P1 holds for both educated arms**. G-L is at 4.5× and 25×, using the same unrounded values.
- **Margin.** G-frozen clears the 3× threshold by a thin margin, and its b20 is a dip: it fell 42% from b19 (0.0287). That is under the 50% flag, so it is not flagged. Read at b19, the ratio would have been about 6×.
- **G-frozen is behind G-L.** The causal tests at b20 are similar for the two arms: substitution follows 0.17 vs 0.16, patch-focus follows 0.14 vs 0.10, zero-c drop 0.015 vs 0.020. G-frozen's A9 G2a stays at its frozen value of 0.887, while G-L's has risen to 0.937. Training the trunk jointly with the semantic curriculum helps preservation, not decoding.
- **The same cautions as G-L's P1 reading apply.** G2u is 0.007, below the word-alone baseline of 0.017. G3 is 0.273, which is not above G-noacc's floor of 0.295. P1 is met at the letter, but its substance remains concept-identity retrieval only.

## A10.5 complete: G-frozen, G-conv (b40) and G-shuf (stall at b20); P2–P4

**Stops.**
- G-frozen and G-conv reached the b40 length cap.
- G-shuf was stopped at b20 by the stall rule: G2 MRR, dev NLL and G2u perplexity were all flat for 8 boundaries. Its G2 MRR peaked at 0.006 (b7).

**Final readings** (last boundary; peak G2 MRR in brackets):

| | G-L b40 | G-conv b40 | G-frozen b40 | G-noacc b40 | G-shuf b20 | G-orig b40 |
|---|---|---|---|---|---|---|
| G2 MRR (peak) | 0.050 (0.052) | 0.047 (0.054) | 0.023 (0.034) | 0.010 (0.015) | 0.005 (0.006) | 0.001 (0.004) |
| G2 top-10 | 0.083 | **0.117** | 0.060 | 0.020 | 0.010 | 0.000 |
| G2u MRR (word alone 0.017) | 0.010 | 0.010 | 0.006 | 0.005 | 0.001 | 0.006 |
| G3 | 0.285 | 0.318 | 0.282 | **0.333** | 0.070 | 0.207 |
| Substitution follows | 0.25 | 0.26 | 0.19 | – | 0.06 | 0.05 |
| Patch focus follows | 0.18 | 0.17 | 0.12 | – | 0.07 | 0.05 |
| Zero-c MRR drop | 0.048 | 0.045 | 0.022 | – | 0.005 | 0.001 |
| **A9 G2a** | **0.958** | **0.628** | 0.887 (frozen) | 0.887 (frozen) | – (shuffled) | 0.001 |
| Distinct-2 | 0.164 | 0.188 | 0.145 | 0.184 | 0.094 | 0.023 |
| G5 well-formed / balanced | 1.00 / 0.52 | 1.00 / 0.54 | 1.00 / 0.50 | 0.99 / 0.54 | 1.00 / 0.49 | 1.00 / 0.50 |

**Registered predictions.**
- **P1 holds** (recorded at b20 above).
- **P2 is refuted as stated.** G-shuf is not close to G-L on trained-concept G2: 0.005 against 0.050.
  - The prediction was mis-specified. §264 registers that G-shuf's define responses *are* the shuffled definitions, and that it is scored against the true dictionary. A G-shuf decoder that learns its own curriculum perfectly must therefore score near zero on G2.
  - P2 imported the D1 "decodability" reading (K = 128, scored against each trunk's own curriculum) into an instrument that scores correct content. The decodability finding (ANLU-A10-5) stands, and so does the registered A10-P2 ordering (G-L > G-shuf on G2, G2u, G3 by a wide margin).
  - The amendment is noted here and not made by editing P2.
- **P3 holds, and more strongly than at Hd 64.** G-conv's A9 G2a fell 0.887 → 0.628, against 0.702 at Hd 64, while G-L rose to 0.958. Most of the loss came in the first boundary (0.887 → 0.768), and it continued slowly after that.
- **P4 holds.** By b1–b4, every arm has G5 well-formed = 1.00 and G1 end-of-sequence at 0.74–0.95, and G5 balanced accuracy stays at chance (0.49–0.58) in every arm through the end. Form saturates and does not discriminate. G2 discriminates the arms over a 50× range (0.001–0.050).

**New finding: the semantic curriculum buys preservation, not generation.**
- G-conv (educated start, no semantic curriculum) matches G-L on G2 MRR (0.047 vs 0.050) and beats it on top-10 (0.117 vs 0.083), with equal causal-test scores. Meanwhile it loses 29% of its A9 G2a (0.887 → 0.628).
- Generative retrieval of trained concepts therefore comes from the **educated starting trunk plus decoder training**. Continuing the dictionary curriculum is what keeps the knowledge intact while the decoder trains.
- Trunk plasticity helps: G-frozen reaches about half of G-L's G2.

**What no arm achieved.**
- G2u is below the word-alone baseline in every arm (best 0.010 against 0.017), so the network does not explain unseen definitions.
- G3 does not beat the no-access floor in any arm (G-noacc 0.333 is the best).
- This is the S-2 contextual-sense bottleneck (Q06). With decoder capacity addressed, it is now the binding constraint.
