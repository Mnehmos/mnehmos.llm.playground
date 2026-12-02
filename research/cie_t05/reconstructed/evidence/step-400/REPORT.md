# CIE-T05 step 400

The reconstructed seed-77 network completed the 400-update horizon. The continuation ran eight manually selected 25-update sprints from the archived step-200 state. Clean replay reproduced every accepted continuation checkpoint's weights, AdamW moments, and RNG state bitwise. The historical Agent L binaries were unavailable, so this verifies the new lineage.

## Native and held-out results

| Measure | Step 200 | Step 400 |
| --- | ---: | ---: |
| Original validation exact native responses | 9/156 | 17/156 |
| Original validation response NLL | 2.375 | 2.544 |
| Original construction-held-out response NLL | 3.260 | 3.287 |
| Original grounded-byte NLL | 4.603 | 4.321 |
| Supplemental grounded-byte NLL, deduplicated | 5.129 | 4.057 |
| Supplemental correct grounded bytes, deduplicated | 5/182 | 13/182 |
| Supplemental native entity hits, deduplicated | 0/51 | 0/51 |
| Correct answer preferred on both sides of an entity swap | 0/28 | 2/28 |
| Correct first-letter polarity on both prompts | 4/12 | 1/12 |

The 17 complete replies at step 400 were familiar negation, hypothetical, uncertainty, and chat constructions. The peak original exact count was 21/156 at step 350. The frozen final model scored 0/48 exact on the formerly sealed split and had 3.197 nats per response byte. When asked where the speaker would be given "I'll be right by the attic", it generated "In.". Given a correction from attic to atrium, it generated "the barn.". The sealed score was inspected after step 400 was fixed and was never used for branching.

The supplemental panel was constructed as 28 matched swaps. Five prompts repeat across pairs. I retained the original pair results and recomputed byte measurements on 51 distinct prompts as a sensitivity check. The final exact prompt audit found zero overlap of accepted training prompts or fitting prompts with original validation, supplemental development, or sealed prompts. The overlap check concerns exact prompts. Family structure and vocabulary intentionally recur. The continuation retains all initial partition hashes and deterministic generation source.

## Causal and development conclusions

Forced byte-aligned routing through first-block head 3, zero-based, improved teacher-forced entity prediction from 13/202 to 38/202 correct bytes at step 400. The shifted-source control scored 11/202. The same intervention improved 8/202 to 31/202 at step 325. That is evidence of a usable downstream direction when the read location is supplied. It did not yield a native grounding capability. Even the correct answer frame up to the entity failed to produce a complete entity response. Ordinary generation never received an oracle.

New corpus weighting improved teacher-forced entity bytes but repeatedly traded off against familiar response completion or construction transfer. Aligned auxiliary routing was close to shifted-index controls. A projected Q/K intervention was close to a norm-matched random displacement after training. The final control sprint confirmed this. With the same replay curriculum, targeted, random and unmodified branches had new grounded losses 4.229, 4.226 and 4.226. They each produced 20/156 original exact replies and zero entities. Continuing prefix exposure yielded 21/156 and 4.081 grounded loss with worse construction transfer. Those trial arms are retained. The accepted horizon ends at 400, with no post-horizon promotion.

The continuation consumed 18.63 training CPU seconds for accepted sprints, 110.70 CPU seconds for the eight main audits, and 82.70 CPU seconds for training comparison arms. These figures exclude trial evaluation, supplemental causal tests, replay, and packaging.
