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
