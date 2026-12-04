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
