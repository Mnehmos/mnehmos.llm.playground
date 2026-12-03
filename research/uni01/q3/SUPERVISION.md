# Q3 supervision log

One entry per boundary, written after inspecting that boundary's results (all three seeds) and
before starting the next. Registration: `REGISTRATION.md`, Amendments 2–3. Dev only. `q3test`,
the sealed probes and `q2test` are sealed.

## b0 — parent and arm E after its edit (results/b0_s810–812.json)

**Parent, dev novel-frame probes:**

| Type | Probe | Control | Gap | Wrong-rule |
|---|---|---|---|---|
| HK DEF of known name | 0.05 | 0.05 | 0.00 | 0.45 |
| HK REV of unknown name | 0.10 | 0.08 | −0.02 | 0.90 |
| HK FORGET of unknown name | 1.00 | 0.95 | −0.05 | 0.00 |
| HN "now" + non-REV | 0.48 | 0.85 | **0.37** | 0.52 |
| HN REV without "now" | 0.18 | 1.00 | **0.82** | 0.82 |
| HT number word as ARG | 1.00 | 1.00 | 0.00 | 0.00 |
| HT argument first | 0.00 | 1.00 | **1.00** | 1.00 |

On familiar frames, every HK probe is at 1.00, HN "now" + non-REV at 0.53 (control 1.00), and
HT-order at 0.78 (control 1.00).

**Reading.**
- **Membership (HK) is not behaviourally confounded at the parent.** Flipping the K bit costs
  nothing on familiar frames. On novel frames the control fails exactly as much as the probe. The
  novel DEF/REV failures are a construction-generalization failure, which is Q1's unresolved
  problem, not an identifiability one. HK is still measured, but a curriculum that targets
  membership cannot be expected to fix the novel-frame DEF/REV probes.
- **The genuinely unidentified decisions are HN and HT-order.**
  - "now" is read as REV: without "now", novel REV frames fail; with "now", non-REV sentences turn
    into REV.
  - An argument placed first is never read as an argument.

**Arm E after its edit, before training** (K-bit quarantine of 896 W1 weights plus the "now"
input rule):
- HN "now" + non-REV: 0.48 → **0.95** on novel frames and 0.53 → 1.00 on familiar ones, with zero
  examples.
- HN REV without "now": unchanged at 0.20. Removing the cue does not supply the missing evidence
  for REV.
- K-flip role invariance: 0.837 → 1.000.
- Costs: dev C/D 127/130 → 114/119; HT number word 1.00 → 0.82; incumbents unchanged 0.9906.
- Absolute paraphrase distance unchanged (0.0099). Representation scale 5.08 → 4.94; effective
  rank 1.64 → 1.52.

**Note on geometry.** The parent's pooled-representation effective rank is 1.64. The mean-pooled
sentence representation is nearly one-dimensional, which is why ratio-based geometry has been so
easy to move by scale alone.

**Decision.** Proceed to b1 for all arms and seeds as registered.
