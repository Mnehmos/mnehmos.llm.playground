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

## b1 — 25 updates, 200 added sentences per arm (means over seeds 810–812)

| Arm | C / D / G | Inc. | HN now+nonREV (novel) | HN REV no-now (novel) | HT order (familiar / novel) | HK DEF known (novel / control) | K-flip role inv. | para. dist. | eff. rank |
|---|---|---|---|---|---|---|---|---|---|
| parent | 127 / 130 / 197 | 1 | 0.48 | 0.18 | 0.78 / 0.00 | 0.05 / 0.05 | 0.84 | 0.0099 | 1.64 |
| A conventional | 100 / 97 / 200 | 1.000 | 0.53 | 0.04 | 0.92 / 0.00 | 0.15 / 0.16 | 0.69 | 0.0100 | 1.60 |
| B random expansion | 98 / 92 / 200 | 1.000 | 0.49 | 0.08 | 0.89 / 0.00 | 0.07 / 0.07 | 0.74 | 0.0106 | 1.65 |
| C balanced counterfactual | 93 / 99 / 200 | 1.000 | 0.82 | 0.23 | 1.00 / 0.03 | 0.14 / 0.14 | 0.64 | 0.0118 | 1.56 |
| D active | 119 / 117 / 198 | 0.999 | **0.95** | 0.01 | 1.00 / 0.07 | 0.37 / 0.37 | 0.69 | 0.0097 | 1.60 |
| E restructure + A data | **38 / 36** / 199 | 0.999 | 0.95 | **0.87** | 0.98 / 0.00 | 0.00 / 0.00 | 1.00 | 0.0134 | 1.53 |
| F active + block-local | **136 / 138** / 198 | 0.999 | **0.95** | 0.01 | 1.00 / 0.03 | 0.31 / 0.31 | 0.85 | 0.0105 | 1.64 |

**Active selection.** D's pool selection chose only HN-now pairs (63) and HT-order pairs (37).
F chose 75 and 25. These are exactly the types that b0 identified as genuinely confounded. The
HK, HT-numword and HN-no-now pairs had low loss, because their familiar-frame forms were already
correct. Selection cost: 22k token passes.

**Observations:**
1. **HN-now is eliminated by active selection after 200 added sentences** (D and F at 0.95 on
   novel frames, all three seeds). The balanced curriculum reaches 0.82. Conventional and random
   expansion stay at the parent's level. This is the first decision in UNI01 where a targeted
   curriculum identified the intended rule and the identification transferred to novel
   constructions.
2. **HT-order is learned on familiar frames but does not transfer.** C, D and F reach 1.00 on
   the curriculum's own argument-first frames, and 0.00–0.07 on the novel argument-first frames.
   The learner acquired the trained constructions, not the relation.
3. **HN-REV-without-"now" got worse in D and F** (0.18 → 0.01). Training "now" ⇏ REV removes
   the one cue the novel REV frame "change N : it" was using, and nothing teaches the cue that
   should replace it. Only E, which cannot see "now" at all, learned to read REV from the frame
   (0.87).
4. **Arm E's compiled rule is semantically wrong.** In the dev REV construction "now N is an
   operation that …" (39 sentences in C/D), "now" is the *only* cue that distinguishes revision
   from definition. The same holds for the training frame "now N <steps>". "Now" is not
   meaningless. It is a defeasible REV cue that explicit verbs override. Masking it destroys C/D
   (127/130 → 38/36). Direct restructuring encoded a wrong semantic assumption, and the cost
   appeared at once on an unprotected panel. E continues as registered, and this will be reported.
5. **Every arm's base training costs C/D episodes** (to 92–100 in A, B and C, the fresh-Adam
   effect seen in Phase C), except F (136/138, above the parent). Block-local protection again
   preserves and slightly improves unprotected competence.
6. **K-flip role invariance falls under ordinary training** (0.84 → 0.64–0.74 in A–D). The base
   stream itself strengthens the membership shortcut. F keeps it (0.85), and E removes it by
   construction (1.00). HK novel-frame failures remain construction failures: the probes equal
   their controls in every arm.
7. Geometry is stable: absolute paraphrase distance 0.0097–0.0134, effective rank 1.53–1.65, no
   collapse. Representation scale 4.84–5.27.

**Decision.** Proceed to b2 for every arm as registered.

## b2 — 50 updates, 400 added sentences per arm (means over 3 seeds)

Novel-frame intended accuracy for the seven probe types, in order: HK-def-known,
HK-rev-unknown, HK-forget-unknown, HN-now+nonREV, HN-REV-no-now, HT-numword, HT-order.

| Arm | C / D / G | Inc. | Novel probes (7 types) | Control (7 types) | para. / eff. rank / K-flip role inv. |
|---|---|---|---|---|---|
| A | 88 / 84 / 200 | 1.000 | .01 .12 1.0 .44 .23 1.0 .01 | .01 .17 1.0 .93 1.0 1.0 1.0 | .012 / 1.65 / 0.69 |
| B | 100 / 93 / 200 | 1.000 | .03 .01 1.0 .47 .08 1.0 .01 | .03 .04 1.0 .93 1.0 1.0 1.0 | .011 / 1.67 / 0.76 |
| C | 120 / 119 / 200 | 1.000 | .17 .04 .98 **.91** .09 1.0 .01 | .18 .06 .94 .96 .89 1.0 1.0 | .012 / 1.57 / 0.64 |
| D | 102 / 102 / 200 | 1.000 | .17 .12 .88 **.94** .18 1.0 .12 | .18 .15 .83 .94 .93 1.0 .99 | .012 / 1.64 / 0.65 |
| E | **24 / 23** / 200 | 0.999 | .00 .62 .99 .95 .59 1.0 .00 | .00 .62 .99 .94 .83 1.0 .97 | .015 / 1.54 / 1.00 |
| F | **150 / 149 / 199** | 1.000 | .06 .17 .92 **.94** .24 1.0 .15 | .07 .24 .87 .94 1.0 1.0 1.0 | .012 / 1.67 / 0.82 |

**Selections at b2:**
- D: HK-rev-unknown 67, HN-REV-no-now 32, HK-def-known 1.
- F: HN-now 31, HK-forget 29, HK-rev 18, HT-order 13, HN-REV-no-now 9.

Selection cost so far: about 45k token passes per active arm.

**Observations:**
1. **HN-now is now eliminated by three arms (C, D, F) at 0.91–0.94.** The balanced curriculum
   needed 400 added sentences, active selection 200. A and B remain at the parent's level
   (0.44–0.47), as P1 predicts.
2. **F is the first arm in UNI01 with all three development panels above the parent:** C/D/G
   150/149/199, incumbents unchanged 1.000, absolute paraphrase distance 0.012 (parent 0.0099),
   effective rank 1.67 (parent 1.64). It does not meet the identifiability prerequisites.
3. **Once HN-now saturated, active selection moved to HK.** Its loss was highest on the
   membership-flipped pairs, which the curriculum renders in *familiar* frames. The novel-frame HK
   probes stay equal to their controls. Training membership-flipped familiar sentences does not
   reach the construction failure.
4. **HT-order still does not transfer** (best 0.15 on novel frames). Neither does HN-REV-no-now:
   the best non-E arm is at 0.24, and E has fallen from 0.87 to 0.59.
5. **E keeps degrading** (C/D 24/23), with incumbents preserved (0.999). The protected set does not
   contain the "now"-revision construction that the rule broke. This is C5's lesson again:
   preservation is relative to the protected set.

**Decision.** Proceed to b3 as registered.

## b3 — 75 updates, 600 added sentences per arm (means over 3 seeds)

Novel probes are listed in the b2 order.

| Arm | C / D / G | Inc. | Novel probes | Control | para. / eff. rank / K-flip role inv. |
|---|---|---|---|---|---|
| A | 93 / 99 / 200 | 1.000 | .03 .03 1.0 .51 .11 1.0 .01 | .03 .05 1.0 .93 1.0 1.0 1.0 | .011 / 1.65 / 0.69 |
| B | 99 / 103 / 200 | 1.000 | .02 .03 1.0 .46 .08 1.0 .01 | .03 .05 1.0 .93 1.0 1.0 1.0 | .011 / 1.67 / 0.78 |
| C | 116 / 113 / 200 | 1.000 | .11 .07 .98 **.92** .17 1.0 .03 | .12 .13 .96 .95 1.0 1.0 1.0 | .013 / 1.59 / 0.64 |
| D | 99 / 92 / 200 | 1.000 | .23 .01 .89 **.95** .02 1.0 .14 | .29 .02 .88 .96 .92 1.0 1.0 | .011 / 1.63 / 0.63 |
| E | 21 / 21 / 200 | 1.000 | .00 .77 1.0 .93 .74 1.0 .00 | .00 .77 1.0 .93 .96 1.0 .98 | .017 / 1.56 / 1.00 |
| F | **139 / 138 / 200** | 0.998 | .37 .00 .79 **.95** .01 1.0 .15 | .39 .00 .78 .96 .59 1.0 1.0 | .010 / 1.60 / 0.82 |

**Observations:**
1. **HN-now stays eliminated** in C, D and F (0.92–0.95), and E reaches 0.93 by construction.
   A and B do not move (0.46–0.51).
2. **Training on HK-forget pairs lowered the novel HK-forget probe.** D chose 58 HK-forget pairs
   and F 35, and their novel HK-forget probe fell from 1.00 to 0.79–0.89. The controls fell
   equally, so this is interference with the novel FORGET construction, not a membership effect.
3. **F's HN-REV-no-now control fell to 0.59.** Its "now"-prefixed REV items are failing: after
   learning "now ⇏ REV", the novel REV frame has neither cue. **Only E has partly learned to read
   REV from frame structure** (0.74).
4. **HT-order remains unidentified on novel frames** (≤ 0.15) after 600 added sentences in every
   arm.
5. F remains above the parent on C/D (139/138) and G 200, with Inc. 0.998.

**Decision.** Proceed to b4, the last boundary, as registered.

## b4 — 100 updates, 800 added sentences per arm (final; means over 3 seeds)

Novel probes are listed in the b2 order: HK-def, HK-rev, HK-forget, HN-now, HN-REV-no-now,
HT-numword, HT-order. The parent was C/D/G 127/130/197, paraphrase 0.0099, effective rank 1.64,
and K-flip role invariance 0.84.

| Arm | C / D / G | Inc. | Novel probes | Control | para. / eff. rank / K-flip role inv. |
|---|---|---|---|---|---|
| A | 96 / 99 / 200 | 1.000 | .07 .01 1.0 .54 .03 1.0 .00 | .08 .01 1.0 .94 1.0 1.0 1.0 | .0106 / 1.65 / 0.70 |
| B | 98 / 102 / 200 | 1.000 | .05 .00 1.0 .49 .04 1.0 .00 | .07 .02 1.0 .93 1.0 1.0 1.0 | .0100 / 1.67 / 0.78 |
| C | 111 / 108 / 200 | 1.000 | .19 .09 .92 **.93** .15 1.0 .05 | .21 .14 .89 .96 .93 1.0 1.0 | .0130 / 1.58 / 0.65 |
| D | 114 / 95 / 200 | 0.9998 | .10 .00 .87 **.95** .03 1.0 .15 | .18 .00 .87 .93 1.0 1.0 1.0 | .0124 / 1.63 / 0.65 |
| E | 22 / 21 / 200 | 0.9997 | .00 .62 .99 **.93** .58 1.0 .00 | .00 .62 .99 .91 .92 1.0 1.0 | .0178 / 1.56 / 1.00 |
| F | **138 / 129 / 200** | 0.9999 | .03 .54 .83 **.91** .60 1.0 .23 | .05 .61 .86 .94 1.0 1.0 1.0 | .0145 / 1.72 / 0.80 |

Per-seed results for E were 32/31, 1/0 and 33/31, and for F 142/138, 135/125 and 137/125.

Expenditure was identical across arms: 800 added sentences, 100 updates and about 32k trained
tokens. The extras were:
- D: 89,760 selection passes;
- F: 89,504 selection passes plus 1.81M protection-discovery passes;
- E: 896 edited parameters and 1 compiled rule.

**Observations:**
1. **The final elimination set is HN-now only**, in C, D, E and F. HT-numword was never
   confounded: it scored 1.0 at the parent and its control scored 1.0. Nothing else reaches 0.9
   on novel frames.
2. **The base stream alone costs C/D episodes.** A, which only adds i.i.d. training sentences,
   falls from 127/130 to 96/99. This degradation comes from continued ordinary training, not from
   the curricula. F is the only arm whose C/D ends near the parent (138/129). Its D is one
   episode below the parent's 130, so it fails the prerequisite.
3. **The identifiability gaps at b4:**
   - HN-now is closed in C, D, E and F (gap ≤ 0.03).
   - HN-REV-no-now is a large confound in A–D (gap 0.78–0.97). F has a gap of 0.40, and E's
     probe and control both sit at 0.58/0.92.
   - HT-order: gap ≥ 0.77 in every arm.
   - HK-def and HK-rev: gap ≈ 0 in every arm. These remain construction failures, not membership
     effects.
4. **Geometry, reported separately.** Absolute paraphrase distance rose in C, D, E and F (by
   +25% to +80% over the parent). Representation scale rose in every arm except E (A 5.34,
   parent 5.08), and effective rank stayed within ±5% everywhere. The rise in paraphrase
   distance is therefore not collapse. The new-frame representations simply moved further from
   the training ones.
5. Stop rule: never triggered (minimum incumbent-unchanged 0.9994).

**Decision.** Q3 execution is complete. No arm meets the `q3test` prerequisites, so `q3test` and
the sealed probes remain sealed. Next: report.
