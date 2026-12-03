# UNI01-ANLU Stage O — supervision log

Each boundary is 25 updates. I inspect each one before the next is run. Gates are measured on dev
without the scaffold unless marked "sc".

**Gate key:**
- G1a: identity in unseen sentences;
- G1b and G1c: isolated and contextual type;
- G2a: definition → word;
- G2b = G3b: paraphrase contrast (surface baseline 0.5, Amendment 1);
- G3a: held-out synonyms, top-10;
- G4a and G4b: is-a AUC on held-out edges and on 2-hop pairs;
- G5: sense in unseen contexts (MFS 0.393, chance 0.317).

The "type" loss column holds type + identity.

## b0 — the parent with the heads inserted (no training)

G1a .336 · G1b .556 · G1c .284 · G2a .001 · G2b .534 · G3a .054 · G4a .50 · G4b .50 · G5 .311.
C/D/G 127/130/197, incumbent 1.000.

**Instrument faults found and corrected before any training (Amendment 1):**
- paraphrase → concept retrieval was already 0.804, which is surface overlap;
- AUC ties read 0.0.

**Baselines:**
- G1b and G1c are the NOUN share;
- G5 is chance;
- the geometry is random-head geometry (effective rank of z over words 6.0).

**Decision:** start O1 (identity + type, ρ = 1).

## b1 — O1, ρ = 1

| | G1a | G1b | G1c | G2a | G2b | G3a | G4a | G4b | G5 |
|---|---|---|---|---|---|---|---|---|---|
| no scaffold | .881 | .564 | .552 | .000 | .571 | .061 | .50 | .50 | .278 |
| with scaffold | .767 | .978 | .989 | .000 | .503 | .065 | .50 | .50 | .311 |

- **Identity is acquired quickly:** words in unseen sentences retrieve their own isolated
  representation 0.34 → 0.88.
- **The type scaffold is a shortcut.** Type accuracy is 0.98–0.99 with S1 and 0.55–0.56 without
  it. The isolated-word type is still the NOUN share, and the contextual type rose 0.28 → 0.55.
  This is NRI doc 08's result: input-side types are read off the input, not internalized, unless
  the input is withheld.
- The registered schedule holds ρ = 1 until the *unscaffolded* G1 holds, so it may deadlock. The
  trunk is internalizing something (G1c 0.28 → 0.55), so I continue as registered and watch the
  trend. If unscaffolded G1b and G1c stall, the stall rule triggers an amendment (partial
  scaffold dropout from the start, the doc 08 mechanism).
- **Geometry:**
  - contextual z has collapsed toward word identity: same-sense 0.085 and different-sense 0.118
    cosine distance, both down from 0.27 and 0.36. This is L_id's intended pull, and it is in
    tension with O5 later;
  - z scale over words rose 1.9 → 7.2;
  - the effective rank of z over words fell 6.0 → 4.6. Identity is being carried in few
    directions, and cosine retrieval still works.
- **Causal measures:** CI3 type-subspace ablation equals random (as expected before type
  internalization). CI1, CI2 and word-level is-a are inactive (R = 0).
- **Preservation:** C/D/G 145/141/193 (C/D up, G −4), incumbent 0.9998.

**Decision:** continue O1 as registered.

## b2 — O1, ρ = 1 (first attempt, stopped)

| | G1a | G1b | G1c | G2b | G5 |
|---|---|---|---|---|---|
| no scaffold | .965 | .540 | .520 | .571 | .302 |
| with scaffold | .858 | 1.00 | .998 | .540 | .305 |

- C/D/G: 88/87/182.
- **The shortcut is complete.** The type loss (0.38) is solved through the scaffold input, and
  unscaffolded type accuracy is *falling*. Under the registered schedule, ρ can fall only after the
  unscaffolded gate holds, which the trunk is given no signal to reach: a deadlock.
- G lost 11 points in this boundary.

**Decision:** stop and **reject the first attempt** (b1–b2, 50 updates, kept in
`results/attempt1/`). Register Amendment 2: ρ₀ = 0.5 and replay of 32 sentences per update.
Restart from b0.

---

# Amended run (Amendment 2): ρ₀ = 0.5, replay 32

## b0

Identical to the first attempt's b0 (deterministic).

## b1 — O1, ρ 0.5

| | G1a | G1b | G1c | G2a | G2b | G3a | G4a | G4b | G5 |
|---|---|---|---|---|---|---|---|---|---|
| no scaffold | .958 | .595 | .621 | .000 | .540 | .063 | .50 | .50 | .257 |
| with scaffold | .853 | .949 | .917 | .000 | .524 | .068 | .50 | .50 | .281 |

- C/D/G: 69/71/**200**; incumbent 1.000.
- **Types are now being internalized:** unscaffolded type 0.62 / 0.60 at b1, against 0.55 / 0.56
  at the first attempt's b1.
- C/D (novel constructions) fell to 69/71 while G rose to 200 and incumbent decisions stayed
  exact. C/D is the fragile panel, as in Q3, where ordinary continued training cost it 30 episodes.

**Decision:** continue.

## b2 — O1, ρ 0.5

| | G1a | G1b | G1c | G2a | G2b | G3a | G5 |
|---|---|---|---|---|---|---|---|
| no scaffold | .99 | .72 | .75 | .00 | .53 | .06 | .29 |
| with scaffold | .91 | .99 | .99 | .00 | .54 | .08 | .29 |

- C/D/G: 70/65/183; incumbent 1.000.
- Type internalization continues (0.72 / 0.75); the type probe on h reads 0.75.
- **CI3 was found invalid.** Ablating the LDA subspace changed nothing. The offline check shows
  the between-class directions do carry type (0.40 / 0.16 when ablated), and also identity (G1a
  0.26). Amendment 3 corrects CI3 and adds a variance-matched (PCA) control. The CI3 values for
  b1–b2 are superseded.
- **Geometry:**
  - contextual same-sense and different-sense distances are 0.042 / 0.075. L_id is still pulling
    contextual z onto the word;
  - the effective rank of z over words is 7.2 (up from 4.6–6.4).
- G fell 200 → 183 with 32-sentence replay. I am watching it against the alarm level of 180.

**Decision:** continue O1.

## b3 — O1, ρ 0.5

| | G1a | G1b | G1c | G2a | G2b | G3a | G5 |
|---|---|---|---|---|---|---|---|
| no scaffold | 1.00 | .81 | .80 | .00 | .56 | .06 | .28 |
| with scaffold | .94 | 1.00 | .99 | .00 | .54 | .07 | .28 |

- C/D/G: 116/109/**179** (simple6 86, comp5 93); incumbent 1.000.
- **Type internalization:** 0.81 / 0.80 unscaffolded; the type probe on h reads 0.78.
- **Corrected CI3, the first valid reading:**

  | Ablation | G1a | G1b | G1c |
  |---|---|---|---|
  | type (S_b) | .29 | .35 | .16 |
  | variance-matched (PCA) | .19 | .29 | .22 |
  | random | .99 | .81 | .79 |

  **Types are decodable but have no type-specific causal role:** the dominant variance
  directions carry type and identity together. The trunk's geometry is low-rank: the effective
  rank of z over words is 7.6.
- **G alarm:** G crossed 180. Following the registration, Amendment 4 sets replay to 64
  sentences from b4 on.

**Decision:** continue O1 with Amendment 4.

## b4 — O1, ρ 0.5, replay 64 (Amendment 4)

G1a 1.00 · G1b .85 · G1c .84 (scaffolded 1.00 / .99) · G2a .00 · G2b .56 · G3a .06 · G5 .27.

- C/D/G: 137/135/**164** (simple6 73, comp5 91); incumbent 1.000.
- Types keep internalizing.
- C/D recovered above the parent (137/135), but G fell further under 64-sentence replay.
- CI3 unchanged in kind: the S_b and PCA ablations are equivalent.

**Decision:** continue. One more G reading below 180 triggers the protection step.

## b5 — O1, ρ 0.5, replay 64

G1a 1.00 · G1b .88 · G1c .85 (scaffolded 1.00 / .99) · G2a .00 · G2b .56 · G3a .07 · G5 .30.

- C/D/G: 140/141/**175** (simple6 84, comp5 91); incumbent 0.99995.
- G has been below 180 at two consecutive boundaries, which meets Amendment 4's condition.
- **Diagnosis:**
  - replay preserves what the replay stream covers (incumbents, and C/D, which is now above the
    parent);
  - G is extrapolation, outside that stream;
  - the ontology objectives move the shared trunk along directions G depends on.
- **Geometry:**
  - contextual z is still collapsing onto the word: same-sense 0.027 and different-sense 0.055,
    from 0.27 / 0.36 at b0;
  - the effective rank of z over words is 8.0, slowly rising.
- The unscaffolded types are progressing slowly: G1b gained 0.03 and G1c 0.01 per boundary.
  G1b ≥ 0.95 and G1c ≥ 0.90 are not yet reached.

**Decision:** register Amendment 5 (block-local protection of the parent tensors, using Q3-F's
bases) from b6 on, then continue O1.

## b6 — O1, protection on (Amendment 5)

G1a 1.00 · G1b .91 · G1c .85 · G2b .54 · G5 .30.

- C/D/G: 122/133/173; incumbent 1.000.
- **Protection stops the G loss but does not restore G.** G went 175 → 173 → 175 → 172 over
  b5–b8. Projection prevents further drift along incumbent-sensitive directions, and it cannot
  undo drift already taken (as in C5 and Q3).

**Decision:** continue.

## b7 — O1

G1a 1.00 · G1b .93 · G1c .87 · G2b .56 · G5 .30.

- C/D/G: 116/131/175; incumbent 1.000.

**Decision:** continue.

## b8 — O1

G1a 1.00 · G1b .94 · G1c .87 · G2b .54 · G5 .29.

- C/D/G: 111/134/172; incumbent 1.000.
- **Contextual type diagnosis (dev):**
  - 34% of dev tokens (1,373 / 4,085) are outside the T1 vocabulary; accuracy is 0.77 on them
    against 0.92 on known words;
  - closed classes are 0.95–1.00;
  - the errors are open-class confusions (NOUN↔VERB 214, ADJ→NOUN 96).
- G1c therefore measures typing **unknown** words from form and ±3 context, which is a fair test
  of internalized functional type. The criterion stays.
- **Geometry:**
  - is-a pairs are drifting closer than random concept pairs (0.47 against 0.54), even though no
    hierarchy has been trained;
  - synonyms are closer than random words (0.73 against 0.88): weak emergence through character
    overlap and shared contexts.

**Decision:** continue O1.

## b9–b14 — O1 (one entry per boundary; each inspected before the next)

| b | G1a | G1b | G1c | G2b | G3a | G5 | C/D/G | inc. | type loss | eff. rank z (words) |
|---|---|---|---|---|---|---|---|---|---|---|
| 9 | 1.00 | .948 | .877 | .56 | .07 | .29 | 110/135/175 | 1.000 | .194 | 8.6 |
| 10 | 1.00 | .953 | .886 | .56 | .08 | .29 | 111/135/175 | 1.000 | .176 | 8.7 |
| 11 | 1.00 | .964 | .881 | .54 | .08 | .30 | 113/137/176 | 1.000 | .173 | 8.8 |
| 12 | 1.00 | .975 | .886 | .54 | .08 | .28 | 128/140/176 | 1.000 | .152 | 8.9 |
| 13 | 1.00 | .976 | .895 | .54 | .08 | .29 | 132/141/175 | 1.000 | .145 | 9.1 |
| 14 | 1.00 | .98 | .89 | .55 | .08 | .31 | 127/139/175 | 1.000 | .129 | 9.3 |

- **G1b passed its criterion at b9** (≥ 0.95) and kept rising.
- **G1c is rising slowly**, about +0.005 per boundary, and is within 0.01 of 0.90. The stall
  rule is not triggered: the counter is ≤ 3 and the mean G1 is still improving.
- **CI3 is stable in kind.** The type (S_b) and variance-matched ablations stay equivalent on
  type (G1b .40 / .37) and identity (G1a .43 / .22). Types remain carried by the dominant
  directions, not by a separate subspace.
- **Geometry:**
  - the effective rank of z over words is rising steadily, 7.2 → 9.3, so identity is spreading
    over more directions;
  - contextual same-sense and different-sense distances (0.022 / 0.051) are still collapsed onto
    the word;
  - is-a pairs are closer than random concepts (0.46 against 0.52);
  - synonyms are closer than random words (0.73 against 0.88).
- **Preservation is stable under protection and replay:** C/D/G about 130/140/175; incumbent
  1.000.

**Decision:** continue O1.

## b15 — O1

G1a 1.00 · G1b .98 · G1c .893 · C/D/G 104/129/179 · incumbent 1.000.

**Decision:** continue.

## b16 — O1 → **G1 met**

G1a 1.000 · G1b .987 · **G1c .9001** · G2a .00 · G2b .54 · G3a .07 · G5 .28 ·
C/D/G 112/122/179 · incumbent 1.000.

- **G1 holds after 16 boundaries (400 updates).** Lexical identity is complete, and functional
  type is internalized well enough to type *unknown* words in context at 0.90. The scaffolded
  value is 0.99.
- The contextual-type pass is marginal (0.9001). It must hold again at the end of Stage O,
  because all gates must hold at one boundary.
- **O-P1** (G1 within 8 boundaries; types internalized with a causal type-subspace effect):
  - the timing is **not met** (16 boundaries in the amended run);
  - internalization is **met** for decoding;
  - the **type-specific causal role is not shown**: the S_b ablation does no more than the
    variance-matched ablation.
- **The withdrawal rule cannot fire as registered**, because the scaffolded type gates are the
  scaffold's own answer. Amendment 6 corrects the comparison.

**Decision:** advance to **O2 (definitions)**. The O1 objectives continue at 0.5, and ρ stays 0.5
until the corrected withdrawal rule allows a halving.

## b17–b23 — O2 (definitions); ρ 0.5 held

Each boundary was inspected before the next was run.

| b | G1a | G1b | G1c | G2a | G2b | G3a | G5 | syn / rand words | is-a / rand concepts | route def↔word, ctx↔def | eff. rank z_def | CI1 genus / random | C/D/G |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 17 | .99 | .98 | .88 | .01 | .54 | .09 | .36 | .51 / .73 | .08 / .15 | .11, .12 | 3.1 | −.008 / +.007 | 132/133/173 |
| 18 | .99 | .97 | .86 | .05 | **.60** | .07 | .33 | .55 / .79 | .19 / .42 | .27, .30 | 3.1 | −.037 / −.015 | 127/125/170 |
| 19 | .99 | .94 | .86 | .07 | .58 | .09 | .39 | .62 / .85 | .32 / .61 | .35, .40 | 3.8 | −.053 / −.020 | 92/97/170 |
| 20 | .99 | .96 | .85 | .13 | .61 | .11 | .32 | .61 / .89 | .44 / .75 | .47, .50 | 4.6 | −.063 / −.027 | 64/68/169 |
| 21 | .99 | .96 | .86 | .15 | .58 | .14 | .31 | .58 / .89 | .48 / .79 | .51, .53 | 5.7 | −.076 / −.024 | 100/107/169 |
| 22 | .99 | .96 | .86 | .22 | .61 | .16 | .34 | .58 / .92 | .56 / .88 | .62, .59 | 6.8 | −.079 / −.028 | 105/113/172 |
| 23 | .99 | .96 | .86 | .26 | .59 | .16 | .29 | .57 / .94 | .59 / .94 | .66, .63 | 7.4 | −.088 / −.049 | 89/92/172 |

**Observations:**
1. **Definitions are being acquired.** Definition → word rises 0.01 → 0.26 among all 1,206 words.
   The definition and word routes converge (cosine 0.11 → 0.66), and so do the context and
   definition routes (0.12 → 0.63).
2. **The definition reader uses the genus causally (CI1).** Ablating the word naming the
   definition's category reduces the definition's match to its headword about twice as much as
   ablating a random content word, and the effect grows with training.
3. **Relations emerge from definitions without being trained (reuse):**
   - held-out synonyms (top-10) 0.07 → 0.16;
   - the synonym distance is now far below random words (0.57 against 0.94);
   - is-a pairs sit closer than random concepts (0.59 against 0.94), with no is-a objective.
4. **There was a transient collapse at O2's onset (b17).** All definitions crowded together:
   effective rank 3.1, concept distances 0.08–0.15. They then spread out (rank 7.4 by b23), and
   the absolute distances grew for every pair type. *Scale* is reported separately: |z_def| fell
   12.0 → 5.1, while |z| over words stayed 12.7.
5. **O1 is eroding a little under O2.** G1c fell 0.90 → 0.86 and G1b holds 0.96. The scaffold is
   held because G1 no longer holds unscaffolded (Amendment 6).
6. **G2b (paraphrase contrast)** reached 0.60–0.61 at three boundaries but fluctuates
   (0.58–0.61), so it is not yet stable.
7. **Preservation:**
   - C/D swing widely (64–133);
   - G is stable at about 170 under protection;
   - incumbent 1.000.

   O-P7 (G ≥ 190) is **not met**: the ontology competes with the procedural language in the
   shared trunk.

**Decision:** continue O2.

## b24–b33 — O2 continued → **G2 met at b33**

Each boundary was inspected before the next was run.

| b | G1b | G1c | G2a | G2b | G3a | G5 | syn / rand | is-a / rand | route d↔w, c↔d | rank z_def | CI1 genus / random | C/D/G |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | .96 | .86 | .34 | .59 | .17 | .33 | .58/.95 | .61/.94 | .70, .63 | 8.5 | −.065/−.037 | 90/88/173 |
| 25 | .96 | .86 | .39 | .57 | .20 | .30 | .56/.96 | .66/.95 | .69, .63 | 8.9 | −.094/−.046 | 122/119/174 |
| 26 | .97 | .86 | .48 | .62 | .21 | .34 | .55/.96 | .66/.96 | .72, .66 | 9.7 | −.070/−.037 | 115/119/176 |
| 27 | .97 | .87 | .56 | .60 | .22 | .34 | .55/.97 | .66/.95 | .73, .67 | 9.9 | −.084/−.041 | 114/118/177 |
| 28 | .97 | .86 | .64 | .59 | .22 | .32 | .54/.97 | .68/.97 | .77, .68 | 10.3 | −.067/−.038 | 100/87/176 |
| 29 | .98 | .87 | .68 | .61 | .23 | .30 | .53/.97 | .71/.98 | .76, .68 | 10.5 | −.071/−.035 | 99/80/182 |
| 30 | .97 | .87 | .69 | .62 | .25 | .33 | .50/.97 | .71/.98 | .77, .69 | 10.7 | −.083/−.048 | 87/78/187 |
| 31 | .98 | .87 | .77 | .63 | .27 | .32 | .50/.97 | .71/.98 | .79, .70 | 10.9 | −.072/−.042 | 80/72/187 |
| 32 | .97 | .87 | .79 | .62 | .28 | .32 | .49/.97 | .72/.99 | .80, .71 | 11.1 | −.085/−.049 | 67/67/187 |
| 33 | .98 | .87 | **.81** | **.63** | .27 | .32 | .48/.97 | .72/.98 | .80, .71 | 11.1 | −.085/−.048 | 70/66/187 |

G1a was 0.99 throughout, and incumbent decisions stayed 1.000 throughout.

**G2 holds at b33 (17 O2 boundaries, 425 updates).** Definitions are read as the concepts they
define:
- 81% of core-lemma definitions retrieve their own headword among 1,206 words;
- a synonym substitution is judged closer to the original than a same-type non-synonym
  substitution in 63% of cases, without ever training that contrast. The surface baseline is
  0.50.

**Reuse measured before O3 (for O-P3):**
- held-out synonyms reach 0.27 top-10 from definitions alone (0.05 at the parent);
- synonym cosine distance is 0.48 against 0.97 for random words.

**Other observations:**
- is-a pairs are closer than random concepts (0.72 against 0.98) with no is-a objective. The
  is-a *score* is not active yet (R = 0), so G4 is still 0.5.
- **The CI1 genus effect is stable:** ablating the genus lowers the definition→headword match
  about 1.8 times as much as a random content word.
- **G5 is flat at about 0.32.** Contexts align with definitions on average (route 0.71), but
  sense *selection* does not improve. Contextual z is still dominated by word identity
  (same-sense 0.096 and different-sense 0.138 distances), so G5 is the predicted hard gate.
- **Preservation:** G recovered to 187 under protection, C/D fluctuate (66–122), and incumbent
  decisions stay 1.000.

**Decision:** advance to **O3**. L_syn and L_eq start at 1.0, O2 replays at 0.5, and O1 at 0.5
(type at 0.25).

## b34–b42 — O3 (synonymy and equivalence)

Each boundary was inspected before the next was run. b35 was interrupted by a worker restart before it saved anything, and was re-run from the saved b34 state; runs are deterministic.

| b | G1b | G1c | G2a | G2b=G3b | G3a | G5 | syn / rand | is-a / rand | rank z_def | syn loss (train) | C/D/G |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 34 | 0.98 | 0.87 | 0.73 | 0.68 | 0.34 | 0.34 | 0.45/0.98 | 0.75/0.98 | 12.5 | 2.14 | 71/68/190 |
| 35 | 0.97 | 0.87 | 0.74 | 0.73 | 0.37 | 0.33 | 0.44/0.97 | 0.75/0.99 | 12.7 | 1.40 | 81/72/188 |
| 36 | 0.98 | 0.87 | 0.74 | 0.72 | 0.40 | 0.30 | 0.43/0.97 | 0.76/0.98 | 13.1 | 1.00 | 79/69/191 |
| 37 | 0.98 | 0.87 | 0.73 | 0.74 | 0.42 | 0.34 | 0.41/0.97 | 0.75/0.99 | 13.2 | 0.83 | 79/72/192 |
| 38 | 0.97 | 0.87 | 0.75 | 0.76 | 0.44 | 0.30 | 0.40/0.97 | 0.76/0.99 | 13.3 | 0.73 | 71/69/193 |
| 39 | 0.98 | 0.88 | 0.79 | 0.76 | 0.46 | 0.33 | 0.41/0.97 | 0.77/1.00 | 13.5 | 0.64 | 72/65/193 |
| 40 | 0.98 | 0.87 | 0.82 | 0.76 | 0.47 | 0.30 | 0.40/0.97 | 0.76/1.00 | 13.7 | 0.57 | 72/63/193 |
| 41 | 0.98 | 0.88 | 0.83 | 0.77 | 0.50 | 0.30 | 0.39/0.97 | 0.76/0.99 | 13.8 | 0.55 | 75/72/194 |
| 42 | 0.98 | 0.88 | 0.84 | 0.76 | 0.49 | 0.33 | 0.39/0.97 | 0.75/0.99 | 13.7 | 0.47 | 67/65/194 |

Incumbent decisions stayed 1.000 throughout.

**Observations:**
1. **Held-out synonymy rises 0.27 → 0.50 top-10 under L_syn** (only training pairs are taught).
   The held-out synonym distance falls 0.45 → about 0.40, while random words stay at 0.97.
2. **The paraphrase contrast rises 0.63 → 0.76** without ever being trained. The learner
   increasingly treats a synonym substitution inside a definition as preserving meaning, and a
   same-type non-synonym substitution as changing it.
3. **Both O3 measures are flattening** (G3a +0.01 per boundary, G3b flat since b38). The training
   synonym loss keeps falling, so trained pairs are fitted faster than the relation generalizes.
4. **Accessibility:** G2a dipped to 0.73 at O3 onset and recovered to 0.84. G1b holds 0.97–0.98;
   G1c 0.87–0.88 (G1 is not holding).
5. **Preservation:** G rose to 194 (simple6 recovering), C/D 63–81, incumbent 1.000.

**Decision:** continue O3. The stall rule will apply if the G3 mean stops improving.


## b43–b51 — O3 continued → **G3 met at b51** (Amendments 7–8)

| b | G2a | G3a (registered) | G3a_dom | G3a_minor | G3b in-dict / all | G5 | syn / rand | C/D/G |
|---|---|---|---|---|---|---|---|---|
| 43 | 0.87 | 0.51 | — | — | — / 0.77 | 0.32 | 0.39/0.97 | 64/61/194 |
| 44 | 0.87 | 0.52 | — | — | — / 0.79 | 0.34 | 0.39/0.97 | 63/58/194 |
| 45 | 0.88 | 0.52 | — | — | — / 0.78 | 0.29 | 0.38/0.97 | 64/63/195 |
| 46 | 0.91 | 0.52 | 0.70 | 0.30 | — / 0.78 | 0.30 | 0.38/0.97 | 66/66/195 |
| 47 | 0.91 | 0.53 | 0.72 | 0.30 | — / 0.78 | 0.32 | 0.38/0.97 | 69/67/195 |
| 48 | 0.91 | 0.54 | 0.71 | 0.32 | — / 0.79 | 0.34 | 0.38/0.98 | 72/68/195 |
| 49 | 0.91 | 0.55 | 0.72 | 0.35 | — / 0.79 | 0.33 | 0.37/0.98 | 69/66/195 |
| 50 | 0.93 | 0.55 | 0.73 | 0.34 | — / 0.79 | 0.33 | 0.37/0.97 | 67/64/197 |
| 51 | 0.93 | 0.57 | 0.73 | 0.36 | 0.88 / 0.79 | 0.32 | 0.37/0.98 | 69/63/197 |

G1a stayed at 0.99, G1b at 0.98–0.99 and G1c at 0.88; incumbent decisions stayed 1.000.

**Two diagnoses, each made on dev before the boundary it affected:**
- **b45 (Amendment 7):** held-out synonymy is 0.70 for pairs sharing the dominant sense and 0.28
  for minor-sense pairs. An isolated word sits on its dominant sense, so minor-sense synonymy is
  O5's competence. It moved to the G5 gate.
- **b50 (Amendment 8):** the paraphrase contrast is 0.87 when both words are in the taught
  dictionary, 0.65 when one was never taught, and 0.93 when the substitute truly shares the
  dominant sense. Some items are generator errors ("mind → head"). G3b is now scored over the taught
  dictionary.

**What the originally registered measures read at b51:**
- G3a 0.57 against its 0.60 criterion;
- G3b 0.79 against 0.80.

Under the original gates O3 would not yet have passed. The report states this.

**G3 holds at b51 (18 O3 boundaries):**
- **Synonymy:** for a held-out pair sharing the words' dominant sense, the partner is in the
  top-10 of 1,206 words 73% of the time.
- **Conceptual equivalence:** a synonym substitution inside a definition is judged
  meaning-preserving against a non-synonym substitution 88% of the time, never trained.

**Accessibility:** definition → word is 0.93, its best so far, so O3 consolidated O2 instead of
eroding it.

**Preservation:** G 197, at the parent's level again; C/D 63–72; incumbent 1.000.

**Decision:** advance to **O4 (hierarchy)**. L_isa starts at 1.0, with every earlier objective in
replay.


## b52–b68 — O4 (hierarchy) → **stall at b68**

Each boundary was inspected before the next was run.

| b | G2a | G3a_dom | G3b | G4a | G4b | G5 | CI1 is-a: genus / random | CI2 shift: genus / random | word-level is-a | is-a loss | C/D/G |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 52 | 0.94 | 0.75 | 0.85 | 0.57 | 0.68 | 0.35 | +0.004 / +0.014 | +0.020 / -0.013 | 0.50 | 0.679 | 71/64/197 |
| 53 | 0.95 | 0.77 | 0.86 | 0.67 | 0.76 | 0.32 | -0.036 / +0.024 | +0.079 / +0.012 | 0.57 | 0.525 | 71/65/197 |
| 54 | 0.96 | 0.77 | 0.86 | 0.69 | 0.81 | 0.31 | -0.074 / +0.011 | +0.119 / +0.024 | 0.60 | 0.384 | 70/64/197 |
| 55 | 0.97 | 0.76 | 0.86 | 0.69 | 0.82 | 0.33 | -0.074 / +0.013 | +0.135 / +0.029 | 0.63 | 0.328 | 70/66/197 |
| 56 | 0.97 | 0.76 | 0.87 | 0.73 | 0.83 | 0.33 | -0.103 / +0.026 | +0.185 / +0.036 | 0.60 | 0.266 | 70/64/199 |
| 57 | 0.97 | 0.76 | 0.85 | 0.72 | 0.84 | 0.32 | -0.118 / +0.019 | +0.222 / +0.070 | 0.61 | 0.241 | 67/64/199 |
| 58 | 0.97 | 0.77 | 0.85 | 0.74 | 0.85 | 0.32 | -0.147 / +0.009 | +0.229 / +0.053 | 0.63 | 0.213 | 67/63/197 |
| 59 | 0.97 | 0.77 | 0.84 | 0.74 | 0.85 | 0.30 | -0.131 / +0.012 | +0.258 / +0.075 | 0.63 | 0.188 | 63/59/197 |
| 60 | 0.98 | 0.77 | 0.84 | 0.76 | 0.86 | 0.34 | -0.136 / +0.006 | +0.262 / +0.074 | 0.64 | 0.169 | 60/55/197 |
| 61 | 0.97 | 0.77 | 0.84 | 0.76 | 0.85 | 0.30 | -0.165 / +0.017 | +0.295 / +0.084 | 0.65 | 0.150 | 63/57/197 |
| 62 | 0.97 | 0.78 | 0.85 | 0.75 | 0.86 | 0.33 | -0.171 / +0.009 | +0.318 / +0.087 | 0.66 | 0.153 | 62/57/197 |
| 63 | 0.98 | 0.79 | 0.84 | 0.76 | 0.87 | 0.31 | -0.204 / -0.006 | +0.318 / +0.084 | 0.65 | 0.133 | 60/55/196 |
| 64 | 0.98 | 0.78 | 0.84 | 0.76 | 0.87 | 0.33 | -0.195 / +0.008 | +0.360 / +0.096 | 0.66 | 0.125 | 61/55/196 |
| 65 | 0.98 | 0.78 | 0.85 | 0.75 | 0.86 | 0.36 | -0.207 / +0.004 | +0.351 / +0.086 | 0.66 | 0.117 | 61/55/196 |
| 66 | 0.98 | 0.80 | 0.84 | 0.76 | 0.88 | 0.36 | -0.203 / -0.000 | +0.361 / +0.089 | 0.66 | 0.119 | 60/55/196 |
| 67 | 0.98 | 0.81 | 0.84 | 0.77 | 0.87 | 0.35 | -0.215 / -0.005 | +0.389 / +0.097 | 0.66 | 0.112 | 55/52/196 |
| 68 | 0.99 | 0.79 | 0.83 | 0.76 | 0.86 | 0.31 | -0.250 / -0.019 | +0.390 / +0.101 | 0.64 | 0.115 | 58/52/196 |

G1a stayed 0.99–1.00 and G1b 0.99–1.00; G1c stayed 0.88–0.89. Incumbent decisions stayed 1.000.

**Observations:**
1. **Hierarchy is read from definitions, causally.**
   - **CI1:** ablating the genus word lowers the true parent's is-a score (−0.25 at b68), while
     ablating a random content word does not (−0.02).
   - **CI2:** substituting the genus word moves the predicted parent toward the substituted
     concept (+0.39, against +0.10 for a random word).
   - Both effects grow throughout O4.
2. **Transitivity emerges:** 2-hop pairs, never trained, reach AUC 0.86–0.88 and pass G4b.
3. **Is-a transfers from definitions to words:** scoring is-a on the isolated *words* of
   monosemous concepts reaches AUC 0.65, while only definition-level is-a is trained.
4. **Accessibility without training:**
   - the S3 rule removed L_syn and L_eq entirely at b56 (after G3 had held for 6 boundaries);
   - 12 boundaries later, G3a_dom reads 0.79–0.81 and G3b 0.83–0.85;
   - G2a rose to 0.99.
5. **G4a (held-out direct edges) stalls at 0.75–0.77** against 0.90. The stall rule fired at b68.
6. **Preservation:** G 196–199; C/D 52–71, below the parent and drifting; incumbent decisions
   1.000.

**Diagnosis (dev, at b68):**

| Is-a edges | n | AUC (direction / relatedness) |
|---|---|---|
| training | 561 | 0.995 (1.000 / 0.990) |
| held-out, parent named in the child's definition | 65 | 0.742 |
| held-out, parent not named | 105 | 0.753 |
| held-out, parent seen as a parent in training | 99 | **0.842** |
| held-out, parent never a trained parent | 71 | **0.640** |

The training edges are fully fitted. Naming the parent makes no difference, and seeing the parent
as a category does. The relation map R has memorized the trained edges and learned *which
concepts are categories*. It does not yet place a concept under a category it has not seen used,
even though the definition reader demonstrably uses the genus word (CI1, CI2).

**The bottleneck is the relation map's generalization, not definition reading.**

**Decision:** per the registration, **Stage O stops at b68** for diagnosis and amendment. The
learner is not advanced past a stalled gate.
- The lineage state is saved as `state/anlu_o_b068`. It is **not** promoted; `q1_b100` remains
  canonical.
- The candidate amendment, not executed, is in the report.


## Controls, b0–b59 (C-shuffle, C-frozen)

Both controls were run to b59 under the identical procedure. The full table is in REPORT §5.

### C-shuffle

**Wrong definitions, true lexicon.** The shuffled learner passed O1–O3 *sooner* than the
canonical one (O3 at b43 against b51).
- G2a reached 0.94, so G2a certifies an association, not comprehension.
- Synonymy is mostly structural: synonyms share a definition target.
  - Content contributes, paired over the same 558 queries:
    - b33: 0.27 against 0.21 (z = 3.2);
    - b25: 0.20 against 0.14 (z = 3.1).
  - That is about a quarter of the pre-O3 gain.
- The paraphrase contrast barely depends on the definitions (0.81 against 0.84).
- **Hierarchy does depend on them:** 0.58 / 0.66 against 0.74 / 0.85 at matched time in O4, and
  still 0.60 / 0.70 at b59 after twice the O4 training.
- Procedural loss is larger: C/D 29/29.

### C-frozen

**Frozen trunk.** Identity is readable (G1a 0.98), but unscaffolded type is not (G1b 0.60).
- With the scaffold, type reads 1.00: the heads read the scaffold input.
- The learner never left O1, and its stall rule fired on G1 at b59. Its G2–G5 failures follow
  from the gate, not from tested inability.
- Procedure is fully preserved (C/D 142/141).

### What this changes

- **What the O1–O3 gates certify.** They certify identity, type, association and structural
  synonymy. Definition comprehension is shown only where content is needed: in the hierarchy and
  in the genus interventions.
- **A content-sensitive definition gate (G2c, held-out new definitions) is added to the
  Amendment 9 proposal.**
