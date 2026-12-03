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
