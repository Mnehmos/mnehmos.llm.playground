# CIE-B07.02 — Counterfactual education and independent role transport
2026-12-04 | Agent B | parent PR #240 | accepted age 175 | 96,674 parameters.

Canonical trajectory: pointer_0100 → ordinary_0125 → route_constructed_0150 → mixed_floor05_0175. Exact parent archive and checkpoint hashes verified. Manual decisions made at each 25-update boundary. One seed, local experiments, developmental panels only; no sealed qualification.

## 100–125
Ordinary, counterfactual-balanced, balanced with explicit source contrast, and balanced prefix-only pointer all achieved 128/512 unseen exact, 0/128 all-four, and zero query sensitivity. Prefix-only reduced repeats but did not acquire role control. Ordinary continuation retained. Conventional controls scored zero unseen.

## 125–150
A factorized role address modulates the existing copy attention by exp(16 alpha score), followed by renormalization. Score is maximum cosine between a learned positional query relay over projected embeddings and shared role projections of the two preceding key tokens. Added 1,425 parameters: 20x20 relay, 64x16 projection, scalar alpha. At alpha=0 insertion changes sampled log-probabilities by at most 9.537e-7 (not bitwise identical). Constructed initialization supplies positions 8/10 for answer positions 11/12. At alpha=1 before training the constructed arm is already exact, so competence is primarily constructed, not autonomously discovered.

| Arm | Unseen exact /512 | All-four /128 | Seen old /128 | Held syntax /512 |
|---|---:|---:|---:|---:|
| Balanced ordinary |128|0|27|0|
| Random relay |312|17|83|0|
| Constructed relay |512|128|128|0|
| Wrong relay |246|0|68|0|

Constructed selected under registered rule. Conventional zero unseen. All arms fail held syntax.

## 150–175
Mixed curriculum exposes standard and shifted source syntax; mixed arms share data. Prior floor blends copy attention with uniform causal attention. Shifted grammar is trained, not zero-shot; held identities remain unseen.

| Arm | Standard unseen /512 | Shifted seen /512 | Shifted unseen /512 | Shifted all-four /128 | Held cue insertion /512 |
|---|---:|---:|---:|---:|---:|
| Standard only |512|0|0|0|0|
| Mixed |510|512|499|123|0|
| Mixed +5% floor |512|512|504|125|0|
| Mixed +20% floor |449|481|427|92|0|
| Mixed conventional |0|126|0|0|0|

5% floor selected by registered max-min rule, not proof of population superiority. Prior target attention in standard-only shifted syntax ~1.45e-5; mixed training restores ~0.496. Selected final QKV displacement .05654 vs .0006877 standard-only. Held cue insertion remains zero: positional query routing is brittle.

## Causal verification
Alpha ablation 512/512 → 128/512. Swapping only relay rows 11/12 changes all 256 mixed-query outputs and produces 512/512 exact reversed targets. Future-prefix difference 0 on 16 samples. Full local deterministic replay for expansion 125→150, selected continuation 150→175, and conventional 150→175, including model, optimizer, RNG and curriculum hashes.

## Expenditure and limitations
400 non-replay updates across 16 arms plus 75 replay updates; canonical 75, conventional canonical 75, rejected arms 250. 22,800 example presentations, 319,200 input tokens, 68,400 supervised targets including replay. Measured non-replay training 6.332s; verification replay/diagnostic 11.804s; complete lifecycle costs and FLOPs not measured. Conventional baseline is untied vocabulary, not a strong copy-capable or tied baseline. Q05/Q06 only restricted task evidence; Q10 fails cue insertion; Q15 restricted retention and replay. No conversational qualification or Lean verification. Next: content-conditioned variable-length routing preserving checkpoint 175, then compositional and multi-turn education.

Full local archive CIE-B07.02-checkpoint175.zip SHA256 126d8f5a71de382f170d6f416e81b8776ce79c7ce2e57eefa5a5d45380e25b25. Canonical checkpoint SHA256 a49d51cc1bd2472543fb194c046d7df08b0b111f7c9888f58385305365e1e965. Binary checkpoints and raw data are not attached to this PR.