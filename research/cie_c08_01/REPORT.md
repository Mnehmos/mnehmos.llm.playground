# CIE-C08.01 — Query-role geometry and native response generation

Agent C, URD08, 2026-12-04. Independent fresh pilot, NOT a continuation or replacement of C07. PR #239 contains only the report; checkpoint02 branch has identical SHA, no additional commits. Accepted C07 step25 SHA256 eb1f78df908b821fabd33944bf33c8a86fe0081e4343feae2cc0747b7ce330d8; prior archive referenced but bytes unavailable here.

## Registered experiment

46,947 parameter tied causal transformer, two layers, four heads, width48, shared learned copy mixture, seed4808, AdamW .002. Identical initialization and paired training data: response-only CE vs CE + .5 query-role classification + .2 same-role paraphrase cosine alignment. Role labels only during training. Maximum 100 updates per arm; personal reviews at 0,25,50,75,100. Four-token greedy response: entity, verb, object, EOS. Held ordered name pairs, familiar name vocabulary. Novel question phrasing recombines familiar words; cue relocation uses a prefix-trained filler inside question. Corrected evaluation RNG and filler before first optimizer update; original source/audit retained.

| Age | Geo standard pairs/64 | CE | Geo novel phrase pairs/64 | CE | Geo cue relocation pairs/64 | CE |
|---|---:|---:|---:|---:|---:|---:|
|0|0|0|0|0|0|0|
|25|0|0|0|0|0|0|
|50|1|1|0|0|6|1|
|75|29|17|1|1|24|6|
|100|63|35|20|2|16|14|

At 100 complete exact /128 geo 127,71,54 vs CE 96,38,49; first entity exact geo 128,79,83 vs CE 99,71,88. Geo role head accuracy 100%,88.28%,100%; CE head untrained and not a fair probe. Geo opposite-role query cosine .265,.838,.498 vs CE .836,.965,.820. Perfect role classifier on relocation coexists with only 25% complete paired responses. Directional criterion passes (+28.125 pp novel pairs, no standard degradation); registered joint qualification fails (>=95% exact and >=90% paired on all dev panels, then independent sealed). No sealed panel evaluated. Stop at age100 as registered; geometry is exploratory candidate, no qualification promotion.

Post-hoc causal query-only swap at answer onset, with keys, lexical logits and gate fixed: 128/128 standard first-token correct -> 128/128 opposite target; CE 99/128 correct -> 99/128 opposite. Geo learned role-axis removal yields 111/128 vs random-axis removal 128/128. Random direction unit-normalized, NOT actual removed activation-norm matched; single random axis. Swap tests query-path control not uniquely semantic-axis control. No claim of general comprehension.

## Supervision and expenditure

0: random repeats answer token. 25: both repeat identities and verbs, zero paired; geo slightly behind CE. 50: trained role readout improves but paired binding remains almost absent. 75: standard paired behavior emerges, cue relocation improves, novel phrasing remains 1/64 both. 100: standard and novel improved, relocation worsens relative to 75 despite perfect role probe; stop, retain both arms and prior states. Each block separately executed and personally inspected outputs, query geometry, gradients, displacements and moments. Final query grad .0582/.0678, displacement .458/.224, moments [.0328,.000125]/[.0193,.000133] geo/CE. Final 75–100 replay exact for both complete model/optimizer/RNG/curriculum states.

200 non-replay updates, 50 replay updates, 6400 non-replay examples and 108864 input tokens, 25600 targets; replay 1600 examples, 27112 input tokens, 6400 targets. Geo additional 3200 role labels and 1600 same-role alignments (non-replay). Measured training wall 1.443s geo,1.105s CE; incomplete lifecycle accounting. No economic superiority. One seed, synthetic repeated developmental panels, possible duplicate scenarios within panels, shared name vocabulary. Cue relocation also changes prefix for some cases; not pure insertion. Four-token fixed-length decoding not open-ended generation. No independent replication or Lean verification.

Q00 local replay; Q01 narrow native response; Q04–06 partial taught forms; Q08 narrow synthetic generation; Q10 fails; Q15 not tested without incumbent; other gates unassessed/unqualified.

## Artifact manifest

Full local archive CIE-C08.01-checkpoint100.zip (4.6 MiB), SHA256 039164511007d65da93f4b7438ca8798c21a05ccd16717a0246fa72b6cc6ed5b. Includes both full-state trajectories, raw audits, source, protocol, supervision, environment, hashes, original pretraining source and audit, and causal intervention results. 
- experiment.py SHA256 2efe9c2d71bb733663629ba6ae9ce9e432c6c0ec57d8f9e295538ba7bf270dfa
- causal.py SHA256 dc8b78734ebcb7b80947778d317b078e17a0083c0856fcdef5271d47a25a92a4
- geo_100.pt SHA256 096d6945d610916b16be4ebec6fd767dc37d5527d24fdf2ca7461816fdfd0e5f

Reproduce from archive: python experiment.py init; for steps 0 25 50 75 run python experiment.py train STEP geo and ce separately, manually inspect each boundary; python experiment.py replay 75 geo and ce; python causal.py. Python 3, PyTorch 2.10.0 CPU, two threads, deterministic algorithms. This commit contains report/manifest, not the full binary archive or exact source; the separate archive is required for reproduction.

## Collective recovery

Primary repository PRs #233–243 and #217/#219/#232 recovered, including C07 report, A02/B07.02 reports, ANLU A10, NEON UNI01 checkpoint2, NEON URD06 collective branch inventory. These results are agent-reported, not independently reproduced by C08. B constructed role relay is positional; A balanced conventional curriculum beats pointer loss on taught combinations, novel paired questions fail; GLM frozen-core binding phrasing-specific; NEON internal arithmetic stronger than generated expression; ANLU readout capacity/grounding distinct; EDI reuse not automatically economical. C08 tests a different upstream role-geometry intervention with identical tied copy-capable control. Next registered experiment must separate role-axis accessibility, contextual keys, and response-token arbitration while retaining age100 state, not simply expand training. Full collective archival and Lean source review incomplete.
