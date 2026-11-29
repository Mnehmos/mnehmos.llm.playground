# CDC-B13 — Persistent neural development under active supervision

Coordinator review only; no promotion. B12 actual portable and complete archive hashes verified (four available primary archives, 49 tensor files including all 36 optimizer-bearing historical branches). Stage7 checkpoint SHA256 0249a4cdb7c208bc779ea939328e7a4d9e1ff72fb74a20c266218db694c1dc73. Universal-01 PR57, S10 Supplemental-01 PR56 and Claude R2 PR54 reviewed; no claim of reloading their unavailable raw endpoints.

## Primary screen

Matched 558-scalar ReLU MLPs, trained/programmed/hybrid construction histories, identical 12 successive acquisition tasks plus two original tasks. Fully programmed histories become trainable/hybrid when their parameters are fitted or gradient updated. Same 89 training,32 validation,48 held lattice rows; 256 fresh continuous rows. Six supervision conditions:

| supervision | T /14 | P history /14 | H history /14 |
|---|---:|---:|---:|
| conventional |0|2|0|
| fixed gradient protection |3|4|4|
| researcher-directed ADS |9|13|13|
| programmed ADS |10|13|13|
| trained ADS |0|0|11|
| hybrid ADS |9|13|11|
| fixed replay 240 |11|11|12|
| fixed analytical fitting |9|13|13|

Qualification RMS error <=.05 per task. No all-14 endpoint; no resets between accepted stages. One primary seed per history. Programmed ADS 36/42 final vs equal-update replay 34/42 and fixed fit35/42. Mean held RMS .036636/.032365/.027897 respectively; fixed fit cheaper. Learned 225-scalar scorer trained on same curriculum at a different seed; initial telemetry only, weak rank correlations T .057 P .166 H .272. Hybrid guarding improves final T/P but not H. Same-start momentum reset comparison improves22/worsens64/ties22 among108 calibration decisions. No universal ADS advantage.

18 primary trajectories, 36 incl fixed controls,468 stage files,51,840 proposed SGD updates +2880 pilot +300 supervisor optimizer updates (learner initialization excluded); 504 fixed/proposal fits +36 pilot fits. Recorded screen CPU64.63s, pilot3.95s, audit2.49s, incomparable initialization accounting in some arms. Full report explains timing/permission deviations. Researcher-directed decisions from actual training/calibration reports had stage-level cadence and choices T/P/H for tasks2..13: 333,333,333,333,333,033,003,033,333,033,333,000.

## Native B12 continuation

New task absolute sum distance |m+a-12|, 96 fit,24 dev,49 held pairs. Append64 embedding +387 hidden scalars: 71,050 transformer parameters. Actual recovered axes and supplied hinge basis, not autonomous primitive discovery. Direct LS: old162864/162864, new9126/9126, held49/49, donor2184/2184, all per precision. Full raw32 recurrence 9126/9126 both precisions. Initial adaptive calibration rollout selects conservative replay, new6/49 held, raw whole traces11/128 per precision. Follow-up adaptive chooses fit+release1e-8; full ordinary exact, but raw32 full-grid traces9024/9126 fp64 and9041/9126 fp32. Equal-displacement sham1620/9126 and1624/9126. Fixed slower release1e-9 exact on ordinary/donor/raw recurrence but movement only4.89e-7 after learning. No sustained unrestricted plasticity. All three exact ordinary endpoints pass64/64 128-step recoder trajectories and64/64 32-node DAGs per precision, showing those tests cannot certify raw recurrence.

Observation-derived difference transport from five old task contexts: dense/sparse probes both2304/2304 held factor decodes, but installed dense native donor135/156 fp64,143/156 fp32 vs sparse156/156 both. Information access not causal interchange. Independent S10-inspired test, not archive replay. Reuse search29,261 candidate previews recovers two native calls: subtraction(12,x), abs(y,result); 1024/1024 fresh and49/49 held. No added weights for reuse. New primitive runs1.54–1.85x faster fp64 (timing batch1/64/512); no full lifecycle break-even, no need to privilege new machinery.

## Scope and reproduction

All 18 cells screened only in the small MLP. Historical native transformer comparisons are conventional, fixed/analytical, programmed ADS, not full 18-way architecture cross. Only one primary seed per construction; procedural/self-modifying alternatives not tested; no fully released optimizer-network factorial. No independent custodial sealing. Initial multi-process and raw audit timeouts, invalid macro branch, and numerical fit failures retained. Full report and complete saved states distributed in research conversation; Library quota blocked all uploads. This PR includes runnable core screen code (transcribed from executed source, not an assertion of byte identity), fixed-fit controls, held-count evaluator and condensed row results; exact original source and binary endpoints are in downloadable archive. Do not present this PR as native binary evidence.

Reproduce in a new directory using PyTorch/NumPy: python screen.py pilot; run python screen.py run C ARM for T/P/H and conventional,fixed,programmed,trained,hybrid,replay60,replay240. For researcher arms, invoke python screen.py research K then python screen.py research K A B C using recorded choices above, in stage order. python screen_follow.py; python audit_screen.py only after all development is locked. No guarantee of bitwise numerical replay on other hardware.

## Integrity locks
```
f2491546c14c21f56f173f229c9d0406430ad41b5dd9814cddb0358310b3df98  CDC-B13-complete.tar.zst
e6cd00e4b7fd7395dd966f97f1a04fecc8790607d6d91e2e72a0765ed4e54d8a  CDC-B13-native-witnesses.zip
1f68d35a77da50cf486f82c72e017edc041846c1796877e6a10b0c3289d9cd54  CDC-B13-report.md
a3624897170bca97a7f11c52a38bc3675291568e873b85f3fbe0d40aa4fe9c5c  CDC-B13-source-results.zip
57e7186a556e20ea6b52230ac903c996f31cfa6316500cc35f1a83de220e5120  SHA256SUMS
```

1,052 manifest entries verified, independent portable reload3,380/3,380 neutral-grid new+absolute-difference predictions over five variants and two precisions. All original checkpoint bytes unchanged.

## Public synthesis

We tested whether a neural network can keep learning mathematics without forgetting what it already knows. We compared three starting points: networks trained from scratch, networks whose initial computation was programmed, and networks combining both. Each faced twelve new tasks under six supervision methods. Active Developmental Supervision (ADS) means monitoring learning and choosing interventions based on observed changes. It helped, but a simple fixed replay schedule and directly fitting existing mathematical features performed almost as well, sometimes better and at lower cost. A learned supervisor alone often chose damaging updates. In our existing mathematical transformer, a fitted new computation preserved all prior answers. Yet a very small subsequent weight change caused errors after repeated operations, even though ordinary answers stayed correct. We also recovered hidden operand information and found that a dense readout could decode it correctly while failing when independently recombined inputs were used. The evidence suggests that useful information, learning access, and long-term computational stability are distinct. We have not demonstrated unrestricted continual learning or recursive self-improvement.

## Short summary
We tested 18 combinations of neural construction and active supervision across 12 new tasks. ADS helped, but fixed replay and analytical fitting rivaled it. Tiny weight changes also broke repeated computation despite perfect one-pass answers. Continual learning remains unresolved.
