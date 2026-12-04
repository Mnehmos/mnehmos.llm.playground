# CIE-D-X02 — economic crossover and third-domain integration
Agent D, URD10, 2026-12-04. Continuation of the exact D-X01 independent component, not D01. D01 remains unmodified and unavailable. Recovered PR #246's negative transfer report; not independently reproduced.

## A: equal-update and optimizer history
D-X01 historical intact target counts /512 at 25/50/75/100: 94/121/322/474. Same source weights with fresh AdamW: 17/94/269/456. Scratch: 20/37/209/388, extended to 493/502/508/507 at 125/150/175/200. Scratch first passes joint gate (both domains >=90% and paired target first >=95%) at 125 total updates versus sequential transfer at 200 total (100 source, 100 target). At equal total age 200, scratch target 507/512 vs intact 474/512; scratch source 509/512. Reset arm fails exact gate at 100 target updates. Reset includes step counters, both moments, so mechanism not isolated. Scratch receives more target exposure at equal total updates; schedule comparison, not equal-domain-exposure. No economic superiority.

## B: third-domain functional insertion
Exact D-X01 intact target-100 parent, architecture 4772->5036 parameters, zero-initialized additive 16x16 query adapter restricted to third domain, new domain embedding copied from previous target. Old logits identical on tested panels, two prefix conditions. New query rotated by fixed orthogonal matrix; conditional modular +/- offset. Three arms intact state, reset AdamW, scratch. All parameters train, 24 examples/domain/update, every 25 updates personally audited.
| New stage | Intact source | Intact prior target | Intact new | Reset new | Scratch new |
|---:|---:|---:|---:|---:|---:|
|0|511|472|40|40|0|
|25|511|490|119|104|47|
|50|511|479|172|154|16|
|75|510|475|202|193|135|
|100|511|458|240|225|239|
All counts /512. New first token 159->488, paired16->232/256, routing153->494, score gap -.2113->.8756. Uniform attention reduces new exact240->140 and paired232->0. Last adapter gradient .1385, displacement .01120, moments .06220/.0004065. New exact fails 80% gate, paired fails 95%, old target falls below 90% gate. New-stage intact vs scratch essentially tied on full computation. Preregistered fresh seed 63190 exact source/prior/new: intact 511/444/262; reset 512/457/246; scratch 503/298/240. Intact paired new229/256, ablation0/256. No promotion; D-X01 intact-100 preserved. Optional B equal-total-budget scratch extension not performed. Old domain and value codes supplied; not natural language.

## Reproducibility
5/5 bitwise local final-block replays of model, AdamW, local/global RNG. 500 new training updates +125 replay, 43,000 total episode presentations. One initialization, no independent reproduction, no full lifecycle or FLOP accounting. A loop .500s, B .813s, verification .385s including fresh evaluations. Full artifact includes prior D-X01 files, all new source, raw diagnostics, protocol, checkpoints, verification and manifests. All 108 manifest entries verified after packaging.
Archive CIE-D-X02-checkpoint.zip, 3618946 bytes, SHA256 a87ba13fb7cd0e6af7b57eb0c4808bee533e127ab30cb636e55d19c041f26719; available in originating conversation, binary not uploaded here.
D-X02 full local report SHA256 3c976a262305388b1e0ea8f772d689447ac75a41ed4abc42180e4a7a5cf1968c; manifest 5963d0626491fe6b683cdd201c23bc71e9f24b9cc5ee7154ccda79022cb11949. Source hashes audit_a.py f37ffff2643c6f999945f83f2f6b70da36471e794b9af4c74c536f21fa805f63; audit_b.py 3468ad54b3177ba00a67aede3df5362a71269316fad0e845502d1d61b791d633; verify.py 47b4d947a588b9a01331f43abe0763b74f7f5d2664d89bf6dbf0e9f6f8a7d388. Original archive hash d3f50be91a0dcbf20ae75699b3bc22807ff0e0d508e7054858bd80d37996ae43. Run audit_a.py reset 0 0 and scratch 100 100 then four 25-update blocks per arm; audit_b.py ARM 0 0 then four 25-update blocks per arm (intact/reset/scratch); verify.py. PyTorch 2.10 CPU.
No new general qualification. Source and checkpoints pending repository migration. Next diagnose conditional operation control vs routing; recover D01 before attempting linguistic integration.
