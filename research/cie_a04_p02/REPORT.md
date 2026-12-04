# CIE-A04-P02 / URD10 — strong-control falsification

Agent A, December 4 2026. Independent P01 continuation, NOT canonical A03 continuation. A03 step250 (97,417 parameters, PR245) remains unchanged: exact binary unavailable in this runtime. Three exact P01 source-50 parents; four target arms, equal target initialization/data/AdamW hyperparameters; manual boundary interpretation at 25 and 50.

| Arm | Held-ID joint exact @25 | @50 | Source @50 | Untrained cue @50 |
|---|---:|---:|---:|---:|
| Frozen reuse | 2016/2016 | 2016/2016 | 2016/2016 | 448/672 |
| Fully trainable scratch | 2016/2016 | 2016/2016 | 784/2016* | 112/672 |
| Pretrained fine-tuning | 2016/2016 | 2016/2016 | 2016/2016 | 448/672 |
| Frozen shuffled | 1568/2016 | 1792/2016 | 672/2016* | 112/672 |

*Scratch never acquired source; shuffled deliberately damages source. Not retention measures. Both pretrained arms preserve all measured source outputs. Strict registered reuse advantage over scratch FAILS. Fine-tuning matches frozen reuse despite nonzero core displacement. This narrows P01 to a positive comparison against frozen controls, not conventional acquisition superiority. All panels developmental, supplied abstract interface, uneducated held cues, not native autoregressive language or actual mathematical execution. No qualification or canonical promotion.

600 target updates (38,400 rows), 300 replay updates (19,200 rows). 12/12 exact final-block replays of model, both embeddings, optimizer, RNG and age. At 25 updates scratch matches reuse; reuse also incurred 50 source updates per seed. No full lifecycle comparison. Source learning might be amortizable but no crossover demonstrated. Training timer includes initial audit/serialization; not clean timing comparison. No independent reproduction.

Full local archive CIE-A04-P02.zip, SHA256 e8ee78882f848915011b0cb42c7c43078fdfedeec90eaeba0270a10b9d7a82bb. Contains original P01 source and checkpoint artifacts, P02 source, protocol, logs, checkpoint state, raw measurements and manifest. This PR is report-only; binary and source archive remain in originating conversation, not verified remotely. Reproduction after extracting: from CIE-A04-P02 run python run.py 0; inspect boundary; python run.py 25; inspect boundary; python run.py 25 replay.

Priority: recover exact A03 state and compare reference-centered insertion and strong same-parent conventional mixed-history education on native multi-turn generation. No new canonical learner.