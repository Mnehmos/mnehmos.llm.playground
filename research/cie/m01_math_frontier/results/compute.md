| Phase | runs | train_cpu_s | panel_cpu_s | score_interp_cpu_s | score_extrap_cpu_s | questions_scored | total CPU-h |
|---|---|---|---|---|---|---|---|
| smoke | 1 | 170 | 7 | 16 | 5 | 7,100 | 0.06 |
| grid | 9 | 7,843 | 706 | 1,090 | 0 | 100,800 | 2.68 |
| p1 | 16 | 27,208 | 1,072 | 14,346 | 3,845 | 1,136,000 | 12.91 |
| p2 | 8 | 13,777 | 936 | 12,176 | 3,353 | 568,000 | 8.40 |
| p3 | 3 | 27,691 | 238 | 6,607 | 1,672 | 426,000 | 10.06 |
| **all runs** | 37 | 76,690 | 2,961 | 34,235 | 8,874 | 2,237,900 | 34.10 |

Data generation (sum of per-shard wall seconds, 4 worker processes): 7,358 core-s = 2.04 core-h.
Calibration (Phase 0): 18 configurations × 60 CPU-s of training plus decode timing.
Excluded: work lost to the interruptions in `runs/interruptions.jsonl` (killed evaluations and the restarted p1_L_2M s0 training), the discarded first generation attempt, and tests.
