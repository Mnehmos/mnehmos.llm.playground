# CIE-M01-S: branch evidence, partial execution
Status: independently generated structural surrogate, not the official DeepMind benchmark; equal difficulty unverified. Official archive/raw source/PyPI DNS failed in execution runtime. Upstream module definitions were accessible through the GitHub connector. No published baseline score cited. Registration commit 93e5c55820ed7da47c498edcf0429e66261cf6fb preceded benchmark training. Local source registration 650fd04e42407e3da9a5dc8addf6cbac98117fa9; local results commit add038a3183d2cc4494c34ae0281f701cd6db026. The exact source, data, logs and weights were archived in the conversation download CIE-M01-S-research-package.zip, SHA256 234384f4cb55cf2a6491af6b5cd43c47ed81d5d68cd313d264177242bb2a11a4. They are not present in this GitHub branch; stable repository-side artifact access remains unresolved.

| Split | Modules | Questions | SHA256 |
|---|---:|---:|---|
| train | 56 | 168000 | 1d1ecdd63bf399dcf42c81ab642d24f4236f79fd9c019d21e9cacaaef9423417 |
| dev | 56 | 56000 | 48623ed190933ce1d7e8bc96e87b1f2df2aef366ddfe02249960066fcbfca975 |
| interpolate | 56 | 56000 | 03829b5ecd954807c2679e09aa7fd31ae28c2b79cd1f7477a455b2c1b86515dd |
| extrapolate | 15 | 15000 | 969e7907258e396a2dfa0d53abcd315c5bd1b56c48af9646cb4f77d68f36e194 |
| smoke_extra | 15 | 60 | ea2be747a267677fd69a6f57083ebb82035d8950246450c367d68c90c4d9248b |

Total 295060 distinct questions, generation 3.222245180000016 seconds. Exact question hash disjointness, tokenizer round trips, analytic parameter counts, deterministic three-update replay passed; independent semantic label audit outstanding. Seed 901 synthetic throughput preflight at four sizes, T/L K=1/8: completed. Seed 987 determinism twice: completed, 17 identical tensors.

| Parameters T/L | +D params | T synthetic examples/wall s | L(K=8) synthetic examples/wall s |
|---:|---:|---:|---:|
| 106320 | 126880 | 613.4096251344014 | 149.36334620504067 |
| 513216 | 562560 | 356.4347613000009 | 54.5656482997898 |
| 1911168 | 2009856 | 124.06686211343556 | 15.664055998501446 |
| 7361280 | 7558656 | 28.760874396727687 | 4.910955886108601 |

Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SymPy 1.14.0, CPU quota 4 cores, memory 4294967296 bytes, no CUDA, two Torch threads. Synthetic batch 4, 96 tokens; one timed step after warmup, not benchmark throughput.

Smoke T seed 500, 106320 parameters, LR .001, intended training CPU budget 40s: interrupted by tool timeout. Last saved update 800, 20.729151826999914 training CPU seconds, checkpoint SHA256 86e799b1929d3bc86a3549c907ff5958295fd16b61e6716f9ac79f8899387bde. No dev evaluation completed at update 800. Best logged dev update 600, 20/224 = 0.08928571428571429, training CPU 15.444124661999961s. Eight checkpoints retained outside Git, manifest SHA256 5d0acaa76a04573ddf1cc42db75ebd720bf6588ae79f3edb9f993feb7dff1189. Exact total compute/wall time unavailable after timeout.

Real log excerpt:
```
{"event": "checkpoint", "update": 600, "loss": 2.2016756534576416, "dev_macro": 0.08928571428571429, "train_cpu_seconds": 15.444124661999961, "tokens_per_training_wall_second": 53354.43957408208, "checkpoint": "update-600.pt"}
{"event": "checkpoint", "update": 700, "loss": 1.9805043935775757, "dev_macro": 0.0625, "train_cpu_seconds": 18.03277394399991, "tokens_per_training_wall_second": 47271.52399773425, "checkpoint": "update-700.pt"}
Command failed because it timed out.
```

Exploratory post-hoc interrupted smoke diagnostic, checkpoint 600: 1/60 (0.016666666666666666), only place_value_big 1/4, separate smoke_extra set. Not final exam and not a completed run. No Phase 1–3 training or main interpolation/extrapolation scores, no frontier.

Limitations: simpler templates and compositions, differing entropy and class balance, exact-text not semantic de-duplication, label audit outstanding, measurement shift in magnitude not unit families. Registered 128-output-token cap shorter than some references (max dev 188, interpolate 185), artificial ceiling; no post-registration metric change. Evaluation overhead and missing resume CLI must be addressed under prospective protocol amendment. Final full exams not scored. Phase 3 selection by dev, not extrapolation; +D not exact Abacus. No evidence of architecture superiority. No merge requested.
