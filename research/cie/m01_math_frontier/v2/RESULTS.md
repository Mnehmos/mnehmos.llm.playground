# CIE-M01 v2 — Phase 0 partial evidence

Historical surrogate draft #155 is untouched. Official version 1.0.1 recovered from upstream commit f3b5658cf4fcc5c16751f4e277c0336f404fcbba. Connector verified all 42 destination blob IDs against upstream tree, including LICENSE and setup.py. Source vendored in this branch. No substitute dataset.

Local runtime: Python 3.13.5, NumPy 2.3.5, SymPy 1.14.0, six 1.17.0, absl present, PyTorch 2.10.0+cpu, CUDA False. CPU cgroup quota 400000/100000; memory cgroup limit 4294967296 bytes.

Actual local output:
```
ERROR: Could not find a version that satisfies the requirement mathematics_dataset==1.0.1 (from versions: none)
ERROR: No matching distribution found for mathematics_dataset==1.0.1
Cloning into 'pristine'...
fatal: unable to access 'https://github.com/google-deepmind/mathematics_dataset/': Could not resolve host: github.com
```
Archive download also failed. Connector can read and push source but cannot mount repository files in local compute runtime. Added branch-scoped GitHub Actions compatibility smoke, read-only repository permission, to attempt actual generation remotely. CI result not yet observed at this commit. No patch execution, generated dataset, model runs, registration, extrapolation scores or Pareto frontier claimed. No paper reference score cited.

The requested patch script is present; pristine source retained. SHA256 manifest and diff are workflow outputs if the job executes. Full model engineering and Phase 0 qualification remain outstanding.

## Subsequent retrieval and CI evidence

SHA256SUMS and VENDORED.md now contain all 42 pristine file hashes. Connector-side static patch precondition counts match requested values: SymPy import 1; NumPy object 3; NumPy itemset 2. This does not constitute Python patch execution or a generator smoke test.

Two GitHub Actions attempts failed: [46310175447](https://github.com/Mnehmos/mnehmos.llm.playground/actions/runs/46310175447), job 141494540977; [46310452970](https://github.com/Mnehmos/mnehmos.llm.playground/actions/runs/46310452970), job 141495419904. Both API job snapshots report completed/failure, steps null, logs_url null. Both log fetches returned 404 BlobNotFound. No evidence that checkout or any command executed; cause not established. Workflow updated to verify committed SHA256SUMS and only run on PR open/reopen to avoid repeated failed runs on documentation commits. No CI result for this revised workflow.

Phase 0 is blocked at execution, not source acquisition. No seed, model, dataset generation, throughput or evaluation completed. No registration or frontier; full model source not written. All benchmark exams remain unexamined. Do not infer a numerical result from CI failure. No substitute dataset. Next required capability: run the vendored source in a Python runtime able to access this branch, or restore a functioning CI runner. Exact patch diff is not yet generated because actual Python patch execution was not possible.


## Executed local diagnostics — 2026-11-29

The runtime archive supplied by the user resolved the earlier source-execution blocker. Official patched 1.0.1 generator, no surrogate or pretrained weights. Frozen training data: 67,200 unique questions, 168 shards (56 modules x 3 difficulty regimes x 400). Separate development panel: 11,200 (56 x 200). Combined exact-question uniqueness, ASCII, Q<=160 and A<=30 verified. Shuffle seed 42109. Training SHA256 014000038bc1713118762e77c0d051620ae9f7df0e9a852001f995ad745c165d; dev SHA256 55dd49a61911775145bbac685b32fbdbb680d0d7dcd8981cb3fa14c6f16fa177. Historical generators did not record collision-rejection counts. Final exams not frozen.

Two pre-registration diagnostic runs completed, each random seed 500, batch128, 525 updates, exactly 67,200 distinct official examples in the same order. Pre-LN RoPE, tied character embeddings initialized std .02, AdamW peak lr .001, 20-step warmup, cosine to .1 peak, clip1, fp32, deterministic CPU 4 threads. No mathematical executor.

| Model | Parameters | Initial loss | Final loss | Last100 mean | Dev token loss | Dev exact | Recorded training seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical 6-step smoke | 88480 | 73.3730 | 69.7812 | NA | 67.7336 | 0/11200 | historical |
| Diagnostic 1 block | 88480 | 4.8804 | 1.5639 | 1.6150 | 1.6889 | 740/11200 | 76.79 |
| Diagnostic 3 blocks | 244160 | 4.9599 | 1.4798 | 1.5456 | 1.6161 | 755/11200 | 227.76 |

Module-conditioned training-answer majority reference: 770/11200 (module labels are extra information not provided to neural models). Both neural diagnostics are below that reference. Neither qualifies as a quality broad mathematics model. No extrapolation evaluated.

Mask/target/EOS checks passed. 8 uninterrupted vs 4+restore+4 updates: bitwise equal model, optimizer and scheduler states. RNG states saved/restored but not explicitly compared. Full dev exact scoring used causal teacher-prefix next-token argmax equality including EOS; direct greedy decode with 32-token cap confirmed identical correctness indicators on 128 seeded dev questions per diagnostic (10 and 11 correct). Two interrupted commands; 19 uncheckpointed deep-model updates replayed with identical logged losses. Checkpoints atomic every 25 updates; chunk <=100 updates.

Checkpoint SHA256:
- diagnostic.pt dce3f65abcb5d02a90342ab1f76eb32cd8bbdca858c75625b4ce7b4924a1b78d
- diagnostic-deep.pt 914991f8dfb6dfe55188ff1905b6108c43da673ec638f3d84023ffad6b49b0ef

Executed source in phase0_runtime/: resumable.py, ladder.py, chunk.py, run_dev.py, verify_decode.py. Git blob identities verified against local files. Historical run_dev.py may overwrite diagnostic.pt if completed; use resumable.py for actual replay. Frozen data, checkpoints, raw logs and patched vendor are in the user-delivered runtime archive CIE-M01-v2-phase0-executed.zip, SHA256 bbc0646d09aaec23a7c0fddd3634b13c3647ae89b37169feeb59abc247208f45. Archive is outside Git, not a repository-hosted release.

Throughput qualification: three updates per configuration, mean of last two, real padded lengths 163–167 at batch128.

| Arm | Params | Batch | Examples/s |
|---|---:|---:|---:|
| T d64 depth2 | 108480 | 128 | 498.10 |
| L d80 K2 | 88480 | 128 | 364.23 |
| T d96 depth4 | 460128 | 128 | 156.26 |
| L d192 K2 | 470400 | 128 | 142.28 |
| T d192 depth4 | 1804992 | 128 | 56.24 |
| L d400 K2 | 1978400 | 128 | 37.39 |
| T d320 depth6 | 7440320 | 128 | OOM exit137 |
| T d320 depth6 | 7440320 | 64 | 20.95 |
| L d800 K2 | 7796800 | 128 | 12.85 |
| L d800 K2 | 7796800 | 64 | 13.55 |

4GiB cgroup, four CPU quota, one observed OOM kill. At measured L top-rung throughput, 67,200 examples alone would require approximately 87 minutes excluding initialization and evaluation. This is a throughput projection, not an executed run. K4/8, digit-aware arms, effective batch128 memory workaround, complete pool >=6E, final exam freeze, LR grid and registration still outstanding. No Phase 1 or frontier claim. The original experimental scope is not replaced by these diagnostics. Draft PR #156 remains unmerged.
