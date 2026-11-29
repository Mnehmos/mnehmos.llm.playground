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
