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
