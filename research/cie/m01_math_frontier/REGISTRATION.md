# CIE-M01 — Registration (written and committed before any training)

Status: **registered plan**. Nothing in this file may be changed after training
starts. Later additions must go in `RESULTS.md` and be labeled "exploratory, post-hoc".

## Hypothesis

With equal parameter counts and equal CPU compute per run, **recurrence (weight
sharing, arm L)** and **digit-aware positions (+D)** improve mathematical
*extrapolation* on the DeepMind Mathematics Dataset more than spending the
same parameters on width or distinct layers does (arm T).

## Benchmark and data

* Generator: unmodified `mathematics_dataset==1.0.1` (Python 3.10.20, numpy 1.21.6,
  sympy 1.4). The driver `data.py` calls `generate.init_modules(train_split=True)`
  and `generate.sample_from_module`, as `generate_to_file` does. It seeds Python `random`
  and `numpy.random` separately for each (regime, module, shard), using
  `seed = (REGIME_SEED[regime]*1000003 + crc32(module)*7919 + shard) mod (2^31-1)`
  with REGIME_SEED = {train-easy 11, train-medium 12, train-hard 13, interpolate 21,
  extrapolate 31}. Shards hold 500 examples.
* **Deviation (driver, not a generator patch):** the upstream generator sometimes
  raises `AssertionError` in `sample/polynomials.py:integers_with_sum` (seen
  in the first generation attempt, which was discarded). The driver rejects
  that draw and resamples, the same way the generator already rejects over-long
  questions. It counts these rejections per shard in `generation_log.jsonl`.
* Training data: 30,000 questions per module (10,000 each for train-easy,
  train-medium and train-hard), 56 modules, 1.68M questions in total. The paper's mix is
  easy/medium/hard in equal parts. Our volume is about 1–2% of the paper's (see Limitations).
* Test data: 2,000 questions per module for each of the 56 interpolate and
  15 extrapolate modules. These are the "full test files" for this study.
  We use 2,000 rather than the paper's 10,000 because the measured decode throughput
  (Phase 0 calibration) makes 10,000 per module unaffordable for the larger models.
* **Decontamination:** we hash every training question (sha1 truncated to 16 hex
  characters) and drop any training question whose hash matches an interpolate or
  extrapolate question. The test files are never modified. A test asserts zero overlap.
* Development scoring: the first 1,000 questions per module (items 0–999).
* Hyperparameter-grid scoring: interpolate items 0–199 per module.
* Dev panel logged during training: interpolate items 0–9 per module (560 questions).
* Final exam (Phase 3 only): all 2,000 questions per module of both splits. We also
  report interpolation on items 1,000–1,999 alone, which no choice has used.

## Tokens, model, training (common to all arms)

* Character-level vocabulary: 95 printable characters plus `<pad> <bos> <sep> <eos>`, 99 tokens in all.
  Sequence `<bos> question <sep> answer <eos>`. Decoder-only. Loss is computed on answer
  tokens and `<eos>` only.
* Pre-LN blocks: multi-head attention with RoPE (no learned positions, no parameters)
  and a GELU MLP with 4× expansion. The output head is tied to the token embedding. Final LayerNorm.
* Initialization is random, N(0, 0.02) for weights and zero for biases. LayerNorms start at weight 1, bias 0.
* AdamW (β = 0.9, 0.98; eps 1e-8). Weight decay 0.1 on matrices, 0 on vectors.
  Gradient clipping at 1.0. Batch of 64 sequences, length-bucketed (64 × 32 examples are drawn,
  sorted by length, split into 32 batches, and the batches shuffled). Linear warmup over
  3% of updates, then cosine decay to 10% of peak. fp32, 1 Torch thread per run,
  with 4 runs in parallel on the 4-core CPU.
* **Compute budget:** a fixed number of CPU-seconds of training per run, the same
  across every arm within a phase. It is converted to a fixed number of updates per
  configuration: `steps = floor(cpu_s × measured_train_ex_per_cpu_s / 64)`, using
  the throughput table below. That table was measured before training,
  under the same 4-runs-in-parallel load. Actual CPU time is logged and reported.
  Dev-panel evaluation and checkpoint I/O are excluded from the training budget and timed separately.
* Checkpoint: we always use the **final** checkpoint. There is no checkpoint selection.
  Checkpoints (model, optimizer, schedule, all RNG states, data-stream state) are
  written every 100 updates. We keep the latest 3 rolling checkpoints, every 1,000th update
  permanently, and the final one. Their SHA-256 sums are recorded.
* Greedy decoding with a KV cache. A test checks it against full recomputation.
  Scoring is an exact string match of the decoded answer against the generator's answer string.

## Arms

| Arm | Definition |
|---|---|
| T | 4 distinct pre-LN blocks of width d_T, applied once |
| L | 1 shared pre-LN block of width d_L ≈ 2·d_T (same parameter count as T), applied K times (no step embedding) |
| T+D, L+D | Same as T or L, plus a learned digit-index embedding (64 × d) added to the token embedding. A digit's index is its 1-based position within its run of consecutive digits, counted from the most significant digit. Non-digits get index 0. During training, each sequence adds a uniform random offset in {0..20} to nonzero indices (Abacus-style). The offset is 0 at evaluation. The index is computed causally, so decoding uses the same rule. |

## Size ladder (exact parameter counts, including embeddings)

| Size | T: d, layers, heads | T params | L: d, heads | L params | T+D | L+D |
|---|---|---|---|---|---|---|
| 0.1M | 48, 4, 2 | 117,936 | 96, 3 | 121,536 | — | — |
| 0.5M | 96, 4, 3 | 457,056 | 192, 6 | 464,256 | — | — |
| 2M | 192, 4, 6 | 1,798,848 | 384, 12 | 1,813,248 | 1,811,136 | 1,837,824 |
| 8M | 384, 4, 12 | 7,136,640 | 768, 24 | 7,165,440 | 7,161,216 | 7,214,592 |

We do not run sizes above 8M. At 8M, measured throughput already gives fewer than 1,000
updates per Phase 1 run (table below).

## Hardware

4 vCPU Intel Xeon @ 2.30 GHz (KVM; AVX-512, AMX), 15 GB RAM, **no GPU**.
PyTorch 2.4.1 (+cu121 wheel, CPU-only execution) with MKL 2022.2. bf16 autocast was
measured and gave no consistent speedup (2M T: 49.1 vs 47.3 ex/s), so we use fp32.

## Phases, seeds, budgets

| Phase | Runs | Seeds | Training budget per run |
|---|---|---|---|
| Grid (part of Phase 1) | 0.5M only. T: lr ∈ {3e-4, 1e-3, 3e-3}. L: K ∈ {4, 8} × lr ∈ {3e-4, 1e-3, 3e-3}. 9 runs | 100 | 900 CPU-s (0.25 CPU-h) |
| Phase 1 | T and L × {0.1M, 0.5M, 2M, 8M}. 16 runs | 0, 1 | 1,800 CPU-s (0.5 CPU-h) |
| Phase 2 | T+D and L+D × {2M, 8M}. 8 runs | 0, 1 | 1,800 CPU-s |
| Phase 3 | Winner arm at the Phase 3 size. 3 runs | 10, 11, 12 | 7,200 CPU-s (2 CPU-h) |

* **Grid selection, interpolation only:** for each arm we pick the (K, lr) with the highest mean
  interpolation accuracy over the 56 modules, on items 0–199. Ties go to the smaller lr,
  then to K = 8. The grid runs are reported but never scored on extrapolation.
* **LR transfer to other sizes (registered rule):** `lr(size) = lr*_arm × sqrt(d_arm(0.5M) / d_arm(size))`.
  The selected K applies to every L run, including L+D. The +D arms use the lr of their base arm.
* Phases 1 and 2: after training, score dev interpolation (items 0–999), then
  dev extrapolation (items 0–999). Each is scored exactly **once**, from the final checkpoint.
* **Phase 3 arm choice uses interpolation only** (ground rule 3): the arm among {T, L, T+D, L+D}
  with the highest seed-mean dev interpolation at 8M, the largest size common to all four arms.
* **Phase 3 size:** 8M. If the chosen arm's calibrated training throughput plus the full-exam decode
  cost exceeds 4 CPU-h per seed, we drop to 2M. Phase 3 is scored on the full 2,000-question files.

## Metrics

* Primary: the mean exact-match accuracy over the 15 extrapolate modules.
* Secondary: the mean over the 56 interpolate modules, plus per-module tables.
* Frontier: extrapolation and interpolation against exact parameter count (log x), one line
  per arm, one point per seed.

## Decision rules

* **Win at a size:** arm A wins over arm B at size s if
  `mean_seeds(ext_A) − mean_seeds(ext_B) > range(ext_A over its seeds)`. Here "range" is
  max − min over A's 2 seeds, i.e. the spread between that arm's own seeds.
  If neither arm wins, the size is a tie.
* **H1 (recurrence):** *supported* if L wins over T at ≥ 3 of the 4 sizes. *Refuted* if T wins over L at
  ≥ 3 of the 4 sizes. *Inconclusive* otherwise.
* **H2 (digit index), for each base arm X ∈ {T, L}:** *supported* if X+D wins over X at both
  Phase 2 sizes. *Refuted* if X wins over X+D at both sizes. *Inconclusive* otherwise.
  Phase 1 runs supply X; Phase 2 runs use the same seeds 0 and 1.
* Diverged runs (non-finite loss) are reported and scored as accuracy 0 for that seed. They are not rerun.

## Error analysis (Phase 3, seed 10)

We take the wrong extrapolation answers in the full exam, shuffle them with
`random.Random(0)`, and take the first 20. Each is labeled with one primary type,
using the first rule that applies:
**format** (the prediction does not parse as the same kind of object, e.g. a number vs. a list, or the wrong
syntax), **sign** (correct up to sign), **decimal** (the answer or prediction contains a decimal point, and
the error lies in the placement or count of fractional digits), **length** (the prediction has a different
number of digits or items than the answer), **carry** (same length, differing in one or
more digits), **other**.

## What would falsify the evaluation itself

Train/test overlap, a mismatch between KV-cache and recomputed decoding, or a parameter-count
mismatch. Tests for each are in `tests/test_m01.py`, along with a tokenizer round-trip
test and a determinism/resume test.

## Measured throughput (Phase 0 calibration; determines `steps`)

| Arm | Size | K | Params | Train ex / CPU-s | Interp decode q / CPU-s | Extrap decode q / CPU-s | Steps @ 900 s | Steps @ 1,800 s | Steps @ 7,200 s |
|---|---|---|---|---|---|---|---|---|---|
| T | 0.1M | 1 | 117,936 | 563.67 | 133.07 | 107.25 | 7926 | 15853 | 63412 |
| T | 0.5M | 1 | 457,056 | 232.49 | 142.84 | 94.55 | 3269 | 6538 | 26155 |
| T | 2M | 1 | 1,798,848 | 100.83 | 48.49 | 33.84 | 1417 | 2835 | 11343 |
| T | 8M | 1 | 7,136,640 | 31.68 | 61.31 | 64.34 | 445 | 891 | 3564 |
| L | 0.1M | 8 | 121,536 | 126.52 | 61.42 | 37.79 | 1779 | 3558 | 14233 |
| L | 0.5M | 8 | 464,256 | 50.61 | 23.38 | 18.18 | 711 | 1423 | 5693 |
| L | 2M | 8 | 1,813,248 | 13.5 | 45.12 | 43.11 | 189 | 379 | 1518 |
| L | 8M | 8 | 7,165,440 | 3.0 | 3.2 | 2.72 | 42 | 84 | 337 |
| L | 0.1M | 4 | 121,536 | 246.05 | 122.12 | 98.57 | 3460 | 6920 | 27680 |
| L | 0.5M | 4 | 464,256 | 95.05 | 139.82 | 168.06 | 1336 | 2673 | 10693 |
| L | 2M | 4 | 1,813,248 | 31.7 | 61.94 | 55.1 | 445 | 891 | 3566 |
| L | 8M | 4 | 7,165,440 | 6.98 | 6.55 | 5.25 | 98 | 196 | 785 |
| T+D | 2M | 1 | 1,811,136 | 98.74 | 52.49 | 129.76 | 1388 | 2777 | 11108 |
| T+D | 8M | 1 | 7,161,216 | 31.89 | 82.17 | 75.72 | 448 | 896 | 3587 |
| L+D | 2M | 8 | 1,837,824 | 14.22 | 44.65 | 52.71 | 199 | 399 | 1599 |
| L+D | 8M | 8 | 7,214,592 | 2.94 | 2.83 | 2.92 | 41 | 82 | 330 |
| L+D | 2M | 4 | 1,837,824 | 33.04 | 87.09 | 82.65 | 464 | 929 | 3717 |
| L+D | 8M | 4 | 7,214,592 | 6.97 | 28.88 | 28.54 | 98 | 196 | 784 |

Measured by `calibrate.py`, 60 CPU-s of training per configuration, 1 thread, 4 configurations running at once, on the full training cache. Decode throughput uses untrained weights on 4 questions per module, so it is a rough guide only: untrained models often decode all 31 tokens.


## Execution notes registered before training

* The selection rules are implemented in `selection.py`: `grid` sets lr and K, `p3` sets the Phase 3 arm and size.
  Neither rule reads extrapolation scores. The jobs are listed in `registered_plan.json` and run by `orchestrate.py`.
* Before Phase 1, we run a smoke test: T-0.1M for about 3 CPU-minutes, end to end through scoring.
  It is reported but contributes to no decision.
* **Reference figures not verified:** this session cannot reach arxiv.org (blocked by the network allowlist).
  The brief's recalled figures for the paper's Transformer (~30M parameters, about 0.76 interpolation and 0.50 extrapolation)
  are therefore quoted as *unverified recollection*, not as citations.
* The git branch is `claude/cie-m01-math-frontier-zo34zz`, the branch this session's harness requires. The brief
  named `research/cie-m01-math-frontier`.
* Per-question prediction files (`*.preds.jsonl`) and checkpoints are kept outside Git. Their SHA-256 sums go in the manifests.
