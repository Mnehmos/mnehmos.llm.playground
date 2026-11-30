
## Reading the results

1. **Compute dominates.** Each run had the same CPU-seconds, so a bigger model meant fewer updates.
   * The number of updates fell from 15,853 (T-0.1M) to 891 (T-8M), and to just 196 for L-8M.
   * With K = 4 loops, L costs about four block applications per layer-equivalent. At the same parameter count it
     therefore gets roughly 4.5× fewer updates than T (2,673 vs 6,538 at 0.5M).
   * The refutation of H1 is a statement about *equal parameters and equal CPU time*. It does not cover equal updates
     or equal data, which the plan did not test.
2. **Extrapolation was near zero everywhere except two modules.** In Phase 3, `numbers__place_value_big` (0.088) and
   `comparison__closest_more` (0.060) carry most of the extrapolation mean. Six of the 15 extrapolation modules
   scored exactly 0 in all three seeds. These include every `*_big` arithmetic module and `comparison__sort_more`.
3. **Ties in "weakest 5".** In Phase 3 many modules scored exactly 0: 6 in extrapolation and 14 in interpolation,
   counting a module as 0 only when all three seeds scored 0. `analyze.py` bolds 5 of them, broken by
   alphabetical order. Every module showing 0.0000 in all three seeds is equally weakest.
4. **Boolean modules.** `numbers__is_factor`, `numbers__is_prime` and their `_composed` variants have True/False
   answers. All score 0.49–0.51, which is consistent with guessing. They inflate the interpolation mean;
   see the post-hoc figure in the Summary.
5. **Seeds agree closely in Phase 3.** The extrapolation range is 0.0099–0.0132, interpolation 0.0707–0.0726, and
   held-out interpolation (items 1,000–1,999) 0.0706–0.0738.

## Error analysis (Phase 3, seed 10; registered procedure)

Seed 10 has 29,703 wrong extrapolation answers. They were shuffled with `random.Random(0)` and the first 20 taken.
Types were assigned automatically by `analyze.classify`, using the first matching rule
in the registered order: format → sign → decimal → length → carry → other.

ERROR_TABLE

Post-hoc reading of the same 20 (exploratory; the registered labels above stand):

* The dominant failure is **length collapse**. On `*_big` arithmetic, rounding and division, the model emits a short,
  stereotyped digit pattern. Examples are `11999.886`, `-11191696`, `-1/111111`, `1000000000` and `-100.0000000001`,
  instead of an answer of the right magnitude. Rows labeled "decimal" (#2–#6) are mostly this same failure.
  The rule labels them "decimal" only because a decimal point is present.
* For multiple-choice comparison (#7, #13, #20), the rule labels #13 "length". By intent it is a **format** error:
  the model gives a value (`-1/3`) where a letter label is required.
* Probability answers collapse to a single frequent fraction: `1/11` appears in 3 of the 20.
* There is no clear case of a correct-length answer with a carry error. Row #1 is labeled "carry", but it is a
  wrong single digit in a place-value question.

## Environment manifest

| Item | Value |
|---|---|
| CPU | 4 vCPU Intel Xeon Processor @ 2.30 GHz (KVM), no GPU |
| RAM | 15.7 GiB (memory cgroup) |
| OS | Linux-6.18.44-fc-v880-x86_64-with-glibc2.39 |
| Python | 3.10.20 (venv) |
| torch | 2.4.1+cu121 wheel, CPU execution, fp32, 1 thread per process (MKL 2022.2) |
| numpy / sympy / six / absl-py | 1.21.6 / 1.4 / 1.17.0 / 2.5.1 |
| mathematics_dataset | 1.0.1 (unmodified; driver in `data.py`) |
| matplotlib / pytest | 3.8.4 / 9.2.0 |
| Data | 1,679,999 training questions after decontamination (1 removed), 126,354,653 tokens; 2,000 test questions per module per split. SHA-256 of every data file in `results/data_manifest_sha256.json`; training cache hash in `results/train_cache_sha256.txt` |
| Tests | `tests/test_m01.py`: 20 passed before training (tokenizer round-trip, exact parameter counts, hash-checked train/test non-overlap, digit index, KV cache = full recompute for all four arms, determinism and bit-exact resume) |

## Compute used (measured)

COMPUTE_TABLE

Budget adherence. The fixed number of updates came from calibration under 4 parallel runs, so actual training CPU differed from the budget:

* **Under budget.** L-8M and L+D-8M used about 1,226–1,242 of their 1,800 CPU-s. They therefore got less compute than
  T at 8M, which is a disadvantage to L.
* **Over budget.**
  * T+D-8M used 1,964–2,072 CPU-s.
  * Phase 3 used 8,755–9,999 CPU-s against 7,200, about 22–39% over. Phase 3 ran 3 processes in parallel, plus
    concurrent scoring, instead of the calibrated 4; per-process throughput was lower than calibrated.
  * No run's number of updates was changed.

## Full run list

Every run started is listed below: the smoke test, all 9 grid runs, 24 Phase 1–2 runs and 3 Phase 3 runs.
None diverged and none failed permanently. The `final_loss` column is the last logged training-loss value,
a mean over the last 50 updates.

RUNS_TABLE

Interruptions and failures. They are logged in `runs/interruptions.jsonl`, and every affected job was completed afterwards:

* **Machine restart during 8M dev scoring.** It hit p1_L_8M s0/s1 and p2_L+D_8M s0/s1. Training had finished;
  no score had been written; scoring was rerun from the same final checkpoint.
* **OOM kill.** A memory-cgroup kill hit `evaluate.py` for p1_L_8M s0. Four concurrent 8M scorings ran at batch 256.
  It is recorded in `runs/ledger.jsonl` as `eval_failed interpolate rc=-9`; a later ledger line for the same job
  reads `ok`.
  * The fix: scoring batch 64, verified to give 0/11,200 prediction differences on a grid model, and at most
    2 concurrent 8M scorings.
  * The p1_L_2M s0 training, running at the time, was killed. It had no checkpoint yet, so it was restarted
    from scratch. Its partial log is kept as `log.pre_interrupt_*.jsonl`.
* **Data generation.** The first attempt was discarded after the upstream generator raised
  `AssertionError`. The registered driver then rejected and resampled such draws: 1 rejection in the whole dataset.
  Separately, the upstream generator's own over-length filter dropped 514,670 draws.

### Checkpoints

Checkpoints are kept outside Git under `/home/user/m01_ckpt/` in this session's container, which is ephemeral.
Each holds model, optimizer, schedule, all RNG states and the data-stream position. Their SHA-256 hashes are in
`results/checkpoint_manifest_sha256.json`: 265 entries covering all retained rolling, permanent and final checkpoints
of 37 runs. Per-question prediction files (`*.preds.jsonl`) are also kept outside Git.

## Limitations

* **Scale.** Every quantity is far below the paper's.
  * Training data is 30,000 questions per module, about 1–2% of the paper's.
  * Phase 3 saw 228,096 training examples per seed, about 0.14 epochs of our data.
  * The largest model has 7.1M parameters, against a recalled ~30M.
  * Compute is 0.5–2.8 CPU-hours per run on a 4-core CPU. The paper used accelerator training over hundreds of
    thousands of steps; that is recollection, unverified.
  * The absolute accuracies here (about 0.01 extrapolation) are not comparable to the paper's.
* **Unverified reference figures.** The brief's figures (~30M parameters, ~0.76 interpolation, ~0.50 extrapolation) could
  not be checked against the paper. arxiv.org, ar5iv.labs.arxiv.org and openreview.net were unreachable or refused.
  A web search found the paper's listing but not its tables.
* **Test-file size.** We use 2,000 questions per module, not 10,000. The standard error on a 0.01 module accuracy is about 0.002.
* **Phases 1–2 decisions rest on 2 seeds.** The registered rule uses the spread of 2 seeds, which is a noisy estimate. Several
  differences in the decision table are below 0.005 absolute, on 1,000 questions per module.
* **Equal CPU time is not equal FLOPs.** Throughput depends on this machine, its MKL kernels and the per-arm sequence
  shapes. The same comparison at equal updates or equal FLOPs could come out differently.
* **The LR transfer rule was untested.** Only 0.5M was tuned; other sizes used the sqrt(d) transfer rule. Nothing
  diverged, but the 8M models may be under- or over-tuned.
* **Generator driver.** We use per-shard seeding and reject the rare `AssertionError` draw, a deviation documented in
  the registration. The test distribution is the upstream generator's, but it is not byte-identical to the released
  dataset files.
* **Phase 3 budget overrun.** Phase 3 used 22–39% more training CPU than registered (see Compute).

## Proposed next steps (not run)

* Equal-*updates* and equal-*examples* comparisons of T and L, to separate the per-update cost of recurrence from its
  per-parameter effect.
* A longer schedule at 0.1M–0.5M, where the frontier was still rising with updates. Check whether the size ordering
  reverses once larger models reach comparable numbers of updates.
* 10,000-question test files and ≥ 3 seeds in Phases 1–2.
* GPU training at the paper's scale (~30M parameters, full data), once the reference figures can be verified.
* Out of scope for this brief, listed only as directions: pretrained LMs, tool use at inference, word problems,
  competition problems.
