# CIE-M01 — Mathematics capability per parameter: results

Branch evidence. The draft PR is pending review; nothing here has been merged or independently replicated.
The plan was registered in [`REGISTRATION.md`](REGISTRATION.md) (commit `42c7801`) before any training.
Every number below comes from files written by code run in this session. They are listed in the
tables, and the `results/` and `runs/` files are the primary record. `RESULTS.md` is assembled by
`build_results.py` from hand-written sections and the files produced by `frontier.py`, `analyze.py`
and `accounting.py`.

## Summary

* **Registered outcome H1 (recurrence): refuted.** The looped shared block (L) was beaten on extrapolation by the
  plain 4-layer transformer (T) at 0.1M, 0.5M and 2M parameters, and tied it at 8M. L won at no size.
* **Registered outcome H2 (Abacus-style digit-index embedding, +D): inconclusive for both base arms.**
  T+D vs T was a tie at 2M and a T+D win at 8M. L+D vs L was an L+D win at 2M and an L win at 8M.
* **Phase 3 (T, 8M, 3 seeds, 2 CPU-h training budget each, full 2,000-question files):**
  * Extrapolation mean over 15 modules: **0.0099 / 0.0132 / 0.0105** (mean 0.0112).
  * Interpolation mean over 56 modules: **0.0726 / 0.0707 / 0.0712**.
  * About half of the interpolation figure comes from four True/False modules scored at chance level (≈ 0.50).
    Without them (exploratory, post-hoc), interpolation is 0.0395 / 0.0376 / 0.0383.
* **Accuracy fell as models grew.** Under a fixed CPU budget, the best extrapolation in the study was the
  *smallest* model: T-0.1M at 0.0554 / 0.0352. That run got 15,853 updates; T-8M got 891.
  This frontier is therefore limited by compute, not by capacity. It says nothing about what 8M parameters can
  learn, only what they learn in 0.5–2 CPU-hours on this machine.
* All models are far below the paper's reported scale of results. Recalled figures are roughly 0.76 interpolation and
  0.50 extrapolation for a ~30M-parameter Transformer, but these are **unverified**: arxiv.org and
  ar5iv.labs.arxiv.org were unreachable from this session. Our training is several orders of magnitude smaller
  (see Limitations).

## Frontier (Phases 1–2)

![frontier](results/frontier.png)

Log-x plot of exact parameter count. There is one line per arm (seed means) and one point per seed. Accuracy is
exact match after greedy decoding, scored on dev items 0–999 per module with the final checkpoint.
Each run had 1,800 CPU-s of training, converted to a fixed number of updates through the pre-registered throughput table.

### Decision table (registered rule: mean_A − mean_B > spread of A's own seeds)

| Comparison | Size | A seeds (ext) | B seeds (ext) | mean A − mean B | spread A | spread B | Outcome |
|---|---|---|---|---|---|---|---|
| L vs T | 0.1M | 0.0171, 0.0171 | 0.0554, 0.0352 | -0.0282 | 0.0000 | 0.0202 | T wins |
| L vs T | 0.5M | 0.0127, 0.0112 | 0.0194, 0.0196 | -0.0075 | 0.0015 | 0.0002 | T wins |
| L vs T | 2M | 0.0088, 0.0027 | 0.0144, 0.0098 | -0.0064 | 0.0061 | 0.0046 | T wins |
| L vs T | 8M | 0.0125, 0.0100 | 0.0147, 0.0089 | -0.0005 | 0.0025 | 0.0059 | tie |
| T+D vs T | 2M | 0.0121, 0.0088 | 0.0144, 0.0098 | -0.0016 | 0.0033 | 0.0046 | tie |
| T+D vs T | 8M | 0.0175, 0.0145 | 0.0147, 0.0089 | +0.0042 | 0.0029 | 0.0059 | T+D wins |
| L+D vs L | 2M | 0.0081, 0.0097 | 0.0088, 0.0027 | +0.0032 | 0.0017 | 0.0061 | L+D wins |
| L+D vs L | 8M | 0.0073, 0.0089 | 0.0125, 0.0100 | -0.0032 | 0.0017 | 0.0025 | L wins |

Verdicts (as computed by `analyze.py`):

```json
{
 "H1": "refuted",
 "H1_counts": {
  "L_wins": 0,
  "T_wins": 3,
  "ties": 1,
  "missing": 0
 },
 "H2_T": "inconclusive",
 "H2_L": "inconclusive"
}
```

## Phase 3 — winner arm T at 8M, 3 seeds, full exam

Arm and size were chosen by the registered interpolation-only rule (`runs/selection_p3.txt`): 8M seed-mean dev interpolation was T 0.0680, T+D 0.0676, L 0.0653, L+D 0.0505. Each seed trained 3,564 updates (228,096 examples) and was scored once, from its final checkpoint, on all 2,000 questions per module. The five weakest modules per split are in bold (ties broken alphabetically; see note 3 below).

### extrapolate (15 modules, 2,000 questions each, seeds: s10, s11, s12)

| Module | s10 | s11 | s12 | mean |
|---|---|---|---|---|
| **algebra__polynomial_roots_big** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **arithmetic__add_or_sub_big** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arithmetic__add_sub_multiple_longer | 0.0020 | 0.0015 | 0.0015 | 0.0017 |
| **arithmetic__div_big** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arithmetic__mixed_longer | 0.0025 | 0.0005 | 0.0005 | 0.0012 |
| **arithmetic__mul_big** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arithmetic__mul_div_multiple_longer | 0.0000 | 0.0000 | 0.0005 | 0.0002 |
| comparison__closest_more | 0.0520 | 0.0820 | 0.0450 | 0.0597 |
| comparison__kth_biggest_more | 0.0085 | 0.0210 | 0.0130 | 0.0142 |
| **comparison__sort_more** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| measurement__conversion | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| numbers__place_value_big | 0.0815 | 0.0885 | 0.0940 | 0.0880 |
| numbers__round_number_big | 0.0010 | 0.0015 | 0.0010 | 0.0012 |
| probability__swr_p_level_set_more_samples | 0.0005 | 0.0015 | 0.0000 | 0.0007 |
| probability__swr_p_sequence_more_samples | 0.0005 | 0.0020 | 0.0020 | 0.0015 |
| **mean over modules** | 0.0099 | 0.0132 | 0.0105 | 0.0112 |

### interpolate (56 modules, 2,000 questions each, seeds: s10, s11, s12)

| Module | s10 | s11 | s12 | mean |
|---|---|---|---|---|
| algebra__linear_1d | 0.0075 | 0.0105 | 0.0080 | 0.0087 |
| algebra__linear_1d_composed | 0.0805 | 0.0750 | 0.0755 | 0.0770 |
| algebra__linear_2d | 0.0630 | 0.0600 | 0.0645 | 0.0625 |
| algebra__linear_2d_composed | 0.0920 | 0.0885 | 0.0830 | 0.0878 |
| **algebra__polynomial_roots** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| algebra__polynomial_roots_composed | 0.0070 | 0.0060 | 0.0085 | 0.0072 |
| **algebra__sequence_next_term** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **algebra__sequence_nth_term** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **arithmetic__add_or_sub** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **arithmetic__add_or_sub_in_base** (weakest 5) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arithmetic__add_sub_multiple | 0.0110 | 0.0125 | 0.0075 | 0.0103 |
| arithmetic__div | 0.0035 | 0.0000 | 0.0015 | 0.0017 |
| arithmetic__mixed | 0.0030 | 0.0020 | 0.0030 | 0.0027 |
| arithmetic__mul | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arithmetic__mul_div_multiple | 0.0035 | 0.0005 | 0.0015 | 0.0018 |
| arithmetic__nearest_integer_root | 0.0130 | 0.0145 | 0.0120 | 0.0132 |
| arithmetic__simplify_surd | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| calculus__differentiate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| calculus__differentiate_composed | 0.0010 | 0.0015 | 0.0000 | 0.0008 |
| comparison__closest | 0.1440 | 0.1360 | 0.1480 | 0.1427 |
| comparison__closest_composed | 0.1920 | 0.1915 | 0.1840 | 0.1892 |
| comparison__kth_biggest | 0.1135 | 0.1120 | 0.1105 | 0.1120 |
| comparison__kth_biggest_composed | 0.1625 | 0.1645 | 0.1540 | 0.1603 |
| comparison__pair | 0.2935 | 0.2575 | 0.2895 | 0.2802 |
| comparison__pair_composed | 0.3470 | 0.3045 | 0.3435 | 0.3317 |
| comparison__sort | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| comparison__sort_composed | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| measurement__conversion | 0.0005 | 0.0000 | 0.0000 | 0.0002 |
| measurement__time | 0.0005 | 0.0005 | 0.0005 | 0.0005 |
| numbers__base_conversion | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| numbers__div_remainder | 0.0170 | 0.0160 | 0.0130 | 0.0153 |
| numbers__div_remainder_composed | 0.0430 | 0.0410 | 0.0585 | 0.0475 |
| numbers__gcd | 0.0345 | 0.0270 | 0.0255 | 0.0290 |
| numbers__gcd_composed | 0.0485 | 0.0455 | 0.0445 | 0.0462 |
| numbers__is_factor | 0.5000 | 0.5080 | 0.4905 | 0.4995 |
| numbers__is_factor_composed | 0.4970 | 0.5125 | 0.4950 | 0.5015 |
| numbers__is_prime | 0.4985 | 0.4980 | 0.5020 | 0.4995 |
| numbers__is_prime_composed | 0.5140 | 0.4900 | 0.5065 | 0.5035 |
| numbers__lcm | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| numbers__lcm_composed | 0.0145 | 0.0165 | 0.0190 | 0.0167 |
| numbers__list_prime_factors | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| numbers__list_prime_factors_composed | 0.0145 | 0.0140 | 0.0100 | 0.0128 |
| numbers__place_value | 0.1215 | 0.1410 | 0.1115 | 0.1247 |
| numbers__place_value_composed | 0.1045 | 0.1040 | 0.0970 | 0.1018 |
| numbers__round_number | 0.0020 | 0.0030 | 0.0015 | 0.0022 |
| numbers__round_number_composed | 0.0125 | 0.0045 | 0.0060 | 0.0077 |
| polynomials__add | 0.0015 | 0.0020 | 0.0055 | 0.0030 |
| polynomials__coefficient_named | 0.0440 | 0.0465 | 0.0420 | 0.0442 |
| polynomials__collect | 0.0020 | 0.0030 | 0.0070 | 0.0040 |
| polynomials__compose | 0.0025 | 0.0010 | 0.0015 | 0.0017 |
| polynomials__evaluate | 0.0125 | 0.0110 | 0.0125 | 0.0120 |
| polynomials__evaluate_composed | 0.0330 | 0.0250 | 0.0305 | 0.0295 |
| polynomials__expand | 0.0005 | 0.0000 | 0.0005 | 0.0003 |
| polynomials__simplify_power | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| probability__swr_p_level_set | 0.0040 | 0.0085 | 0.0075 | 0.0067 |
| probability__swr_p_sequence | 0.0050 | 0.0060 | 0.0050 | 0.0053 |
| **mean over modules** | 0.0726 | 0.0707 | 0.0712 | 0.0715 |

Interpolation on items 1,000–1,999 only (never used for any choice): p3_T_8M_K1_lr1.50e-03_s10: 0.0738, p3_T_8M_K1_lr1.50e-03_s11: 0.0706, p3_T_8M_K1_lr1.50e-03_s12: 0.0712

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

| # | Type | Module | Question | Answer | Prediction |
|---|---|---|---|---|---|
| 1 | carry | numbers__place_value_big | What is the hundred billions digit of 746263123597? | `7` | `1` |
| 2 | decimal | numbers__round_number_big | Round -0.0508498136279 to three decimal places. | `-0.051` | `-0.00000001` |
| 3 | decimal | arithmetic__mul_big | What is -0.5 times 16638093841? | `-8319046920.5` | `-100.0000000001` |
| 4 | decimal | arithmetic__mul_big | Calculate -57772454*30. | `-1733173620` | `-111116.4` |
| 5 | decimal | numbers__round_number_big | Round -3.80203156725 to five decimal places. | `-3.80203` | `-0.0000001` |
| 6 | decimal | arithmetic__add_or_sub_big | Calculate 969867276.6338 + 2.04. | `969867278.6738` | `11999.886` |
| 7 | format | comparison__kth_biggest_more | Which is the second biggest value?  (a) -3/2  (b) 1  (c) -1/11  (d) 2  (e) 4  (f) -0.1  (g) 45  (h) 0  (i) 6 | `i` | `1` |
| 8 | length | arithmetic__mul_div_multiple_longer | What is the value of (3/9*-1*534/(-445))/(2/(-12))*((-30)/4)/(-3)? | `-6` | `-10` |
| 9 | length | arithmetic__add_or_sub_big | 34086570026+125.9 | `34086570151.9` | `10111228.4` |
| 10 | length | algebra__polynomial_roots_big | Factor -j**3/6 - 53634803*j**2/2 + 3110819415*j/2 - 135320656747/6. | `-(j - 29)**2*(j + 160904467)/6` | `-2*(j - 1)*(j + 1)**2/3` |
| 11 | length | arithmetic__add_or_sub_big | Add together -144273920371 and -6675390. | `-144280595761` | `-11191696` |
| 12 | length | probability__swr_p_level_set_more_samples | Five letters picked without replacement from {a: 9, m: 4}. Give prob of picking 4 m and 1 a. | `1/143` | `1/11` |
| 13 | length | comparison__closest_more | Which is the closest to 0.4?  (a) -3  (b) -1/2  (c) 5  (d) -300  (e) -1  (f) 0.03  (g) 25  (h) -3/4 | `f` | `-1/3` |
| 14 | length | probability__swr_p_level_set_more_samples | Calculate prob of picking 1 y and 4 l when five letters picked without replacement from {y: 5, l: 7}. | `175/792` | `1/11` |
| 15 | length | algebra__polynomial_roots_big | Factor 668*k**3 + 3361474*k**2 + 4249199080*k + 51119011400. | `2*(k + 2510)**2*(334*k + 4057)` | `(k - 111)*(k + 1)*(k + 1)*(k + ` |
| 16 | length | probability__swr_p_sequence_more_samples | Five letters picked without replacement from dlggggglg. Give prob of sequence lggld. | `1/252` | `1/11` |
| 17 | length | arithmetic__mul_div_multiple_longer | What is the value of (21/(-70)*-5*(-140)/6)/(((-70)/(-245))/((-9)/(252/(-40)))*(-10)/(-2))? | `-35` | `-1` |
| 18 | length | arithmetic__div_big | What is 267 divided by -24511931? | `-267/24511931` | `-1/111111` |
| 19 | length | numbers__round_number_big | Round 8450422.06612 to the nearest 1000. | `8450000` | `1000000000` |
| 20 | other | comparison__closest_more | Which is the nearest to 10/117?  (a) 0  (b) 1/4  (c) -1/5  (d) 23  (e) 2  (f) -1/3  (g) -14 | `a` | `c` |

Counts: carry 1, decimal 5, format 1, length 12, other 1. Total wrong extrapolation answers for seed 10: 29703.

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

| id | status | params | steps | examples | train_cpu_s | final_loss | interp_0_1000 | extrap_0_1000 | interp_0_200 | interp_0_2000 | extrap_0_2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grid_L_0.5M_K4_lr1.00e-03_s100 | ok | 464256 | 1336 | 85504 | 853 | 1.4511 |  |  | 0.0701 |  |  |
| grid_L_0.5M_K4_lr3.00e-03_s100 | ok | 464256 | 1336 | 85504 | 858 | 1.5093 |  |  | 0.0687 |  |  |
| grid_L_0.5M_K4_lr3.00e-04_s100 | ok | 464256 | 1336 | 85504 | 849 | 1.5208 |  |  | 0.0676 |  |  |
| grid_L_0.5M_K8_lr1.00e-03_s100 | ok | 464256 | 711 | 45504 | 903 | 1.6211 |  |  | 0.0666 |  |  |
| grid_L_0.5M_K8_lr3.00e-03_s100 | ok | 464256 | 711 | 45504 | 909 | 1.7116 |  |  | 0.0622 |  |  |
| grid_L_0.5M_K8_lr3.00e-04_s100 | ok | 464256 | 711 | 45504 | 909 | 1.7325 |  |  | 0.0643 |  |  |
| grid_T_0.5M_K1_lr1.00e-03_s100 | ok | 457056 | 3269 | 209216 | 864 | 1.3154 |  |  | 0.0697 |  |  |
| grid_T_0.5M_K1_lr3.00e-03_s100 | ok | 457056 | 3269 | 209216 | 833 | 1.2897 |  |  | 0.0721 |  |  |
| grid_T_0.5M_K1_lr3.00e-04_s100 | ok | 457056 | 3269 | 209216 | 864 | 1.3807 |  |  | 0.0685 |  |  |
| p1_L_0.1M_K4_lr1.41e-03_s0 | ok | 121536 | 6920 | 442880 | 1766 | 1.2207 | 0.0792 | 0.0171 |  |  |  |
| p1_L_0.1M_K4_lr1.41e-03_s1 | ok | 121536 | 6920 | 442880 | 1690 | 1.2878 | 0.0787 | 0.0171 |  |  |  |
| p1_L_0.5M_K4_lr1.00e-03_s0 | ok | 464256 | 2673 | 171072 | 1728 | 1.3719 | 0.0738 | 0.0127 |  |  |  |
| p1_L_0.5M_K4_lr1.00e-03_s1 | ok | 464256 | 2673 | 171072 | 1707 | 1.2828 | 0.0740 | 0.0112 |  |  |  |
| p1_L_2M_K4_lr7.07e-04_s0 | ok | 1813248 | 891 | 57024 | 1705 | 1.4576 | 0.0703 | 0.0088 |  |  |  |
| p1_L_2M_K4_lr7.07e-04_s1 | ok | 1813248 | 891 | 57024 | 1697 | 1.4525 | 0.0706 | 0.0027 |  |  |  |
| p1_L_8M_K4_lr5.00e-04_s0 | ok | 7165440 | 196 | 12544 | 1226 | 1.8062 | 0.0658 | 0.0125 |  |  |  |
| p1_L_8M_K4_lr5.00e-04_s1 | ok | 7165440 | 196 | 12544 | 1234 | 1.7926 | 0.0648 | 0.0100 |  |  |  |
| p1_T_0.1M_K1_lr4.24e-03_s0 | ok | 117936 | 15853 | 1014592 | 1898 | 0.9238 | 0.1243 | 0.0554 |  |  |  |
| p1_T_0.1M_K1_lr4.24e-03_s1 | ok | 117936 | 15853 | 1014592 | 1849 | 1.0253 | 0.1087 | 0.0352 |  |  |  |
| p1_T_0.5M_K1_lr3.00e-03_s0 | ok | 457056 | 6538 | 418432 | 1792 | 1.2277 | 0.0801 | 0.0194 |  |  |  |
| p1_T_0.5M_K1_lr3.00e-03_s1 | ok | 457056 | 6538 | 418432 | 1696 | 1.1892 | 0.0817 | 0.0196 |  |  |  |
| p1_T_2M_K1_lr2.12e-03_s0 | ok | 1798848 | 2835 | 181440 | 1759 | 1.2869 | 0.0735 | 0.0144 |  |  |  |
| p1_T_2M_K1_lr2.12e-03_s1 | ok | 1798848 | 2835 | 181440 | 1842 | 1.3308 | 0.0750 | 0.0098 |  |  |  |
| p1_T_8M_K1_lr1.50e-03_s0 | ok | 7136640 | 891 | 57024 | 1803 | 1.5473 | 0.0678 | 0.0147 |  |  |  |
| p1_T_8M_K1_lr1.50e-03_s1 | ok | 7136640 | 891 | 57024 | 1815 | 1.5311 | 0.0682 | 0.0089 |  |  |  |
| p2_LpD_2M_K4_lr7.07e-04_s0 | ok | 1837824 | 929 | 59456 | 1761 | 1.5213 | 0.0674 | 0.0081 |  |  |  |
| p2_LpD_2M_K4_lr7.07e-04_s1 | ok | 1837824 | 929 | 59456 | 1776 | 1.4968 | 0.0672 | 0.0097 |  |  |  |
| p2_LpD_8M_K4_lr5.00e-04_s0 | ok | 7214592 | 196 | 12544 | 1229 | 1.9563 | 0.0620 | 0.0073 |  |  |  |
| p2_LpD_8M_K4_lr5.00e-04_s1 | ok | 7214592 | 196 | 12544 | 1242 | 2.0144 | 0.0391 | 0.0089 |  |  |  |
| p2_TpD_2M_K1_lr2.12e-03_s0 | ok | 1811136 | 2777 | 177728 | 1854 | 1.2958 | 0.0729 | 0.0121 |  |  |  |
| p2_TpD_2M_K1_lr2.12e-03_s1 | ok | 1811136 | 2777 | 177728 | 1880 | 1.2755 | 0.0739 | 0.0088 |  |  |  |
| p2_TpD_8M_K1_lr1.50e-03_s0 | ok | 7161216 | 896 | 57344 | 2072 | 1.5958 | 0.0680 | 0.0175 |  |  |  |
| p2_TpD_8M_K1_lr1.50e-03_s1 | ok | 7161216 | 896 | 57344 | 1964 | 1.5513 | 0.0671 | 0.0145 |  |  |  |
| p3_T_8M_K1_lr1.50e-03_s10 | ok | 7136640 | 3564 | 228096 | 8937 | 1.3526 |  |  |  | 0.0726 | 0.0099 |
| p3_T_8M_K1_lr1.50e-03_s11 | ok | 7136640 | 3564 | 228096 | 9999 | 1.3367 |  |  |  | 0.0707 | 0.0132 |
| p3_T_8M_K1_lr1.50e-03_s12 | ok | 7136640 | 3564 | 228096 | 8755 | 1.3590 |  |  |  | 0.0712 | 0.0105 |
| smoke_T_0.1M | ok | 117936 | 1585 | 101440 | 170 | 1.5331 |  |  |  |  |  |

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
