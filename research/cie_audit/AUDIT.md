# Independent audit of the CIE pre-preprint series (P01–P12) and a roadmap toward bounded recursive self-improvement

**Date:** 28 November 2026.

**Auditor:** Claude Code. Collaborator review, not peer review.

**Input:** the owner-supplied handoff `CIE_PrePreprints_Claude_Handoff.zip`. All 15 member checksums verified against its
`SHA256SUMS`.

**Companion files:**
- `EVIDENCE_LEDGER_AUDITED.csv`: the handoff ledger with an audit tier and note per row;
- `math_checks.py` → `math_checks.json`: executable checks and counterexamples.

No manuscript has been revised, no model loaded, modified or promoted, and no PR merged.

## 0. What could be checked

Evidence tiers used throughout:

| tier | meaning | ledger rows |
|---|---|---|
| **V** | recomputed here from raw data or code in this repository | 8 |
| **R** | recomputed here from committed row-level tables (no parent weights) | 2 |
| **T** | the number appears in a text-only checkpoint PR; no code, data or tensors in Git | 18 |
| **L** | Library report only; not reachable from this session | 9 |
| **C** | research-conversation summary only | 2 |
| **P** | proposal | 3 |

**Artifact recovery outcome.**
- I fetched every cited PR head (#33, #34, #41–#51) and searched every branch, this session's uploads and the local
  filesystem for the **47 SHA-256 values** recorded in `SOURCE_INDEX.md` and in PRs #41–#51.
- **None of the recorded archives was found.**
- PRs #42–#51 each add a single 12–34-line Markdown file. Each states that its archives were "delivered in research
  conversation" because the Library quota rejected uploads, including handoffs of 7.9 KB and 10 KB.
- PR #41 (G05 S15) is the only CDC-era record with code and row-level tables in Git. Its five parent checkpoints
  (`PARENT_LOCK.json`) are not in any branch, so S15 can be re-scored from tables but not replayed.
- The Google Drive connector available here exposes no file search or download.

**Consequence.** Every quantitative claim in P04–P12 except the S15 tables is, from this auditor's position, a
**self-report**. Not one archive hash could be verified, so a recorded hash establishes what *should* exist, not that
it does.

## 1. Headline findings

1. **The CIE program's empirical base for P04–P12 is presently unauditable.** The manuscripts describe PR
   checkpoints as "primary research checkpoints". They are indexes, not evidence. Before any external circulation, the
   archives must be made durably available and independently hash-verified. Recommendation R0 below has first
   priority.
2. **The two strongest causal witnesses in P01 involve rounding-unstable seeds.** The historical networks reconstruct
   bit for bit (doc 61). But the near-perfect generalisers s307/s311 lose their generalisation under rounding-level
   trainer changes (OOD 0.998/0.999 → 0.14–0.79). In the doc-61 runs, s307's in-distribution accuracy also stayed at
   0.25, and one acc_only seed stopped converging.
   - The disruption witness (s307 interaction reward, .99 → .35) and the critical-window account are therefore
     statements about **observed trajectories, not seed properties or population mechanisms**.
   - P01 mentions rounding sensitivity only in passing. It should carry the reproducibility-tier distinction prominently.
3. **P01's repair witness is overstated.** "Seed 302 .19 → .93" is real (docs 49–50), but it:
   - uses a **post-registration** method;
   - succeeded for **1 of 3** failures (310: 0.54; 304: 0.30).
4. **Several negative results are omitted from the manuscripts:**
   - C09's 5 + 4 and C10's 2 **false acceptances** of out-of-class teachers (P04/P05 report only C11's zero);
   - S09's **Adam 0/7** cumulative-learning result: P06's "protected cumulative acquisition" is a closed-form
     inverse-tanh fit with a supplied task family;
   - S09's **token-only control**, which retains as well as protection (73,728/73,728);
   - B11 direct remainder is a **full-lattice retrospective fit** (training-only fit 34/36). P07's "independently
     fits" reads as generalisation.
5. **The mathematics is mostly correct.** Two propositions need added hypotheses and one is missing a definition:
   - P04 (§1): the codomain must be specified;
   - P08 (§1): an invariance hypothesis is needed;
   - P12: the operator that improves M is undefined, and the two-generation attribution test as written passes
     identical stochastic improvers 50% of the time.
6. **Nothing in the record demonstrates level 3 (verified policy improvement), let alone level 4.** P12 states this
   correctly. Most results are level 1 (task learning) or level-1 constructions supplied by a researcher; G05 Gap
   Closure is level 2 (knowledge-assisted acquisition). Accumulated libraries, retrieval and cheaper repeat tasks
   are **knowledge accumulation**, not self-improvement. The manuscripts mostly respect this, and §2 records where
   wording slips.
7. **The most promising scientific thread is the negative one.** The repeated, mutually corroborating findings are
   that:
   - local causal participation does not predict useful parameter updates (S15);
   - protection does not produce new-task generalisation (S09, Phase VIII);
   - learned forecasters fail to transfer (C11).

   The bottleneck is *information about the consequences of developmental actions*, not capacity. This should
   organise the roadmap (§7).

## 2. Claim-by-claim audit

Statuses:
- **OK**: consistent with the checked source.
- **OK†**: consistent, but needs a qualification.
- **X**: discrepancy or omission.
- **U**: unverifiable here.

### P01 — Mechanistic origins

| claim | tier | status | finding |
|---|---|---|---|
| 12/12 canonical + strong decay compose; 0/84 others | V | OK | Recomputed from all 96 raw audit logs using the frozen doc-37 criterion (development held-out ≥ best constant + 0.20 at two consecutive audits). |
| Endpoint qualification differs for some conditions | V | OK | B at wd 1.0 reaches 0.31 on the reserved test despite never meeting the development criterion (doc 38). |
| 36/36 replay, 2,196 checkpoints | V | OK† | Exact reconstruction holds; **numerical stability fails** (doc 61). State the tier. |
| Seed 302 .19 → .93 without retraining | V | **X** | Post-registration method; 1/3 failures repaired. Label both. |
| Seed 307 interaction reward .99 → .35 | V | OK† | Against a bitwise-matched control, as stated. Applies to the observed trajectory; s307 is rounding-unstable. |
| PR #34 "independent reproduction and seed crossing" | V | OK† | At the cited ref, PR #34 contains an independent exhaustive re-scoring of the endpoints (s307 1,772/1,776 unfamiliar) and the crossing **registration**; no crossing results. |
| "Factorisation ≥ 0.98 necessary" (manuscript) | V | OK† | 24 networks, descriptive; necessity is shown only causally within the two disrupted trajectories. |

### P02 — Developmental controllability

| claim | tier | status | finding |
|---|---|---|---|
| 160 branches, 3,200 normalised-SGD updates | R | OK | = pilot A (64 / 1,280) + pilot B (96 / 1,920). |
| No final exact > 53.125% | R | OK | Recomputed from `pair_summary.csv`. |
| Within-panel ρ 1.0; cross-panel −0.065 | R | **X** | The −0.065 is a mean over **4 parents** (0.60, −0.81, 0.38, −0.43), each a Spearman over 8 head groups. Report the per-parent values; the mean conceals sign heterogeneity. |
| Local counterexamples (ab at 0; a² = 1; a² at 0) | — | OK | Correct and well chosen. |
| 352 endpoint/slice metrics reproduce (4.44e-16) | T | OK† | From the S15 manifest; not a training replay (as stated). |

### P03 — Neural compilation and protected hybrids

| claim | tier | status | finding |
|---|---|---|---|
| 9,126/9,126; 64 specifications | V | OK | Docs 54/58. |
| 12–47× fewer FLOPs per competent network | V | OK† | The metric was defined **after** registration (owner request). Each baseline ratio rests on **one** successful seed of three, so the range is a point estimate with very wide uncertainty. |
| Semantic interface, not compiled arithmetic | V | OK | S ablation, 3 seeds. |
| ≤ 25% data with a read-restricted register | V | OK† | Compares two different architectures (MLP module on a frozen trunk vs transformer); the read-restriction interpretation is post hoc (doc 60, ledger 75). Phase IX registers the prospective test. |
| Bitwise retention across stages | V | OK† | Holds **by construction** (frozen modules, read-only registers): a structural guarantee [M], not evidence about continual learning. |
| Routing .52; extraction .81 | V | OK | Both registered failures preserved. |

### P04 — Identifiability and discovery

| claim | tier | status | finding |
|---|---|---|---|
| Fibre condition for consumer existence; best-accuracy formula | — | OK | Standard and correct. |
| ker(M) ⊆ ker(c) over Z₁₂; "real rank not sufficient" | — | **X** | True when the representation is reduced mod 12 (a phase/periodic code). An unreduced real linear code of integer exponents with real rank 3 is injective, hence sufficient (`math_checks.json`). State the codomain. |
| C06 single-row countermodels (b' = b + 6v) | — | OK | Construction verified on 123/123 random solvable instances. The count 391 is unrecoverable (L). |
| C05 16/16 and 16/16 | L | U | No checkpoint PR exists for C05. |
| C08 2/10, 6/10, 10/10; 80 certificates | T | OK† | Matches the PR #44 text. |
| "Paired sampling 392/392 vs random 260/392" | L | U | Not in the PR #44 text. |
| Partition refinement 13 → 145 → 1,729 → 2,197 | T | OK† | This is Moore/bisimulation refinement. 2,197 = 13³ is the identity partition: under the full grammar no compression survives. Say so. |

### P05 — Procedures and control

| claim | tier | status | finding |
|---|---|---|---|
| C06 reuse 37/48 vs 10/48 | L | U | — |
| C08 18/48; no final composition | T | OK | — |
| C09 48/48 retrospective; fresh 14/24 → 23/24 | T | OK† | "Continuation not replication", as stated. |
| "zero sampled false acceptances" | T | **X** | True for C11 only. **C09: 5 + 4 false accepts** under singleton selection; **C10: 2 out-of-class false accepts**. These are the main negative evidence on discovery reliability and must be reported. |
| "Conditional/quartic controls remain unresolved" | T | **X** | In C11 these *controls abstain*, which is the correct behaviour, not an unresolved failure. |
| 9,120/9,120 native events | T | OK† | Prediction events over one finite domain and four histories (three seeds), as the handoff warns. Keep this out of abstracts. |
| B11 control transfer 558 → 592; distance 370/296 → 592 with trace labels | T | OK | — |

### P06 — Retention and plasticity

| claim | tier | status | finding |
|---|---|---|---|
| A05 136 / 100 / 36 | L | U | — |
| A06, A09 figures | L | U | — |
| B08 93/2,048 | L | U | Second-hand via C10 text. |
| S09 "protected cumulative acquisition in a bounded MLP setting" | T | **X** | The successful arm is **inverse-tanh least squares with a supplied task family**. Adam, frozen readout and overwrite are each **0/7**. This is constructive fitting, not learning. |
| S09 native retention 73,728/73,728 under protection | T | **X** | The **token-only** control also retains 73,728/73,728, so protection is not shown to be needed. The random-basis control (43,692) is the informative contrast. |
| Hessian remainder bound | — | OK† | Needs the second-derivative bound on the whole segment, as stated. |

### P07 — Consolidation and capacity

| claim | tier | status | finding |
|---|---|---|---|
| Kronecker rank 156 → 0; new rank 60 | — | OK | Verified numerically (`math_checks.json`). Chart-specific, as stated. |
| A11 retires 13 units per parent; event counts | L | U | Native endpoints unrecovered. |
| B11 "independently fits all four direct-remainder endpoints" | T | **X** | A full-lattice retrospective fit plus perturbation/L1 selection; the training-only fit reaches 34/36. This is a construction on the whole domain, with no held-out generalisation. |
| S09 attention ranks 279/512, 484/512 | T | OK | — |
| A12/A13 withheld | C | OK | Agreed. |

### P08 — Numerics and recurrence

| claim | tier | status | finding |
|---|---|---|---|
| Margin criterion m > 2‖e‖∞ | — | OK | Verified, and tight at equality. |
| Recursive error bound e_t ≤ L^t e₀ + ε Σ L^k | — | **X** | It requires that the *implemented* trajectory stay inside the certified domain. Counterexample in `math_checks.json`: the error reaches 1.1e4 against a stated bound of 8e-3. |
| S03 100%; gain 193.38 → .003009 | T | OK† | A constructed six-coordinate cell with privileged partitions, exceeding the edit cap in some cases; the native transfer best is 33.40%. |
| S08 606,207/606,208; fp32 tie | T | OK | — |
| S09 bf16 degradation; vacuous bound | T | OK | — |
| B11 margins and drift | T | OK† | Empirical over the sampled domain, as stated. |

### P09 — Developmental diagnosis

| claim | tier | status | finding |
|---|---|---|---|
| C11 diagnosis 224/224 vs 64/224 | T | OK† | The classes and certificates are researcher-supplied; the certificate interface encodes the diagnosis. As stated, not blind diagnosis. |
| Forecast 55.68% vs 88.64% | T | OK | Negative transfer. |
| C07 learned allocation 30/72 vs 58/72 vs 63/72 | L | U | — |
| CIE-36/38 schedule controls | L | U | S15 README summarises these as Library reports. |
| H01/H02 20-parameter pilot | C | U | Conversation only. |

### P10 — Economics

| claim | tier | status | finding |
|---|---|---|---|
| Break-even formula | — | OK | Compare against the best alternative policy, not against no-op. |
| Gap Closure 7,576 → 5,536; 2,816/2,816 | L | U | This is the program's only level-2 evidence, and it is unrecoverable here. Top recovery priority. |
| C08 56.13% root serialisation | T | OK | (297,566 → 130,533 bytes.) |
| C11 23,680 → 6,032 calls; B11 CPU table; S09 cache | T | OK† | Execution-only and researcher-constructed; symbolic arithmetic is ~160× faster than the best native path. |

### P11 and P12

| claim | tier | status | finding |
|---|---|---|---|
| B11 "fourteen callable functions" | T | **X/U** | Not stated in the B11 checkpoint. |
| C10/C11 → B11 transfer 2,328 / 2,368 | T | OK† | External dispatch and supplied grammar, as stated. |
| P12 level definitions and controls | — | see §3 | Needs the update operator for M, a self-reference condition, and a stochastic replication criterion. |
| "Current evidence supports levels 1 and 2" | mixed | OK† | Level 2 rests on Gap Closure pilot 01 (L) and C09 retrieval (T), and the latter is a **retrieval** effect, which P10 itself excludes from transfer. Present level 2 as reported, pending recovery. |

## 3. Mathematical audit

| proposition | status | correction |
|---|---|---|
| P02 §1 first-order kernel condition; local-vs-global counterexamples | correct | — |
| P04 §1 fibre sufficiency and best-accuracy formula | correct | — |
| P04 §1 Z₁₂ sufficiency | correct for a Z₁₂-valued code; **false as a general statement about real-rank** | Specify the codomain. For neural codes, state whether the representation is periodic (phase) or linear-unreduced. |
| P04 §1 "no finite proper subset identifies under arbitrary unobserved changes" | correct (trivially) | Pair it with the positive statement: identification needs a hypothesis class with finite VC/teaching dimension. Cite the teaching-dimension literature. |
| P04 §3 coarsest equivalence | correct | It is Moore minimisation / bisimulation and stabilises in ≤ \|X\| refinements. Note that the identity partition (2,197) means no lossy representation is safe for that grammar. |
| P06 §3 Hessian remainder | correct under the stated hypothesis | Add: for ReLU networks the bound holds only within a fixed activation region. |
| P07 §1 coordinate change cannot raise level-set dimension | correct | Clarify that A11 moves *within* S to a different stratum (activation support changes); it is not a reparametrisation. |
| P07 §2 Kronecker rank | correct | Verified. |
| P08 §1 error recursion | **missing hypothesis** | Require z′_t ∈ D for all t ≤ H (an invariance or interval-enclosure argument), or a global Lipschitz constant. |
| P08 §2 margin rule | correct, tight | — |
| P10 §1 break-even | correct for deterministic savings | Use the expectation, or a quantile under a registered workload distribution. |
| P12 §1 levels | **incomplete** | The dynamics define D′ = M(D, E) but never define how M changes. Level 4 needs either (a) **self-application**, M′ = M(M, E_M), so the improved improver is the thing that acted, or (b) an explicit fixed top-level operator G, in which case the claim is "bounded k-level improvement under fixed G". As written, a recursion is asserted without an operator. |
| P12 §2 J(M₁-gen) > J(M₀-gen) | **insufficient** | M is stochastic. A single paired comparison passes identical improvers 50.5% of the time, and selecting the best of 8 zero-effect candidates on the challenge set yields a +1.43 SD apparent gain (+0.03 on fresh challenges). Require: (i) R ≥ registered replicates of each improver with independent internal seeds; (ii) challenge families **disjoint** from those used to select M₁ and D₁; (iii) a distributional test with a registered effect size; (iv) a **matched-compute** M₀ arm, since an improver that simply searches longer is not better. |

**Additional formal points the series should state.**
1. **No free lunch for developmental policies.** Averaged over all task distributions, no policy beats another
   (Wolpert & Macready). "Verified improvement of D" is meaningful only relative to a declared task distribution. A
   recursive claim needs that distribution, or its *shift between generations*, to be declared in advance.
2. **Verification limits.**
   - For finite sandboxes, verification of a proposed D′ is decidable by enumeration, at a cost.
   - For unbounded program classes, non-trivial semantic properties are undecidable (Rice).
   - Proof-based self-modification meets the Löbian obstacle: a system cannot prove its successor sound using the same
     axioms (Yudkowsky & Herreshoff, "Tiling agents", 2013).

   The immutable external verifier in P11/P12 is therefore a **logical necessity** for proof-based acceptance, not
   only a safety choice, and should be stated as such.
3. **Capacity.** P06's finite-storage remark should be quantitative. A network storing b bits cannot represent more
   than 2^b distinct functions. "Unrestricted continual learning" in a fixed model therefore implies forgetting or
   growth eventually, so the research question must be **which** knowledge to retain, compress or retire, under what
   value model. This is P10's economics, not a separate problem.

## 4. Missing or irrecoverable evidence (from this session)

All A-, B-, C-, S-series archives (47 recorded hashes; list in `SOURCE_INDEX.md` and the PR texts), including:
- A05, A06, A09, A11 (three archives), A12, A13;
- B05–B11 (B11 delta, witnesses, source);
- C05–C11;
- S02, S03, S08, S09;
- G05 S06/S07/S15 parents and archive (`nri_G05_session15_controllability.zip`);
- Gap Closure 01/02;
- H01/H02;
- Parallel Studies 01–05.

Recoverable here and checked:
- NRI factorial raw logs;
- role-swap zoo and reconstruction manifests;
- Phase VII/VIII run records;
- Track B full-run models;
- S15 summary tables;
- PR #34 endpoint re-scoring.

**Blocking items, in order:**
1. G05 Gap Closure pilot 01, the only level-2 evidence;
2. B11 and C11 deltas, the proposed integration base;
3. A11 compact checkpoints, the consolidation witness;
4. S09 continuation evidence, the protection negatives;
5. the S15 parents, for full replay of the controllability negative.

## 5. Connections to existing research

These are not novelty assessments. Titles are recalled, and each should be checked against the paper before citation.

| CIE topic | closest established work | what it implies for CIE |
|---|---|---|
| P12 RSI definitions | Schmidhuber, *Gödel machines* (2003); Yudkowsky & Herreshoff, *Tiling agents* (2013); Zelikman et al., *Self-Taught Optimizer (STOP)* (2023); Zhang et al., *Darwin Gödel Machine* (2025) | STOP and DGM operationalise "improver improves itself" with empirical, not proof-based, acceptance. Their main confounds (benchmark overfitting, compute growth, reward hacking) are exactly P12's controls. Use their designs as the baseline the CIE design must beat in rigour. |
| Self-referential learning | Irie, Schlag, Csordás & Schmidhuber, *self-referential weight matrix* (2022); Kirsch & Schmidhuber, *self-referential meta learning* (2022) | They give a concrete level-4 substrate: the update rule is part of the state it updates. |
| P09 learned developmental policies | Andrychowicz et al. (2016); Metz et al., *VeLO* (2022); Chen et al. *L2O primer* (2021, already cited in S15) | Learned optimisers often reduce to schedules and generalise poorly outside the meta-training distribution, consistent with C11's forecaster and CIE-38. |
| P06 continual plasticity | Kirkpatrick et al., *EWC* (2017); Farajtabar et al., *OGD* (2020); Saha et al., *GPM* (2021); Rusu et al., *Progressive networks* (2016); Dohare et al., *Loss of plasticity in deep continual learning* (2024) | GPM and OGD are null-space protection (P02/P06). Progressive networks are structural protection (P03). Dohare et al. show plasticity loss under long non-stationary training and propose continual backprop. These are mandatory baselines for any "unrestricted continual learning" claim. |
| P07 function-preserving reorganisation | Chen et al., *Net2Net* (2016); Wei et al., *Network morphism* (2016); pruning and lottery-ticket literature | Function-preserving growth and retirement are established. The CIE contribution must be *selection and verification* of reorganisations, not their existence. |
| P04 identifiability | Locatello et al., *unsupervised disentanglement impossibility* (2019); Schölkopf et al., *causal representation learning* (2021); Mitchell, *version spaces* (1982); teaching dimension (Goldman & Kearns) | P04's impossibility remarks are instances of known results. Version spaces and teaching dimension give the right sample-complexity language for C06/C08. |
| P05/P10 libraries and procedures | Ellis et al., *DreamCoder* (2021); Palmarini et al. (already cited) | DreamCoder's wake–sleep library growth is the canonical level-2 system (accumulated library makes later search cheaper). It is the comparator for Gap Closure, and it does not by itself improve its own search policy. |
| P03 compilation | Weiss et al., *RASP* (2021); Lindner et al., *Tracr* (2023) | Compiling programs into transformer weights is established. P03's contribution is the protected hybrid and the interface ablation. |
| P04 §3 / P08 §1 | Moore (1956) minimisation; bisimulation; interval / abstract-interpretation verification of networks (e.g. CROWN, DeepPoly) | Use these for exact closure and for non-vacuous recurrent error bounds (S09's global bound was vacuous). |
| Rounding sensitivity (doc 61) | Floating-point non-determinism and seed variance in deep learning | Chaotic sensitivity makes per-seed attribution ill-posed. Report distributions and include rounding-perturbation nulls. |

## 6. Unresolved prerequisites for bounded RSI

Each is stated as a falsifiable capability.

1. **E — evidential substrate.** Every claimed result is replayable from durable, hash-verified artifacts by a party
   other than its author. *Status: not met for P04–P12.*
2. **N — numerical-population validity.** Conclusions hold as distributions over seeds and over rounding-level
   perturbations. *Status: not met. Per-seed causal claims are trajectory-specific (doc 61).*
3. **D — diagnosis without supplied certificates.** The system identifies which of the eight P09 failure causes holds,
   from permitted observations, on unfamiliar failures, with calibrated abstention. *Status: controlled diagnosis only
   (C11). The forecaster fails to transfer.*
4. **C — consequence prediction.** The system predicts the effect of a *developmental action* (a parameter update,
   reorganisation or compilation) on an *independent* future objective better than matched schedules. *Status: S15
   negative (cross-panel ρ mean −0.065, per-parent −0.81 to 0.60).*
5. **A — autonomous reorganisation.** The system proposes, from a declared grammar and without supplied equivalences,
   a function-preserving transformation that measurably lowers the cost of a *subsequent* acquisition. *Status:
   researcher-supplied (A11, B11); no autonomous arm has run.*
6. **L — continual learning with genuine plasticity.** Sequential acquisition with whole-network eligibility,
   non-trivial parameter movement, retained incumbents and new-task *generalisation*. *Status: protection retains;
   learning under protection does not generalise (S09, Phase VIII); unprotected learning forgets.*
7. **P — verified policy improvement (level 3).** D₁ beats D₀ on fresh task families at matched knowledge, compute and
   retention, replicated over improver randomness. *Status: not attempted.*
8. **R — recursive improvement (level 4).** The improved improver, acting on itself or on the next policy, produces a
   further verified improvement that an unimproved improver does not, under §3's attribution criterion. *Status: not
   attempted; the definition needs §3's corrections first.*

Only prerequisites 1 and 2 are pure engineering and statistics. Prerequisites 3–4 are the scientific core, and the
record says they are where things fail.

## 7. Roadmap (independently justified)

**Ordering principle.** Do not attempt P/R (levels 3–4) until C (consequence prediction) works. A policy that cannot
predict the consequences of its actions can improve only by blind search, and blind search with an immutable verifier
is "an unchanged external optimiser applied repeatedly", which P12 itself excludes.

### R0 — Evidence recovery (blocking; weeks, not months)

- Upload the blocking archives (§4) to durable storage this session can read, for example a release asset or LFS on a
  dedicated branch. Verify every hash.
- Re-run the C11 and B11 training-only handoffs and the S09 evidence through *their own* code. Report agreement.
- Until then, label every T/L/C number in the manuscripts "reported, unverified".

### R1 — Population and numerical validity (prerequisite N; cheap)

- For each headline per-seed claim, run 12 or more seeds, plus a rounding-perturbation null: the same seed under
  thread-count and kernel variants.
- Report the outcome distribution and the fraction of outcomes that flip under rounding.
- Apply this to the PR #34 crossing before interpreting any stream effect.
- Decision gate: claims whose sign flips under rounding are reported as trajectory-specific only.

### R2 — Consequence prediction (prerequisite C; the scientific core)

- Build a benchmark of developmental actions: gradient steps, null-space steps, compilation, retirement and
  reorganisation. For each, measure its effect on independent future objectives from immutable parents.
- Train consequence predictors of increasing strength against matched baselines: schedules, displacement-matched
  resets, survivor rules and random.
- The gate is calibrated, out-of-family predictive skill above the best baseline, replicated over parents.
- This directly extends S15 and C11 and tests the "information, not capacity" hypothesis (finding 7).
- **Status, 29 November 2026 (NRI docs 63 and 64): first slice done; gate partially met.**
  - **Scope covered:** one action family only (group-local gradient steps). The null-space, compilation, retirement
    and reorganisation actions are not yet built.
  - **Passes the gate:** the executed calibration rollout (p3) beats every baseline in all 24 learners, across T, P,
    H and H→T (median ρ 0.83–0.975).
  - **Fails the gate:**
    - first-order Taylor, which is also anti-aligned with the acquisition-plus-retention consequence;
    - learned predictors fitted on trained networks, which transfer poorly to the other types.
  - **Confounds:**
    - the relative step size is unmatched in its functional effect across types;
    - the registered consequence is capped at zero headroom for all P/H learners (doc 64 §64.8), so P/H were scored only on damage.
  - **Not yet met:** a predictor cheaper than executing the action. R6 remains gated.
  - **Proposed next:** R2b, with functional step calibration, a second-order predictor and the further action
    families (doc 64 §64.6).

### R3 — Read access and pathway selection (bridges P03 and P06)

- Run the registered Phase IX factorial (doc 62), which separates availability, accessibility, causal sensitivity and
  reuse.
- If read restriction is the operative variable, it gives a mechanistic handle on **why** protected learning fails to
  generalise (S09/E). Rendering shortcuts are always available unless reads are restricted.

### R4 — Autonomous reorganisation (prerequisite A)

- Declared grammar: retirement, factor sharing, gauge shift, relocation.
- Families with a planted, verifiable equivalence; families with near-equivalences that fail numerically (P08); and
  families where no reorganisation helps.
- Arms:
  - autonomous proposal from training-only evidence;
  - exhaustive bounded search;
  - researcher-supplied (upper reference);
  - no-op;
  - growth (Net2Net).
- The outcome is the cost of the **next** acquisition, not rank or vacancy, with failed proposals charged.

### R5 — Continual learning with plasticity (prerequisite L)

- A long sequential curriculum (≥ 12 tasks, related and unrelated) with persistent optimiser state.
- Baselines are mandatory: EWC, OGD/GPM, progressive networks and continual backprop.
- Measures: retention, new-task generalisation (withheld combinations, not renderings), parameter movement per block,
  and plasticity over time (Dohare-style).
- Unrestricted eligibility as P06 defines it. Report the capacity frontier: when retention and acquisition trade off.

### R6 — Verified policy improvement (level 3; only after R2 passes)

- Bounded, inspectable D (e.g. a scoring rule over R2's action benchmark).
- Fresh task families per evaluation; a matched-compute frozen D₀ with identical knowledge snapshots; replicated
  improver runs; the full cost charged.

### R7 — Recursive improvement (level 4; only after R6 passes)

- Adopt the corrected definition from §3: self-application, or an explicit fixed top level G.
- Require two generations, each evaluated on challenge families disjoint from all selection data.
- Requirements:
  - replicated improver randomness;
  - matched compute;
  - rollback / ablation of M₁;
  - a registered effect size.
- Containment as in P11 §4. External, immutable verification is required, both as safety and as a logical necessity
  (§3).

**Expected outcome to plan for.** On present evidence the likeliest result of R2 is a negative or a narrow positive.
That would localise the obstruction to consequence information, which is itself the result P12 asks for ("a failed
outcome should localise the obstruction").

## 8. Prioritised reproducibility plan

| # | item | needs | effort | value |
|---|---|---|---|---|
| 1 | Recover and hash-verify blocking archives (§4) | owner upload | low | unblocks everything |
| 2 | Re-score S15 from archive; full replay of 2 branches | S15 archive + parents | low | first CDC replay |
| 3 | Re-run C11 → B11 handoff (4 + 4 programs) through original code | B11 delta, C11 handoff | low | verifies the integration base |
| 4 | Gap Closure 01 growing vs frozen, re-run | its archive | medium | verifies the only level-2 evidence |
| 5 | S09 protected vs token-only vs random-basis, re-run | S09 archive | medium | settles whether protection matters |
| 6 | P01 witnesses under a rounding-perturbation null (s302 repair, s307 disruption) | local (doc 61 tooling) | low | trajectory vs mechanism |
| 7 | A11 gauge retirement on native endpoints | A11 compact checkpoints | medium | consolidation witness |
| 8 | PR #34 crossing with a rounding null per cell | local | medium | stream attribution validity |

Items 6 and 8 can start immediately in this repository. Items 1–5 and 7 need the owner to make the archives available.

## 8A. Addendum: CDC-B12 (PR #52) and CDC-C12 (PR #53), reviewed 28 November 2026

**Evidence tier: T.** Each PR adds a single Markdown file (40 and 33 lines) recording results and archive hashes.
Every artifact was "attached to the conversation" because the Library rejected all uploads. Nothing below is verified
against data. Where the owner-relayed summary and the PR text differ, **the PR text is used** and the difference is
noted.

### B12 — persistent development of one B10 lineage

| claim | status | finding |
|---|---|---|
| Six acquisitions plus one consolidation in one persistent model; 162,864/162,864 per precision | T, OK† | A single parent lineage (32002), so n = 1. Three of the six acquisitions are fitted native consumers drawn from a **supplied** feature and gate family. "Bounded constructive procedure, not unrestricted learning" (PR text) is the correct description. |
| Active-neuron consolidation creates usable capacity | T, OK† | This is the first native instance of the consolidate-then-acquire cycle that P07 called open, and it is worth replicating. Qualifications: classification is preserved but logits move by up to 54.3; the gate family is supplied; one lineage. C12 shows calibration-based retirement failing in rare nuisance contexts. Before this counts as a certificate, B12 must state whether its 162,864-decision grid covers **every** nuisance context of the finite domain, or only the same kind of sample. |
| "Developmental policy modification … improved subsequent acquisition" (4/6 vs 0/6) | T, **X** | The 0 → 4 gain comes from **adding acquired operations to the vocabulary**, which is knowledge accumulation (P12 level 2). The order change is not dominant: old-first solves 1, newest-first 4, and old-first uniquely solves one goal. The six follow-up goals are largely compositions of the *newly acquired* operations (squares of min, max, midpoint and difference), so a newest-first ordering is favoured by construction. This is not level-3 evidence. |
| Protected learning retains; unrestricted AdamW destroys | T, OK† | The comparison is protected versus naive. Before it says anything about continual learning methods, it needs the standard baselines: rehearsal/replay, EWC, OGD/GPM and lower learning rates or more steps. Unrestricted AdamW at learning rate 1e-4 losing about 86% of old decisions in 40 updates is extreme enough that the optimiser configuration (weight decay, warmup, reset coefficients) should be reported. |
| Bitwise AND deferred | T, OK | A correct abstention, preserved as a negative result. |

### C12 — diagnosis, reorganisation, selection and mechanism improvement

| claim | status | finding |
|---|---|---|
| Diagnosis 285/309; mixed conditioning + interference 0/24 | T, OK† | Constructed panel with supplied probes, as stated. The 0/24 failure (the obstruction corrupts its own measurement) is an important negative. |
| 24 indistinguishable world pairs | — | **Verified.** For G = F + (a−u)(b−v) mod 7, observed only where a = u or b = v, the two functions agree on the 13 observed cells and differ on all 36 others (24 × 36 = 864). This is a sound and useful witness that abstention is necessary. |
| Calibration-based retirement fails in rare nuisance contexts; guard rolls back | T, OK | An important negative, consistent with P08. The "15 + 14 slots" initially qualified, then the 15-slot candidate failed 4/8,448 decisions. |
| Certificate selection 104/136 at 17% less work than exhaustive | T, OK† | Conditional replay of recorded observation sequences, not causal intervention (as stated). |
| Adaptive schedule selection | T, **X (omitted in summary)** | The PR records adaptive **5/48** versus frozen **8/48** (reuse-active 16/48), and **6 false acceptances** over 432 trajectories. The relayed summary gives neither figure. |
| "Improve a mathematical discovery mechanism — demonstrated" (inverse constraint search) | T, **X** | (i) The inverse method was designed by the **researcher agent**; the system's stage policy selected it from supplied alternatives. Under P12 that is external model-assisted research plus bounded selection, not the system improving its mechanism. (ii) Qualification is unchanged (33/36 both arms); the gain is work and time only. (iii) **Charging the recorded one-time proposal cost (0.645 s) makes it a net loss on the registered panel:** savings of 0.360 s (cold cache) or 0.206 s (adaptive run) over 36 contexts, break-even at about 65–112 contexts. The rewrite is a verified, exactness-preserving *efficiency* improvement whose amortisation has not been shown. |
| Second-level rewrite (packed index) slower on later families | T, OK | The correct negative. It is the selection-on-noise / distribution-shift failure predicted in §3: chosen on a 0.074 s gap that reversed on later families, with timing replication unreported. |
| Eleven sequential external registry acquisitions; rollback | T, OK† | Procedures accumulate in an **external** registry over an unchanged native model: knowledge accumulation with a safety guard. No native learning, as stated. |

### Effect on the audit's conclusions

- **Levels.** B12 and C12 add level-1 and level-2 evidence, a native consolidation-then-acquisition instance, a
  correctly failed level-4 attempt, and useful negatives (retirement under nuisance contexts, mixed-fault diagnosis).
- **No verified level-3 result yet.** The candidate (inverse search) was researcher-designed, did not change success
  rates, and has not recovered its proposal cost on the registered panel.
- **The roadmap is unchanged:**
  - R2 (consequence prediction) is still the gate;
  - C12's failed second level is direct evidence for §3's attribution requirements;
  - B12's consolidation should be replicated across ≥ 3 lineages, with an exhaustive nuisance-context certificate,
    before it is used as a building block for R4.

## 9. Recommended manuscript changes (not yet applied; awaiting owner review)

- **All papers:** give every number its evidence tier; separate the abstract claims backed by V/R evidence from those
  that are only reported.
- **P01:** add the reproducibility tiers; qualify the repair as 1/3 and post-registration; restate the critical-window
  claims as trajectory-specific.
- **P02:** report the per-parent cross-panel correlations.
- **P03:** label spent-per-success as post-registration and give its uncertainty; label bitwise retention as structural.
- **P04:** state the codomain in the Z₁₂ proposition; add teaching-dimension and version-space framing.
- **P05:** add the C09/C10 false acceptances; correct "unresolved" to "correctly abstain".
- **P06:** S09: closed-form fit versus Adam 0/7, and the token-only control.
- **P07:** B11 is a full-lattice fit.
- **P08:** add the invariance hypothesis.
- **P11:** remove "fourteen callable functions" or source it.
- **P12:**
  - define how M changes (self-application, or a fixed top level);
  - add the replication, disjoint-challenge and matched-compute attribution criteria;
  - state no-free-lunch relativity and the Löbian rationale for external verification.
