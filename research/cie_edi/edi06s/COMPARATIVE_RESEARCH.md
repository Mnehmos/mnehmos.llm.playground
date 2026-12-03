# EDI06S comparative architectural research

This document records which ideas from eight external systems EDI06S adopts, adapts or
rejects, and why. Each bibliographic entry was checked by web search during this session
(sources at the end). Characterizations of each system are limited to what those sources
state. Where this document says what EDI06S *does*, the claim is about our code and
results, not about the cited systems.

The supplemental directive's diagnosis is that sparse semantic memory (EDI06) removed
exhaustive **allocation** but kept exhaustive **representation**: every stored key is a
complete 2ⁿ-lane truth table. The directive asks for identities, sharing and equivalence
that do not require complete tables. It asks that observation be replaced by structural
or proof certificates only where sufficiency is mathematically established.

## 1. Summary table

| System | Core idea (from the sources) | EDI06S adopts | EDI06S rejects or defers |
|---|---|---|---|
| **ABC** (Brayton & Mishchenko); FRAIGs (Mishchenko, Jiang, Chatterjee, Brayton) | AND-inverter graphs. Structural hashing finds an existing node with the same fanins (up to permutation), so there are no isomorphic subgraphs. Random simulation proposes candidate equivalences; SAT or BDDs prove or refute them ("SAT sweeping"). A *functionally reduced* AIG has no two nodes with the same function. | Structural hashing on canonical child pairs (`strash`). Functional reduction as the class invariant (Lean `FR`, `fr_exact`). Signature-proposed candidates with an exact check. Counterexamples become new simulation points. | We use NAND, not AND plus inverter edges; inversion is a NAND node. Checks are exhaustive over the *structural support* (`support_sufficient`) instead of SAT. There is no SAT solver in the neural substrate, and building one is out of scope. Resimulation is one lane per counterexample, not a 32/64-bit word (see §4, negative result). |
| **Equality saturation** (Tate, Stepp, Tatlock, Lerner, POPL 2009); **egg** (Willsey et al., POPL 2021) | Optimizations become equality analyses over a shared representation (PEGs, e-graphs) until saturation. A profitability heuristic then *extracts* one program. egg's *rebuilding* defers invariant maintenance to phase boundaries. | Equivalence classes with **retained alternative members** (an e-class with several e-nodes). Extraction of a circuit-optimal member (`c_best`) that is separate from the stable class id. Rewrites as verified equalities (`rule_*`). | No saturation: rules fire only on the node being ingested, and there is no global rewrite loop. No deferred rebuilding: the invariant is maintained at every write. The class id never changes (stable identity), whereas e-graph union-find may change canonical ids. |
| **BDDs** (Bryant, IEEE TC 1986) | Reduced ordered BDDs: a fixed variable order plus removal of redundant and duplicate vertices give a canonical DAG, so equality is a pointer comparison. | The goal of identity by structure, which is canonical where it can be established. Support-restricted reasoning (variables outside the support are irrelevant). | Canonical forms are not adopted. A canonical BDD can be exponential in size, and canonicity under arbitrary NAND structure needs global normalization. EDI06S is *semi-canonical*, as FRAIGs are: identity is exact via `FR`, but structure is not normalized. |
| **DreamCoder** (Ellis et al., PLDI 2021) | Wake-sleep library learning. Programs solve tasks; a refactoring step (e-graph-based, per the paper) extracts reusable components into a growing library; a neural recognition model guides search. | The idea that solved instances produce reusable knowledge is carried into **EDI07**. There, verified equivalences found by EDI06S checks become reusable rewrite rules. | No neural search policy and no Bayesian program prior. EDI07 generalizes only verified identities (substitution-sound), not stochastic abstractions. |
| **Stitch** (Bowers et al., POPL 2023) | Corpus-guided top-down search for shared abstractions over a set of programs. Reported as 3–4 orders of magnitude faster than DreamCoder's deductive library learning. | The corpus view: abstractions are selected by measured reuse across the corpus. EDI07 scores candidate rules by the checks they would have saved. | Top-down abstraction search over lambda terms is not reproduced. Our "programs" are NAND circuits, and our abstractions are equalities, not lambda abstractions. |
| **NeuroLISP** (Davis, Katz, Gentili, Reggia, Neural Networks 2022) | An attractor neural network that stores and executes LISP programs, using itinerant attractor working memory, top-down gating and fast associative learning. Demonstrated on first-order unification. | It validates the lineage's premise: symbolic structure (pointers, environments) can be held in a neural substrate and manipulated by gated associative memory. Our CAM structural hash and pointer chasing play the same role. | Attractor dynamics are not used. The EDI cell is a fixed threshold NAND, and memory is explicit associative storage. NeuroLISP's unification is a candidate mechanism for EDI07 pattern matching; we use exact structural matching instead. |
| **OOPS** (Schmidhuber, Machine Learning 2004) | Solves a sequence of problems, reusing earlier solutions. Program search is time-optimal in a specific sense (it builds on Levin search). | The *lifecycle* view: the cost of a mechanism includes later problems that it makes cheaper. That is why EDI06S measures retention by **replay cost** (§3 item 4) and not only by storage. | No universal program search. No self-modification: autonomous recursive self-improvement is excluded by the work order. |
| **NARS** (Pei Wang) | Reasoning under the Assumption of Insufficient Knowledge and Resources (AIKR). Conclusions are the best available under current knowledge and resources, and they are revisable. | The explicit three-way verdict, carried into EDI07: *verified equivalence*, *refuted* and *unresolved* (signature agreement without a check). EDI06S never lets "unresolved" authorize a merge (`sig_insufficient`). | Non-axiomatic truth values are not adopted. EDI06S merges only on proof: a rule, congruence, a support-sufficient check, or complete observation. The `sig_trust` control shows what accepting "best available" evidence does to exactness. |

## 2. How the directive's items map to mechanisms

| # | Directive item | EDI06S mechanism | Evidence |
|---|---|---|---|
| 1 | Stable executable identities without truth tables | Node id = slot; definition = canonical child pair; class id never renamed | `run.py geometry`: class id equality matches the reference function equality exactly (S0, S2) |
| 2 | Structural hashing and shared intermediates | CAM on `(n_a, n_b)`; repeated subcircuits resolve to one node | Strash hits in every policy; T `strash_congr` |
| 3 | Proof-certified equivalence classes | `n_rep`, `n_isrep`, `c_best`; merges only by rule, strash, check or complete observation | T `fr_exact`, `addNew_preserves`, `addMember_preserves`; audit `member_function_equals_class` |
| 4 | Retain equivalent representations when reuse may justify the cost | `retain=True` writes merged nodes as members | Replay phase: S2 against S2+retain |
| 5 | Tree-, circuit- and lifecycle-optimal retention | `n_tree` (tree cost), cone size by backward marking (circuit), replay cost against storage (lifecycle) | `tree_optimal_differs_from_circuit_optimal`; `stable_id_member_not_circuit_optimal` |
| 6 | Selective observation driven by unresolved distinctions | Points added only from counterexamples to failed checks | `points_added` = `check_refuted`; T `refine_separates`, `refine_keeps` |
| 7 | Certificates replace observation only when sufficient | Complete observation ⇒ merge; support-reduced check; no merge on bare signature agreement | T `complete_sufficient`, `support_sufficient`, `sig_insufficient`; controls `support_cut`, `sig_trust` |
| 8 | Full cost of obtaining, retaining and verifying certificates | Per-region activations, lane-evaluation counters, storage bits, replay cost | `results/geometry_n*.json` |
| 9 | Preserve EDI05–06 machine, knowledge and regressions | `EDI06S(EDI06)`; all EDI06 experiments re-run through EDI06S | `results/regress.json`, `results/main06.json` (bitwise state comparison) |
| 10 | Lean, correspondence audit, adversarial controls | `E06S_Struct.lean`; `audit()` against `reference06s`; three negative controls | `LEAN_HANDOFF.md`, `results/controls.json` |

## 3. Design decisions forced by the comparison

1. **Semi-canonical, not canonical (BDD vs FRAIG).**
   - A canonical form would make equivalence a pointer comparison, but no polynomial
     canonical form exists for arbitrary NAND circuits.
   - EDI06S takes the FRAIG route: structure is not normalized, but the functional-
     reduction invariant makes class ids exact (`fr_exact`).
2. **Stable ids vs extraction (e-graphs).**
   - Union-find in e-graphs may re-canonicalize ids. EDI06S never renames a class.
   - Optimality is recovered by *extraction* (`c_best`), so external references (module
     outputs, `cid`) stay valid forever.
   - This is the stability vs optimality trade-off the directive raises in "tree-optimal,
     circuit-optimal and lifecycle-optimal".
3. **Exact checks without SAT (ABC).**
   - Exhaustive evaluation is confined to the *joint structural support* and the *joint
     cone*.
   - It is sufficient by `support_sufficient`. Its cost is 2^|S| lanes times the cone
     size, not 2ⁿ lanes times the store size.
4. **Refutation is cheap; proof is not.**
   - A single lane refutes (`sig_refutes`).
   - No set of points short of complete coverage proves (`sig_insufficient`).
   - The measured consequence (§4) is that checks of *true equivalences* dominate S2's
     semantic work. That is the direct motivation for EDI07: replace recurring checks with
     learned, substitution-sound rewrite rules (the DreamCoder and Stitch idea, restricted
     to verified identities).

## 4. Negative results recorded during development (n = 10 development workload)
- **Global resimulation dominates S2.**
  - Each counterexample point re-evaluates every representative by pointer reads through
    the one-hot memory model.
  - 172 points cost 19.6 G activations, against 25.6 G for the whole S0 run.
  - 32 seeded random initial points (ABC-style random simulation first) halve the
    refutations (84), but resimulation still dominates.
  - Batching lanes into words, as ABC does, would amortize the pointer reads. It is not
    implemented here.
- **Check scratch sized to the store** (initial implementation): check cost scaled with
  node capacity. A cone-local scratch buffer (rows = leaves + cone, child pointers
  translated by associative match) reduced `check_eval` from 15.8 G to 0.39 G. This is
  the version reported.
- **Exhaustive checks of true equivalences dominate the lane work:**
  - about 1.40 M of 1.54 M lane evaluations;
  - against 0.96 M lane evaluations for complete truth tables (S0);
  - because many merged pairs have support 8–10.
  So at n = 10, *proving* equivalence by observation costs as much as full observation.
  The structural and proof routes (rules plus strash) resolve most gates without any
  observation. The remainder needs proof reuse (EDI07).

## Sources
- NeuroLISP: [author PDF](https://www.cs.umd.edu/~grpdavis/papers/neurolisp.pdf); [Weill Cornell record](https://vivo.weill.cornell.edu/display/pubid34894482)
- DreamCoder: [MIT author PDF](https://people.csail.mit.edu/asolar/papers/EllisWNSMHCST21.pdf); [PLDI 2021 page](https://pldi21.sigplan.org/details/pldi-2021-papers/55/DreamCoder-Bootstrapping-Inductive-Program-Synthesis-with-Wake-Sleep-Library-Learnin); [MIT DSpace](https://dspace.mit.edu/handle/1721.1/145949)
- Stitch: [arXiv 2211.16605](https://arxiv.org/abs/2211.16605v2); [POPL 2023 page](https://popl23.sigplan.org/details/POPL-2023-popl-research-papers/41/Top-Down-Synthesis-For-Library-Learning)
- ABC / FRAIG: [ABC home page](https://people.eecs.berkeley.edu/~alanmi/abc/abc.htm); [FRAIG paper](https://courses.e-ce.uth.gr/ECE431/papers/fraigs03.pdf); [FRAIG research overview](https://people.eecs.berkeley.edu/~alanmi/research/fraigs/index.htm); [ICCAD 2006 CEC paper](https://websrv.cecs.uci.edu/~papers/iccad06/papers/11B_1.pdf)
- Equality saturation: [Lerner POPL 2009 page](https://www.cs.cornell.edu/~lerner/papers/popl09.html); [LMCS 2011 journal version](https://lmcs.episciences.org/1016)
- egg: [arXiv 2004.03082](https://arxiv.org/abs/2004.03082v3); [NSF PAR copy](https://par.nsf.gov/servlets/purl/10224915)
- BDDs: [CMU repository record](https://kilthub.cmu.edu/articles/journal_contribution/Graph-Based_Algorithms_for_Boolean_Function_Manipulation/6622400); [Bryant DAC 1985 version](https://www.cs.cmu.edu/~bryant/pubdir/dac85.pdf)
- OOPS: [arXiv cs/0207097](https://arxiv.org/abs/cs/0207097); [ML Anthology](https://mlanthology.org/mlj/2004/schmidhuber2004mlj-optimal)
- NARS: [NARS introduction](https://cis.temple.edu/~pwang/NARS-Intro.html); [Wang 1995 thesis](https://cis.temple.edu/~wangp/Publication/thesis.pdf)
