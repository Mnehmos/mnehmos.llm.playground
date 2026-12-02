# Counterexamples proved in Lean

Each entry is a theorem that refutes a natural but false strengthening of an obligation.
All of them are kernel-checked with `#print axioms` and listed in `lean/logs/axioms.txt`.

| # | Theorem | Refuted claim | Witness |
|---|---|---|---|
| 1 | `nonstrict_threshold_is_not_nand` (O1) | "Any threshold of the same weights gives NAND." | With `≥ 0` the cell is constantly 1. |
| 2 | `unobserved_point_breaks_identification` (O2) | "Partial observation identifies." | Flip the target at an unobserved point. |
| 3 | `zero_cost_cycle_counterexample` (O6) | "Closure + witness pointers certify optimality" without `κ ≥ 1`. | All-zero table, cyclic `true = NAND(false,false)`, `false = NAND(true,true)`. |
| 4 | `wraparound_unsound` (O6) | "Modular cost arithmetic is harmless." | In 8 bits, `127 + 128 + 1` wraps to 0. A wrapped write would record cost 0 for an entry whose witness costs 256. |
| 5 | `overflow_absent` (O6, a limitation) | "Bounded relaxation computes the optimum." | It computes the optimum truncated at `B`. |
| 6 | `nonuniform_error_unbounded_regret` (O9) | "Small error on abstention bounds regret." | Regret 100 with zero error on abstention. |
| 7 | `lossy_collision_not_equivalence` (O10) | "Key collision = semantic equivalence." | The 1-lane key collides `x₀` with `1`. |
| 8 | `nonhom_key_not_congruence` (O10) | "Any collision-based key composes." | Popcount: `x₀ ~ x₁` but `NAND(x₀,x₀) ≁ NAND(x₁,x₀)`. |
| 9 | `partial_local_certificate_unsound` (O11) | "A 3-lane check certifies a module edit." | `x₀ ∧ x₁` vs `x₀`. |
| 10 | `address_proxy_counterexample` (O12) | "A lower output address means a cheaper module." | Program `[(2,2),(4,0),(0,0)]`: 6 → 5 grows the live cone from 1 to 2. |
| 11 | `forward_reference_reads_zero` (O12) | "Neural reads fail loudly on bad addresses." | Gate 0 reading wire 5 silently yields 1. |
| 12 | `reclaim_live_dependency_breaks` (O14) | "Reclamation is always safe." | Tombstoning XOR-DAG node 2 changes the output. |
| 13 | `lifecycle_no_saving` (O14) | "Reorganization eventually pays off." | With no per-use saving it never does. |
| 14 | `partial_identity_not_stable` (O15) | "An identity seen on some lanes transfers." | `x₀ = 1` on lane `x₀=1` fails after substituting `0`. |
| 15 | `expansion_not_truth` (O16) | "Restoring consistency restores truth." | `{const false} ∪ {const true}`: consistent, confidently wrong at `false`. |
| 16 | `decision_count_insufficient` (O17) | "Zero host decisions ⇒ host-independent." | An uncounted clock-enable changes the trace. |
| 17 | `realizable_not_efficient` (O17) | "Finite-state realizable ⇒ efficiently realizable." | A 16-bit next-state function needing > 7000 NAND cells. |
| 18 | `edi03_n2_xor_tree_five` + `xor_dag_vs_tree` | "EDI03's halted table is the circuit (DAG) optimum." | XOR: tree 5, DAG 4. |
