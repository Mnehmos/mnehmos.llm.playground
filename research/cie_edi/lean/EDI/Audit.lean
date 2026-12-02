/- Axiom audit: `lake env lean EDI/Audit.lean`.  Every theorem of the development.
   Expected output: no axioms, or a subset of {propext, Classical.choice, Quot.sound}. -/
import EDI
open EDI
-- EDI/Basic.lean
#print axioms EDI.Expr.VarsLt.mono
#print axioms EDI.Expr.eval_congr
#print axioms EDI.Equiv.refl
#print axioms EDI.Equiv.symm
#print axioms EDI.Equiv.trans
-- EDI/O01_Nand.lean
#print axioms EDI.neuron_realizes_nand
#print axioms EDI.nonstrict_threshold_is_not_nand
#print axioms EDI.neuron_output_binary
#print axioms EDI.eval_shannon
#print axioms EDI.functional_completeness
#print axioms EDI.transition_realizable
-- EDI/O02_Semantics.lean
#print axioms EDI.mem_allAsg
#print axioms EDI.length_allAsg
#print axioms EDI.restrict_mem
#print axioms EDI.asg_restrict
#print axioms EDI.tt_eq_iff_equiv
#print axioms EDI.identifies_iff_separates
#print axioms EDI.complete_observation_identifies
#print axioms EDI.unobserved_point_breaks_identification
#print axioms EDI.constants_identified_by_one_point
-- EDI/O03_Quotient.lean
#print axioms EDI.equiv_congr_ctx
#print axioms EDI.equiv_nand
#print axioms EDI.acost_fill
#print axioms EDI.cheaper_rep_in_context
#print axioms EDI.tt_nand
#print axioms EDI.pc_mono
#print axioms EDI.pc_keeps
#print axioms EDI.pc_covers
#print axioms EDI.pc_origin
#print axioms EDI.pc_layer
#print axioms EDI.cands_zero
#print axioms EDI.qinit_inv
#print axioms EDI.qstage_inv
#print axioms EDI.qrun_inv
#print axioms EDI.qrun_layer0
#print axioms EDI.quotient_coverage
#print axioms EDI.quotient_cheapest
#print axioms EDI.quotient_layer_unique
#print axioms EDI.quotient_seen_sound
-- EDI/O04_Preservation.lean
#print axioms EDI.txn_rejected
#print axioms EDI.interface_invariant
#print axioms EDI.firstFree_some
#print axioms EDI.firstFree_none
#print axioms EDI.anyMatch_iff
#print axioms EDI.bankStep_length
#print axioms EDI.bankStep_get
#print axioms EDI.bank_rejected
#print axioms EDI.bank_frame
#print axioms EDI.bank_step_cases
#print axioms EDI.uniq_after_set
#print axioms EDI.bank_uniq_preserved
#print axioms EDI.valB_lt
#print axioms EDI.lessAux_correct
#print axioms EDI.xor_four_nand
#print axioms EDI.mux_nand
-- EDI/O05_Construction.lean
#print axioms EDI.mem_leaves_var
#print axioms EDI.mem_leaves_const
#print axioms EDI.mem_cands
#print axioms EDI.cands_inv
#print axioms EDI.flatMap_congr'
#print axioms EDI.getD_append_left
#print axioms EDI.getD_snoc
#print axioms EDI.cands_append
#print axioms EDI.rawLayers_length
#print axioms EDI.rawLayers_stable
#print axioms EDI.raw_complete
#print axioms EDI.raw_sound
#print axioms EDI.closure_contains_all
-- EDI/O06_Bellman.lean
#print axioms EDI.closed_lower
#print axioms EDI.witness_upper
#print axioms EDI.bellman_exact
#print axioms EDI.bellman_recurrence
#print axioms EDI.bellman_unique
#print axioms EDI.zero_cost_cycle_counterexample
#print axioms EDI.overflow_absent
#print axioms EDI.wraparound_unsound
-- EDI/O07_Memory.lean
#print axioms EDI.step_mono
#print axioms EDI.step_preserves_inv
#print axioms EDI.children_rank_lower
#print axioms EDI.follow_rank
#print axioms EDI.no_pointer_cycle
#print axioms EDI.recon_correct
#print axioms EDI.stable_reference
-- EDI/O08_Termination.lean
#print axioms EDI.ranking_terminates
#print axioms EDI.pick_assoc
#print axioms EDI.pick_cases
#print axioms EDI.pick_none
#print axioms EDI.pick_le
#print axioms EDI.pick_some_l
#print axioms EDI.pick_some_r
#print axioms EDI.foldl_tround
#print axioms EDI.tournament_eq_argmin
#print axioms EDI.foldl_pick_singleton
#print axioms EDI.argmin_origin
#print axioms EDI.argmin_none
#print axioms EDI.argmin_le
#print axioms EDI.cand_some
#print axioms EDI.best_some
#print axioms EDI.writeBit_true
#print axioms EDI.step3_is_Step
#print axioms EDI.writeBit_bound
#print axioms EDI.nowrite_closure
#print axioms EDI.step3_eq_of_nowrite
#print axioms EDI.sum_map_le
#print axioms EDI.sum_map_lt
#print axioms EDI.term_step
#print axioms EDI.pot_step
#print axioms EDI.sweep_pot
#print axioms EDI.sweep_nochange
#print axioms EDI.sweep_inv
#print axioms EDI.pot_bound
#print axioms EDI.edi03_terminates
#print axioms EDI.rounds_inv
#print axioms EDI.edi03_nochange_round_optimal
#print axioms EDI.edi03_halted_table_optimal
-- EDI/O09_Judgment.lean
#print axioms EDI.argmax_mem
#print axioms EDI.argmax_ge
#print axioms EDI.regret_two_eps
#print axioms EDI.abstention_safety
#print axioms EDI.nonuniform_error_unbounded_regret
-- EDI/O10_Geometry.lean
#print axioms EDI.geometry_hom_and_sufficient
#print axioms EDI.hom_key_collisions_congruence
#print axioms EDI.lossy_collision_not_equivalence
#print axioms EDI.obsKey_hom
#print axioms EDI.nonhom_key_not_congruence
#print axioms EDI.enc_length
#print axioms EDI.enc_lt
#print axioms EDI.enc_prefix_inj
#print axioms EDI.padEnc_inj
#print axioms EDI.padEnc_length
#print axioms EDI.padEnc_lt
#print axioms EDI.length_allWords
#print axioms EDI.mem_allWords
#print axioms EDI.pigeonhole
#print axioms EDI.nodup_allAsg
#print axioms EDI.tt_length
#print axioms EDI.counting_lower_bound
#print axioms EDI.sixteen_input_function_needs_7000
-- EDI/O11_ProofCalculus.lean
#print axioms EDI.deriv_sound
#print axioms EDI.deriv_ctx
#print axioms EDI.matchP_sound
#print axioms EDI.tryRules_sound
#print axioms EDI.rewrite_sound
#print axioms EDI.local_certificate_global
#print axioms EDI.partial_local_certificate_unsound
-- EDI/O12_Editing.lean
#print axioms EDI.findFrom_some
#print axioms EDI.findFrom_none
#print axioms EDI.firstEq_spec
#print axioms EDI.firstEq_none
#print axioms EDI.module_fn_of_wtab
#print axioms EDI.edit_transaction
#print axioms EDI.edit_idempotent
#print axioms EDI.tick_frame
#print axioms EDI.chosen_not_done
#print axioms EDI.edit_inv
#print axioms EDI.budget_zero
#print axioms EDI.edit_budget
#print axioms EDI.m2_terminates
#print axioms EDI.address_proxy_counterexample
#print axioms EDI.forward_reference_reads_zero
-- EDI/O13_Observation.lean
#print axioms EDI.sufficient_iff_separated
#print axioms EDI.sufficient_iff_hits
#print axioms EDI.hitting_set_reduces
#print axioms EDI.cert_sound
#print axioms EDI.acquisition_one_probe
#print axioms EDI.proof_cost_pairs_k5
-- EDI/O14_Reorganization.lean
#print axioms EDI.evalD_unfold
#print axioms EDI.evalD_fuel
#print axioms EDI.val_gate
#print axioms EDI.val_leaf
#print axioms EDI.replace_preserves
#print axioms EDI.reclaim_node
#print axioms EDI.reclaim_preserves
#print axioms EDI.reclaim_live_dependency_breaks
#print axioms EDI.xor_dag_vs_tree
#print axioms EDI.lifecycle
#print axioms EDI.lifecycle_no_saving
-- EDI/O15_Abstraction.lean
#print axioms EDI.eval_subst
#print axioms EDI.identity_subst
#print axioms EDI.subst_varsLt
#print axioms EDI.subst_congr_args
#print axioms EDI.table_identity_subst
#print axioms EDI.partial_identity_not_stable
-- EDI/O16_Hypothesis.lean
#print axioms EDI.truth_consistent
#print axioms EDI.empty_version_space
#print axioms EDI.mem_versionSpace
#print axioms EDI.predict_sound
#print axioms EDI.predict_abstains_on_empty
#print axioms EDI.expansion_retention
#print axioms EDI.expansion_not_truth
-- EDI/O17_Closure.lean
#print axioms EDI.noninterference
#print axioms EDI.trace_equiv_implies_independent
#print axioms EDI.trace_determined
#print axioms EDI.decision_count_insufficient
#print axioms EDI.edi03_noninterference
#print axioms EDI.restrict_asg
#print axioms EDI.getElem?_idxOf
#print axioms EDI.map_idxOf
#print axioms EDI.ofTable_depends
#print axioms EDI.tt_of_computes
#print axioms EDI.realizable_not_efficient
-- EDI/Certificates.lean
#print axioms EDI.edi01_rules_checked
#print axioms EDI.edi01_rules_sound
#print axioms EDI.edi01_transfer_sound
#print axioms EDI.edi01_quotient_n2
#print axioms EDI.edi01_quotient_n3
#print axioms EDI.edi01_n2_two_missing
#print axioms EDI.tv_out
#print axioms EDI.tl_out
#print axioms EDI.tableCheck_sound
#print axioms EDI.edi03_n1_checked
#print axioms EDI.edi03_n2_checked
#print axioms EDI.edi03_n2_optimal
#print axioms EDI.edi03_n1_optimal
#print axioms EDI.edi03_n2_xor_tree_five
#print axioms EDI.edi04_trials_checked
#print axioms EDI.trialOK_spec
#print axioms EDI.edi04_trials_correct
#print axioms EDI.edi04_trial_count
-- EDI/E05_LiveEdit.lean
#print axioms EDI.liveCand_some
#print axioms EDI.bestLive_some
#print axioms EDI.bestLive_none
#print axioms EDI.editL_transaction
#print axioms EDI.editL_two_step
#print axioms EDI.editL_cost_mono
#print axioms EDI.address_proxy_counterexample_fixed
#print axioms EDI.forward_reference_refused
#print axioms EDI.editL_vs_edit
-- EDI/E05_Sparse.lean
#print axioms EDI.allIn_root
#print axioms EDI.sparse_lower
#print axioms EDI.sparse_witness
#print axioms EDI.sparse_exact_iff
#print axioms EDI.sparse_sound
