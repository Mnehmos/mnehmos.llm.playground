/-
  CIE_FV02 — Root Module & Complete Kernel Dependency Audit (`#print axioms`)

  Unified reusable Lean 4.32.1 formal library for CIE-FV02:
    - CIE_FV02.Foundations           (unified OrderedField, Rat non-vacuity, Cauchy-Schwarz, parallelogram)
    - CIE_FV02.AuditCorrections      (Section 2 scope corrections & formal counterexamples)
    - CIE_FV02.MultiConstraint       (Section 3 multi-constraint C, uniqueness, KKT, Farkas/ball infeasibility)
    - CIE_FV02.NonlinearPreservation (Section 4 finite-step nonlinear bridge, PL deadband, positive-curvature impossibility)
    - CIE_FV02.RenewableFreedom      (Section 5 5-level hierarchy, exact N&S I1/I2/I3 structural isolation)
    - CIE_FV02.RecurrentSemantics    (Section 6 explicit RoutedRNNCell, autoregressive prefix induction, token-flip CE)
-/

import CIE_FV02.Foundations
import CIE_FV02.AuditCorrections
import CIE_FV02.MultiConstraint
import CIE_FV02.NonlinearPreservation
import CIE_FV02.RenewableFreedom
import CIE_FV02.RecurrentSemantics

-- Foundations
#print axioms CIE_FV02.instOrderedFieldRat
#print axioms CIE_FV02.dot_sq_le_normSq_mul_normSq
#print axioms CIE_FV02.parallelogram_identity

-- Section 2: Audit Corrections & Counterexamples
#print axioms CIE_FV02.AuditCorrections.ce21_weight_decay_helps_when_grad_aligned_with_param
#print axioms CIE_FV02.AuditCorrections.weight_decay_first_order_harm_iff
#print axioms CIE_FV02.AuditCorrections.weight_decay_second_order_harm_at_minimum
#print axioms CIE_FV02.AuditCorrections.total_update_safe_proj_strict_unique
#print axioms CIE_FV02.AuditCorrections.ce23_bounded_displacement_not_behavioral_preservation
#print axioms CIE_FV02.AuditCorrections.ce24_asymmetric_slot_fails_at_step_one

-- Section 3: Multiple-Constraint Optimizer Preservation
#print axioms CIE_FV02.MultiConstraint.feasibleC_midpoint
#print axioms CIE_FV02.MultiConstraint.multi_constraint_projection_unique
#print axioms CIE_FV02.MultiConstraint.multi_constraint_kkt_sufficient
#print axioms CIE_FV02.MultiConstraint.farkas_conic_infeasibility
#print axioms CIE_FV02.MultiConstraint.ball_coupled_infeasibility
#print axioms CIE_FV02.MultiConstraint.ce35a_conflicting_constraints_empty
#print axioms CIE_FV02.MultiConstraint.ce35b_ball_infeasible_empty
#print axioms CIE_FV02.MultiConstraint.two_constraint_active_closed_form
#print axioms CIE_FV02.MultiConstraint.new_task_descent_blocked_by_incumbent_cone
#print axioms CIE_FV02.MultiConstraint.complete_adamw_displacement_multi_safe

-- Section 4: Finite-Step Nonlinear Preservation
#print axioms CIE_FV02.NonlinearPreservation.deadband_boundary_feasible_iff
#print axioms CIE_FV02.NonlinearPreservation.pl_basin_deadband_feasibility
#print axioms CIE_FV02.NonlinearPreservation.ce43_positive_curvature_impossibility
#print axioms CIE_FV02.NonlinearPreservation.simultaneous_nonlinear_improvement_and_preservation

-- Section 5: Renewable Developmental Freedom
#print axioms CIE_FV02.RenewableFreedom.reclaimed_pathway_zero_interference_iff
#print axioms CIE_FV02.RenewableFreedom.reclaimed_pathway_meaningful_plasticity_iff
#print axioms CIE_FV02.RenewableFreedom.multi_wave_sustained_zero_drift_acquisition
#print axioms CIE_FV02.RenewableFreedom.level1_level2_not_implies_level3

-- Section 6: Verified Recurrent Neural Semantics
#print axioms CIE_FV02.RecurrentSemantics.matVec_Linf_bound
#print axioms CIE_FV02.RecurrentSemantics.routed_cell_step_discrepancy_verified
#print axioms CIE_FV02.RecurrentSemantics.autoregressive_prefix_preservation
#print axioms CIE_FV02.RecurrentSemantics.ce64_single_token_flip_invalidates_state_bound
