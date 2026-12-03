/- Axiom audit for EDI06S structural/observational/proof geometry (default build).
   Run: lake env lean EDI/Audit06S.lean -/
import EDI.E06S_Struct
#print axioms EDI.rule_comm
#print axioms EDI.rule_zero
#print axioms EDI.rule_one_one
#print axioms EDI.rule_one
#print axioms EDI.rule_dneg
#print axioms EDI.rule_comp
#print axioms EDI.strash_congr
#print axioms EDI.VarsIn.mono
#print axioms EDI.eval_supp
#print axioms EDI.support_sufficient
#print axioms EDI.support_cut_unsound
#print axioms EDI.sig_refutes
#print axioms EDI.eval_lit
#print axioms EDI.eval_minterm
#print axioms EDI.minterm_varsLt
#print axioms EDI.sig_insufficient
#print axioms EDI.complete_sufficient
#print axioms EDI.fr_exact
#print axioms EDI.sigDistinct_reduced
#print axioms EDI.unique_candidate
#print axioms EDI.addNew_preserves
#print axioms EDI.addMember_preserves
#print axioms EDI.refine_separates
#print axioms EDI.refine_keeps
#print axioms EDI.count_complete_needs_distinct
#print axioms EDI.cex_fresh
