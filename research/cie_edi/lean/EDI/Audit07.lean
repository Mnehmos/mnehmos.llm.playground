/- Axiom audit for EDI07 lemma-memory model theorems (default build).
   Run: lake env lean EDI/Audit07.lean -/
import EDI.E07_Lemma
#print axioms EDI.instance_not_general
#print axioms EDI.general_gives_instance
#print axioms EDI.subst_subst
#print axioms EDI.deepen_sound
#print axioms EDI.rule_apply_sound
#print axioms EDI.rule_resolves_candidate
#print axioms EDI.store_preserves
#print axioms EDI.migrate_preserves
#print axioms EDI.corrupt_breaks
#print axioms EDI.table_identity_subst
#print axioms EDI.partial_identity_not_stable
