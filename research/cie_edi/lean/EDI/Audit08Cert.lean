/- Axiom audit for C8 (lake build EDI08Cert first). Run: lake env lean EDI/Audit08Cert.lean -/
import EDI.E08_Certificates
#print axioms EDI.admitAgrees_sound
#print axioms EDI.admitted_universal
#print axioms EDI.edi08_admit_n6_intact
#print axioms EDI.edi08_admit_n6_semantic
#print axioms EDI.edi08_admit_n6_multi
#print axioms EDI.edi08_admit_n6_structural
#print axioms EDI.edi08_admit_n8_intact
#print axioms EDI.edi08_admit_n8_structural
#print axioms EDI.edi08_admit_n8_semantic
#print axioms EDI.edi08_admit_n8_multi
#print axioms EDI.edi08_admit_n6_multi_rejects
#print axioms EDI.edi08_admit_n8_multi_rejects
#print axioms EDI.edi08_admit_n6_multi_admitted_universal
#print axioms EDI.edi08_const_n6_checked
#print axioms EDI.edi08_const_n6_universal
#print axioms EDI.edi08_const_n8_checked
#print axioms EDI.edi08_const_n8_universal
#print axioms EDI.edi08_const_n6_nonvacuous
