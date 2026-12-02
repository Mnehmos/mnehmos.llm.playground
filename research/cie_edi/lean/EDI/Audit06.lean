/- Axiom audit for the EDI06 state certificates (requires `lake build EDI06Cert`).
   Run: lake env lean EDI/Audit06.lean -/
import EDI.E06_Certificates
#print axioms EDI.edi06_n4_checked
#print axioms EDI.edi06_n4_leaves
#print axioms EDI.edi06_n4_optimal
#print axioms EDI.edi06_n4_complete
#print axioms EDI.edi06_n5_checked
#print axioms EDI.edi06_n5_leaves
#print axioms EDI.edi06_n5_optimal
#print axioms EDI.edi06_modules_checked
#print axioms EDI.edi06_modules_correct
