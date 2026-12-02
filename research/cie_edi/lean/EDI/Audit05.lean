/- Axiom audit for the EDI05 state certificates (requires `lake build EDI05Cert`).
   Run: lake env lean EDI/Audit05.lean -/
import EDI.E05_Certificates
#print axioms EDI.edi05_store_checked
#print axioms EDI.edi05_store_optimal
#print axioms EDI.edi05_store_complete
#print axioms EDI.edi05_modules_checked
#print axioms EDI.edi05_modules_correct
