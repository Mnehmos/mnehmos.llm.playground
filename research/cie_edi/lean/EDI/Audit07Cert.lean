/- Axiom audit for the C7 kernel certificate (lake build EDI07Cert first).
   Run: lake env lean EDI/Audit07Cert.lean -/
import EDI.E07_Certificates
#print axioms EDI.lemmaOK_universal
#print axioms EDI.lemmas_universal
#print axioms EDI.edi07_n6_checked
#print axioms EDI.edi07_n6_universal
#print axioms EDI.edi07_n8_checked
#print axioms EDI.edi07_n8_universal
#print axioms EDI.edi07_n10_checked
#print axioms EDI.edi07_n10_universal
#print axioms EDI.edi07_corrupt_rejected
