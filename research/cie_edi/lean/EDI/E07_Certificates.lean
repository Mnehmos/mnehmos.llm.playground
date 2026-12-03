/-
  Kernel-checked certificate C7 about the lemma memories learned by EDI07
  (`edi07/results/rules_n{6,8,10}.json`, generated into `E07CertData.lean`).
  Built by the separate target `lake build EDI07Cert`.

  Each stored rule is an identity between two NAND DAGs over `k` formal variables.  The
  kernel decides equality of the complete `2^k`-lane truth tables; `table_identity_subst`
  (O15.b) then makes every stored rule a *universal* identity, sound under every
  substitution, i.e. at every place the machine may apply it, in any circuit and at any
  number of inputs.  This certifies the persisted lemma memory, not the matcher: whether
  a match binds the variables consistently is O11 `tryRules_sound` (model) plus the
  experimental audit.
-/
import EDI.E07CertData
import EDI.O15_Abstraction

namespace EDI
open Expr

def lemmaOK (p : Nat × Expr × Expr) : Bool :=
  decide (p.2.1.VarsLt p.1) && decide (p.2.2.VarsLt p.1) && (tt p.1 p.2.1 == tt p.1 p.2.2)

theorem lemmaOK_universal {p : Nat × Expr × Expr} (h : lemmaOK p = true) (σ : Nat → Expr) :
    Equiv (p.2.1.subst σ) (p.2.2.subst σ) := by
  simp only [lemmaOK, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact table_identity_subst h.1.1 h.1.2 h.2 σ

theorem lemmas_universal {R : List (Nat × Expr × Expr)} (h : R.all lemmaOK = true) :
    ∀ p ∈ R, ∀ σ, Equiv (p.2.1.subst σ) (p.2.2.subst σ) :=
  fun p hp σ => lemmaOK_universal (List.all_eq_true.1 h p hp) σ

/-- **C7 (n = 6)** Every rule in the lemma memory learned at n = 6 is a universal identity. -/
theorem edi07_n6_checked : edi07RulesN6.all lemmaOK = true := by decide +kernel
theorem edi07_n6_universal : ∀ p ∈ edi07RulesN6, ∀ σ, Equiv (p.2.1.subst σ) (p.2.2.subst σ) :=
  lemmas_universal edi07_n6_checked

/-- **C7 (n = 8)** -/
theorem edi07_n8_checked : edi07RulesN8.all lemmaOK = true := by decide +kernel
theorem edi07_n8_universal : ∀ p ∈ edi07RulesN8, ∀ σ, Equiv (p.2.1.subst σ) (p.2.2.subst σ) :=
  lemmas_universal edi07_n8_checked

/-- **C7 (n = 10)** -/
theorem edi07_n10_checked : edi07RulesN10.all lemmaOK = true := by decide +kernel
theorem edi07_n10_universal : ∀ p ∈ edi07RulesN10, ∀ σ, Equiv (p.2.1.subst σ) (p.2.2.subst σ) :=
  lemmas_universal edi07_n10_checked

/-- **Negative control.** The memory with one rule's right-hand root redirected (the
`controls` experiment) fails the certificate. -/
theorem edi07_corrupt_rejected : edi07RulesCorrupt.all lemmaOK = false := by decide +kernel

end EDI
