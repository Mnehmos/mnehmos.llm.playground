/-
  EDI-M01 obligation 13 — selective observation.

  Hypotheses `h ∈ Hs`, observable probes `x` with outcomes `obs h x`, and a
  decision target `t h` (e.g. the hypothesis' prediction at a query).  A probe
  set `O` is *sufficient* if hypotheses that agree on `O` agree on the target.

  * sufficiency ⇔ every target-disagreeing pair is separated by a probe in `O`;
  * this is exactly a hitting-set condition, and conversely every hitting-set
    instance is a sufficiency instance (so minimum sufficient probe sets inherit
    hitting-set hardness; no polynomial algorithm is claimed);
  * acquisition cost (probes bought) is distinct from proof cost (the size of a
    separation certificate, one witness per disagreeing pair).
-/
namespace EDI

section Obs
variable {H P Y T : Type}

def Sufficient (Hs : List H) (obs : H → P → Y) (t : H → T) (O : List P) : Prop :=
  ∀ h₁ ∈ Hs, ∀ h₂ ∈ Hs, (∀ x ∈ O, obs h₁ x = obs h₂ x) → t h₁ = t h₂

/-- **O13.a** Sufficiency iff every pair disagreeing on the target is separated. -/
theorem sufficient_iff_separated (Hs : List H) (obs : H → P → Y) (t : H → T) (O : List P) :
    Sufficient Hs obs t O ↔
      ∀ h₁ ∈ Hs, ∀ h₂ ∈ Hs, t h₁ ≠ t h₂ → ∃ x ∈ O, obs h₁ x ≠ obs h₂ x := by
  constructor
  · intro hs h₁ h₁m h₂ h₂m hne
    apply Classical.byContradiction
    intro hno
    apply hne
    apply hs h₁ h₁m h₂ h₂m
    intro x hx
    apply Classical.byContradiction
    intro hx'
    exact hno ⟨x, hx, hx'⟩
  · intro hsep h₁ h₁m h₂ h₂m hag
    apply Classical.byContradiction
    intro hne
    obtain ⟨x, hx, hx'⟩ := hsep h₁ h₁m h₂ h₂m hne
    exact hx' (hag x hx)

/-- A list of "sets" (indicator functions) is hit by `O`. -/
def Hits (F : List (P → Bool)) (O : List P) : Prop := ∀ S ∈ F, ∃ x ∈ O, S x = true

/-- The separation sets of all target-disagreeing pairs. -/
def sepFamily [DecidableEq Y] [DecidableEq T] (Hs : List H) (obs : H → P → Y) (t : H → T) : List (P → Bool) :=
  (Hs.flatMap fun h₁ => Hs.filterMap fun h₂ =>
    if t h₁ ≠ t h₂ then some (fun x => decide (obs h₁ x ≠ obs h₂ x)) else none)

/-- **O13.b (to hitting set)** Sufficiency is exactly hitting the family of
separation sets. -/
theorem sufficient_iff_hits [DecidableEq Y] [DecidableEq T] (Hs : List H) (obs : H → P → Y) (t : H → T) (O : List P) :
    Sufficient Hs obs t O ↔ Hits (sepFamily Hs obs t) O := by
  rw [sufficient_iff_separated]
  constructor
  · intro hsep S hS
    simp only [sepFamily, List.mem_flatMap, List.mem_filterMap] at hS
    obtain ⟨h₁, h₁m, h₂, h₂m, hS⟩ := hS
    split at hS
    · next hne =>
      cases hS
      obtain ⟨x, hx, hx'⟩ := hsep h₁ h₁m h₂ h₂m hne
      exact ⟨x, hx, by simpa using hx'⟩
    · contradiction
  · intro hhit h₁ h₁m h₂ h₂m hne
    have hmem : (fun x => decide (obs h₁ x ≠ obs h₂ x)) ∈ sepFamily Hs obs t := by
      simp only [sepFamily, List.mem_flatMap, List.mem_filterMap]
      exact ⟨h₁, h₁m, h₂, h₂m, by simp [hne]⟩
    obtain ⟨x, hx, hx'⟩ := hhit _ hmem
    exact ⟨x, hx, by simpa using hx'⟩

end Obs

/-- Reduction from hitting set: hypothesis `0` is the empty set, hypothesis
`i+1` is the `i`-th set; probes observe membership; the target asks whether the
hypothesis is non-empty-indexed. -/
def hsObs {P : Type} (F : List (P → Bool)) (h : Nat) (x : P) : Bool :=
  match h with
  | 0 => false
  | i+1 => (F[i]?.getD (fun _ => false)) x

/-- **O13.c (from hitting set)** `O` is sufficient for the reduced instance iff
`O` hits every set of `F`. -/
theorem hitting_set_reduces {P : Type} (F : List (P → Bool)) (O : List P) :
    Sufficient (List.range (F.length + 1)) (hsObs F) (fun h => decide (h ≠ 0)) O ↔ Hits F O := by
  rw [sufficient_iff_separated]
  constructor
  · intro hsep S hS
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hS
    obtain ⟨x, hx, hx'⟩ := hsep 0 (by simp) (i+1) (by simp; omega) (by simp)
    refine ⟨x, hx, ?_⟩
    simp [hsObs, hi] at hx'
    exact hx'
  · intro hhit h₁ h₁m h₂ h₂m hne
    -- exactly one of the two is 0
    have key : ∀ i, i < F.length → ∃ x ∈ O, hsObs F 0 x ≠ hsObs F (i+1) x := by
      intro i hi
      obtain ⟨x, hx, hx'⟩ := hhit F[i] (List.getElem_mem hi)
      exact ⟨x, hx, by simp [hsObs, hi, hx']⟩
    simp only [List.mem_range] at h₁m h₂m
    cases h₁ with
    | zero =>
      cases h₂ with
      | zero => simp at hne
      | succ j => exact key j (by omega)
    | succ i =>
      cases h₂ with
      | zero =>
        obtain ⟨x, hx, hx'⟩ := key i (by omega)
        exact ⟨x, hx, fun h => hx' h.symm⟩
      | succ j => simp at hne

/-! ### Acquisition cost versus proof cost -/

/-- A separation certificate: for each target-disagreeing pair, one probe. -/
def CertOK {H P Y T : Type} [DecidableEq Y] [DecidableEq T] (Hs : List H) (obs : H → P → Y)
    (t : H → T) (O : List P) (cert : H → H → P) : Prop :=
  ∀ h₁ ∈ Hs, ∀ h₂ ∈ Hs, t h₁ ≠ t h₂ → cert h₁ h₂ ∈ O ∧ obs h₁ (cert h₁ h₂) ≠ obs h₂ (cert h₁ h₂)

theorem cert_sound {H P Y T : Type} [DecidableEq Y] [DecidableEq T] (Hs : List H) (obs : H → P → Y)
    (t : H → T) (O : List P) (cert : H → H → P) (hc : CertOK Hs obs t O cert) :
    Sufficient Hs obs t O :=
  (sufficient_iff_separated Hs obs t O).2 fun h₁ m₁ h₂ m₂ hne => ⟨_, (hc h₁ m₁ h₂ m₂ hne).1, (hc h₁ m₁ h₂ m₂ hne).2⟩

/-- **O13.d (costs differ)** With `k` sets all containing probe `0`, the
single probe `0` is a sufficient acquisition (acquisition cost 1) for every `k`;
for `k = 5` the certificate must cover 10 target-disagreeing ordered pairs
(proof cost grows with the number of pairs, not with the probes bought). -/
theorem acquisition_one_probe (k : Nat) :
    Hits (List.replicate k (fun x : Nat => decide (x = 0))) [0] :=
  fun S hS => ⟨0, by simp, by rw [List.eq_of_mem_replicate hS]; rfl⟩

theorem proof_cost_pairs_k5 :
    ((List.range 6).flatMap fun a => (List.range 6).filter fun b =>
        decide (a ≠ 0) ≠ decide (b ≠ 0)).length = 10 := by
  decide

end EDI
