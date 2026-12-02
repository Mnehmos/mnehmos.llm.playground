/-
  EDI06 sparse-store certificates.

  A sparse store is a list of entries `(key, cost, childKeyA, childKeyB, leaf)`.
  Keys are truth tables (`2^n`-lane addresses), so the function space never has to
  be allocated.  `sparseCheck` is a finite Boolean check that traverses only the
  entries.  `sparseCheck_sound` turns it into the hypotheses of P6.1′
  (`layered_optimal`): low closure, witness soundness and the level bound.  So a
  passing check certifies that every stored cost is the exact minimum NAND-tree
  cost among all trees over the stored leaves, even though most functions are
  absent.
-/
import EDI.E06_Layered
import EDI.O07_Memory
import EDI.Certificates

namespace EDI

/-- A store entry: key, cost, child keys, leaf flag. -/
abbrev Entry := Nat × Nat × Nat × Nat × Bool

namespace Entry
def key (e : Entry) : Nat := e.1
def cost (e : Entry) : Nat := e.2.1
def ka (e : Entry) : Nat := e.2.2.1
def kb (e : Entry) : Nat := e.2.2.2.1
def leaf (e : Entry) : Bool := e.2.2.2.2
end Entry

section SparseCert
variable (M T : Nat) (E : List Entry)

/-- Stored? -/
def sv (s : Nat) : Bool := E.any (fun e => e.key == s)
/-- Stored cost (first entry with this key). -/
def sc (s : Nat) : Nat := ((E.find? (fun e => e.key == s)).map Entry.cost).getD 0
/-- Leaf semantics. -/
def sl (s : Nat) : Bool := E.any (fun e => e.leaf && e.key == s)

/-- The finite certificate check (`M` = `2^(2^n)`, `T` = completed level bound). -/
def sparseCheck : Bool :=
  decide (T ≤ 256) && decide (E.map Entry.key).Nodup &&
  E.all (fun e => !e.leaf || e.cost == 0) &&
  E.all (fun e₁ => E.all fun e₂ => !decide (e₁.cost + e₂.cost + 1 < T) ||
    E.any fun e₃ => e₃.key == opN M e₁.key e₂.key && decide (e₃.cost ≤ e₁.cost + e₂.cost + 1)) &&
  E.all (fun e => e.leaf || (opN M e.ka e.kb == e.key &&
    E.any fun ea => ea.key == e.ka && E.any fun eb => eb.key == e.kb && decide (ea.cost + eb.cost + 1 ≤ e.cost))) &&
  E.all (fun e => decide (e.cost ≤ T))

variable {M T E}

theorem nodup_key_unique : ∀ {E : List Entry}, (E.map Entry.key).Nodup →
    ∀ {e e'}, e ∈ E → e' ∈ E → e.key = e'.key → e = e'
  | [], _, _, _, he, _, _ => by simp at he
  | x :: E, hn, e, e', he, he', hk => by
    simp only [List.map_cons, List.nodup_cons, List.mem_map] at hn
    obtain ⟨hx, hn⟩ := hn
    simp only [List.mem_cons] at he he'
    rcases he with rfl | he <;> rcases he' with rfl | he'
    · rfl
    · exact absurd ⟨e', he', hk.symm⟩ hx
    · exact absurd ⟨e, he, hk⟩ hx
    · exact nodup_key_unique hn he he' hk

theorem sc_of_mem (hn : (E.map Entry.key).Nodup) {e : Entry} (he : e ∈ E) : sc E e.key = e.cost := by
  unfold sc
  cases h : E.find? (fun x => x.key == e.key) with
  | none =>
    have := List.find?_eq_none.1 h e he
    simp at this
  | some x =>
    have hx := List.mem_of_find?_eq_some h
    have hk := List.find?_some h
    simp only [beq_iff_eq] at hk
    simp [nodup_key_unique hn hx he hk]

theorem sv_iff {s : Nat} : sv E s = true ↔ ∃ e ∈ E, e.key = s := by
  simp [sv]

theorem sparseCheck_sound (h : sparseCheck M T E = true) :
    LowClosed id (leafCost 256 (sl E)) (opN M) 1 (sv E) (sc E) T ∧
    WitnessSound id (leafCost 256 (sl E)) (opN M) 1 (sv E) (sc E) ∧
    (∀ s, sv E s = true → sc E s ≤ T) := by
  simp only [sparseCheck, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨hT, hn⟩, hleaf⟩, hpair⟩, hwit⟩, hbound⟩ := h
  refine ⟨⟨fun l hl => ?_, fun a b va vb hlt => ?_⟩, fun s hs => ?_, fun s hs => ?_⟩
  · -- leaves cheaper than T are stored at cost 0
    simp only [leafCost] at hl ⊢
    split at hl
    · next hlf =>
      simp only [sl, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at hlf
      obtain ⟨e, he, hel, hk⟩ := hlf
      have h0 := hleaf e he
      simp only [hel, Bool.not_true, Bool.false_or, beq_iff_eq] at h0
      refine ⟨sv_iff.2 ⟨e, he, hk⟩, ?_⟩
      simp only [id]; rw [← hk, sc_of_mem hn he, h0]; simp
    · omega
  · obtain ⟨e₁, h₁, rfl⟩ := sv_iff.1 va
    obtain ⟨e₂, h₂, rfl⟩ := sv_iff.1 vb
    rw [sc_of_mem hn h₁, sc_of_mem hn h₂] at hlt ⊢
    have := hpair e₁ h₁ e₂ h₂
    simp only [decide_eq_true hlt, Bool.not_true, Bool.false_or, List.any_eq_true, Bool.and_eq_true,
      beq_iff_eq, decide_eq_true_eq] at this
    obtain ⟨e₃, h₃, hk, hc⟩ := this
    refine ⟨sv_iff.2 ⟨e₃, h₃, hk⟩, ?_⟩
    rw [← hk, sc_of_mem hn h₃]; exact hc
  · obtain ⟨e, he, rfl⟩ := sv_iff.1 hs
    have := hwit e he
    by_cases hl : e.leaf = true
    · refine Or.inl ⟨e.key, rfl, ?_⟩
      have : sl E e.key = true := by simp only [sl, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]; exact ⟨e, he, hl, rfl⟩
      simp [leafCost, this]
    · simp only [hl, Bool.false_or, Bool.and_eq_true, beq_iff_eq, List.any_eq_true, decide_eq_true_eq] at this
      obtain ⟨hop, ea, hea, hka, eb, heb, hkb, hc⟩ := this
      refine Or.inr ⟨e.ka, e.kb, hop, sv_iff.2 ⟨ea, hea, hka⟩, sv_iff.2 ⟨eb, heb, hkb⟩, ?_⟩
      rw [← hka, ← hkb, sc_of_mem hn hea, sc_of_mem hn heb, sc_of_mem hn he]; exact hc
  · obtain ⟨e, he, rfl⟩ := sv_iff.1 hs
    rw [sc_of_mem hn he]; exact hbound e he

/-- **C6 (generic)** A store passing `sparseCheck` stores every entry at exactly
its minimum NAND-tree cost (over the stored leaves at cost 0), attained by a tree,
and holds every function cheaper than `T`. -/
theorem sparseCheck_optimal (h : sparseCheck M T E = true) (s : Nat) (hv : sv E s = true) :
    (∃ t : Tree Nat, t.sem id (opN M) = s ∧ t.cost (leafCost 256 (sl E)) 1 ≤ sc E s) ∧
    ∀ t : Tree Nat, t.sem id (opN M) = s → sc E s ≤ t.cost (leafCost 256 (sl E)) 1 := by
  obtain ⟨hL, hW, hB⟩ := sparseCheck_sound h
  exact ⟨sparse_sound (Nat.le_refl 1) hW s hv, layered_optimal hL hB s hv⟩

theorem sparseCheck_complete (h : sparseCheck M T E = true) (t : Tree Nat)
    (ht : t.cost (leafCost 256 (sl E)) 1 < T) : sv E (t.sem id (opN M)) = true :=
  layered_complete (sparseCheck_sound h).1 t ht

end SparseCert

end EDI
