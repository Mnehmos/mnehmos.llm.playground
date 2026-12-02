/-
  Kernel-checked certificates for the recorded EDI01/EDI03/EDI04 evidence.

  These are *finite* facts about the exact data recorded in the original result
  files (generated into `CertData.lean`), combined with the universal theorems
  of the obligation modules.  They upgrade selected empirical observations into
  theorems about those recorded artefacts; they do not by themselves prove
  anything about runs that were not recorded.
-/
import EDI.CertData
import EDI.O03_Quotient
import EDI.O06_Bellman
import EDI.O07_Memory
import EDI.O11_ProofCalculus
import EDI.O12_Editing
import EDI.O14_Reorganization

namespace EDI
open Expr

/-! ## EDI01: the extracted transfer rules are sound and strictly reducing -/

def ruleOK (p : Expr × Expr) : Bool :=
  decide (p.1.VarsLt 2) && decide (p.2.VarsLt 2) && (tt 2 p.1 == tt 2 p.2) &&
    decide (p.2.size < p.1.size)

theorem edi01_rules_checked : edi01Rules.all ruleOK = true := by decide

/-- **C1.a** Every one of the 19 rules extracted by EDI01 `transfer.py` is a
universal identity (on its complete 4-lane table) and strictly reduces NAND
size. -/
theorem edi01_rules_sound : ∀ p ∈ edi01Rules, Equiv p.1 p.2 ∧ p.2.size < p.1.size := by
  intro p hp
  have h := List.all_eq_true.1 edi01_rules_checked p hp
  simp only [ruleOK, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := h
  exact ⟨(tt_eq_iff_equiv h1 h2).1 h3, h4⟩

/-- **C1.b (transfer is a theorem, not a sample)** Rewriting *any* expression,
over any number of variables, with the recorded EDI01 rules (in the O11
rewriter) yields an equivalent expression that is no larger.  EDI01 tested this
on 1000 random expressions for n = 3..6; here it holds universally. -/
theorem edi01_transfer_sound (f : Nat) (e : Expr) :
    Equiv (rewriteF edi01Rules f e) e ∧ (rewriteF edi01Rules f e).size ≤ e.size :=
  rewrite_sound (fun p hp => (edi01_rules_sound p hp).1) f e

/-! ## EDI01: quotient enumeration counts (n = 2, sizes ≤ 4) -/

/-- **C1.c** The O3 quotient enumerator reproduces the EDI01 n = 2, depth 4 row:
layer sizes `[4, 3, 3, 3, 1]` and 14 distinct semantics. -/
theorem edi01_quotient_n2 :
    (qrun 2 4).layers.map List.length = [4, 3, 3, 3, 1] ∧ (qrun 2 4).seen.length = 14 := by
  decide +kernel

/-- **C1.d** The n = 3, depth 4 row: layer sizes `[5, 6, 12, 25, 31]`, 79
distinct semantics (of 256). -/
theorem edi01_quotient_n3 :
    (qrun 3 4).layers.map List.length = [5, 6, 12, 25, 31] ∧ (qrun 3 4).seen.length = 79 := by
  decide +kernel

/-- By `quotient_coverage`, 14 is then exactly the number of 2-input functions
realizable with at most 4 NANDs; the remaining 2 of the 16 (XOR, XNOR) need 5. -/
theorem edi01_n2_two_missing : 16 - (qrun 2 4).seen.length = 2 := by decide +kernel

/-! ## EDI03: the recorded halted tables are Bellman-optimal -/

section EDI03Cert

/-- Bitwise NAND on `2^n`-lane truth-table addresses (EDI03 `g.N(pc, keys)`). -/
def opN (cap : Nat) (x y : Nat) : Nat := (cap - 1) ^^^ (x &&& y)

variable (cap : Nat) (V : List Bool) (C A Bp : List Nat) (Lf : List Bool)

def tv (s : Nat) : Bool := V.getD s false
def tc (s : Nat) : Nat := C.getD s 0
def tl (s : Nat) : Bool := Lf.getD s false

/-- Finite check: closure (leaves and every valid pair), witness soundness via
the recorded child pointers, the cost bound, and that validity/leaves lie below
`cap`. -/
def tableCheck : Bool :=
  V.length == cap && Lf.length == cap &&
  (List.range cap).all (fun l => !tl Lf l || (tv V l && tc C l == 0)) &&
  (List.range cap).all (fun a => (List.range cap).all fun b =>
    !(tv V a && tv V b && decide (tc C a + tc C b + 1 < 256)) ||
      (tv V (opN cap a b) && decide (tc C (opN cap a b) ≤ tc C a + tc C b + 1))) &&
  (List.range cap).all (fun s => !tv V s || tl Lf s ||
    (opN cap (A.getD s 0) (Bp.getD s 0) == s && tv V (A.getD s 0) && tv V (Bp.getD s 0) &&
      decide (tc C (A.getD s 0) + tc C (Bp.getD s 0) + 1 ≤ tc C s))) &&
  (List.range cap).all (fun s => !tv V s || decide (tc C s < 256))

variable {cap V C A Bp Lf}

theorem tv_out (hV : V.length = cap) {s : Nat} (hs : cap ≤ s) : tv V s = false := by
  simp [tv, List.getD_eq_getElem?_getD, List.getElem?_eq_none (show V.length ≤ s by omega)]

theorem tl_out (hL : Lf.length = cap) {s : Nat} (hs : cap ≤ s) : tl Lf s = false := by
  simp [tl, List.getD_eq_getElem?_getD, List.getElem?_eq_none (show Lf.length ≤ s by omega)]

theorem tableCheck_sound (h : tableCheck cap V C A Bp Lf = true) :
    Closed id (leafCost 256 (tl Lf)) (opN cap) 1 256 (tv V) (tc C) ∧
    WitnessSound id (leafCost 256 (tl Lf)) (opN cap) 1 (tv V) (tc C) ∧
    (∀ s, tv V s = true → tc C s < 256) := by
  simp only [tableCheck, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨⟨⟨hV, hL⟩, hleaf⟩, hpair⟩, hwit⟩, hbound⟩ := h
  refine ⟨⟨fun l hl => ?_, fun a b va vb hlt => ?_⟩, fun s hs => ?_, fun s hs => ?_⟩
  · simp only [leafCost] at hl ⊢
    split at hl
    · next hlf =>
      have hlc : l < cap := by
        apply Classical.byContradiction; intro hc
        rw [tl_out hL (by omega)] at hlf; contradiction
      have := hleaf l hlc
      simp only [hlf, Bool.not_true, Bool.false_or, Bool.and_eq_true, beq_iff_eq] at this
      simp [id, this.1, this.2]
    · omega
  · have ha : a < cap := by
      apply Classical.byContradiction; intro hc; rw [tv_out hV (by omega)] at va; contradiction
    have hb : b < cap := by
      apply Classical.byContradiction; intro hc; rw [tv_out hV (by omega)] at vb; contradiction
    have := hpair a ha b hb
    simp only [va, vb, Bool.and_self, decide_eq_true hlt, Bool.not_true, Bool.false_or,
      Bool.and_eq_true, decide_eq_true_eq] at this
    exact this
  · have hsc : s < cap := by
      apply Classical.byContradiction; intro hc; rw [tv_out hV (by omega)] at hs; contradiction
    have := hwit s hsc
    simp only [hs, Bool.not_true, Bool.false_or, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq,
      decide_eq_true_eq] at this
    rcases this with hl | ⟨⟨⟨hop, va⟩, vb⟩, hc⟩
    · exact Or.inl ⟨s, rfl, by simp [leafCost, hl]⟩
    · exact Or.inr ⟨_, _, hop, va, vb, hc⟩
  · have hsc : s < cap := by
      apply Classical.byContradiction; intro hc; rw [tv_out hV (by omega)] at hs; contradiction
    have := hbound s hsc
    simpa [hs] using this

end EDI03Cert

theorem edi03_n1_checked : tableCheck 4 edi03V1 edi03C1 edi03A1 edi03B1 edi03Leaf1 = true := by
  decide +kernel

theorem edi03_n2_checked : tableCheck 16 edi03V2 edi03C2 edi03A2 edi03B2 edi03Leaf2 = true := by
  decide +kernel

/-- **C3.a** The table recorded in the halted EDI03 n = 2 state is *exactly* the
minimum NAND-tree cost (leaves `x₀ = 3`, `x₁ = 5`, `0`, `1 = 15` free, one per
NAND): every recorded cost is attained by a tree and no tree is cheaper.  This
is checked from the recorded state alone, independently of the Python
`reference` function. -/
theorem edi03_n2_optimal (s : Nat) :
    (tv edi03V2 s = true ↔
        ∃ t : Tree Nat, t.sem id (opN 16) = s ∧ t.cost (leafCost 256 (tl edi03Leaf2)) 1 < 256) ∧
    (tv edi03V2 s = true →
      (∃ t : Tree Nat, t.sem id (opN 16) = s ∧ t.cost (leafCost 256 (tl edi03Leaf2)) 1 = tc edi03C2 s) ∧
      ∀ t : Tree Nat, t.sem id (opN 16) = s → tc edi03C2 s ≤ t.cost (leafCost 256 (tl edi03Leaf2)) 1) := by
  obtain ⟨hC, hW, hB⟩ := tableCheck_sound edi03_n2_checked
  exact bellman_exact (Nat.le_refl 1) hC hW hB s

theorem edi03_n1_optimal (s : Nat) :
    tv edi03V1 s = true → ∀ t : Tree Nat, t.sem id (opN 4) = s →
      tc edi03C1 s ≤ t.cost (leafCost 256 (tl edi03Leaf1)) 1 := by
  obtain ⟨hC, hW, hB⟩ := tableCheck_sound edi03_n1_checked
  exact fun hv => ((bellman_exact (Nat.le_refl 1) hC hW hB s).2 hv).2

/-- **C3.b (tree optimum ≠ DAG optimum)** All 16 two-input functions are valid
in the halted state, and XOR (address 6) and XNOR (address 9) have optimal
*tree* cost 5, while O14 `xor_dag_vs_tree` exhibits a 4-gate shared DAG for
XOR.  EDI03's no-change halt certifies tree optimality only. -/
theorem edi03_n2_xor_tree_five :
    (List.range 16).all (tv edi03V2) = true ∧ tc edi03C2 6 = 5 ∧ tc edi03C2 9 = 5 ∧
    opN 16 3 5 = 14 ∧ edi03Halt2 = true := by
  decide

/-! ## EDI04: every recorded trial matches the specified editor -/

def trialOK (p : Prog) (o : Nat) : Bool :=
  decide (WellFormed p) && decide (p.length = 8) &&
  (edit p ⟨11, false, false⟩ == ⟨o, false, true⟩) &&
  (edit p ⟨o, false, true⟩ == ⟨o, true, true⟩) &&
  decide (liveSize p o < liveSize p 11)

theorem edi04_trials_checked :
    edi04Trials.all (fun t => trialOK t.1 t.2.2.1 && trialOK t.2.1 t.2.2.2) = true := by
  decide +kernel

theorem trialOK_spec {p : Prog} {o : Nat} (h : trialOK p o = true) :
    WellFormed p ∧ o < 11 ∧ wtab p o = wtab p 11 ∧ (∀ u, u < o → wtab p u ≠ wtab p 11) ∧
    (edit p ⟨o, false, true⟩).done = true ∧ liveSize p o < liveSize p 11 := by
  simp only [trialOK, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨hwf, _⟩, h1⟩, h2⟩, h3⟩ := h
  have hf : firstEq p 11 = some o := by
    unfold edit at h1
    split at h1
    · next w hw => simp only [ModState.mk.injEq] at h1; rw [hw, h1.1]
    · next hw => simp at h1
  obtain ⟨hlt, heq, hmin⟩ := firstEq_spec hf
  exact ⟨hwf, hlt, heq, hmin, by rw [h2], h3⟩

/-- **C4.a** For each of the 120 recorded EDI04 trials and both modules: the
program is well formed (no forward references), the first transaction commits
exactly the recorded output, that output is the earliest wire equivalent to the
original output 11 on all four local lanes (hence, by O11, in every caller),
the second transaction records no improvement, and the live NAND cone strictly
shrinks (a per-trial fact: O12 `address_proxy_counterexample` shows it is not
implied by the address decrease in general). -/
theorem edi04_trials_correct : ∀ t ∈ edi04Trials,
    (WellFormed t.1 ∧ t.2.2.1 < 11 ∧ wtab t.1 t.2.2.1 = wtab t.1 11 ∧
      (∀ u, u < t.2.2.1 → wtab t.1 u ≠ wtab t.1 11) ∧ liveSize t.1 t.2.2.1 < liveSize t.1 11) ∧
    (WellFormed t.2.1 ∧ t.2.2.2 < 11 ∧ wtab t.2.1 t.2.2.2 = wtab t.2.1 11 ∧
      (∀ u, u < t.2.2.2 → wtab t.2.1 u ≠ wtab t.2.1 11) ∧ liveSize t.2.1 t.2.2.2 < liveSize t.2.1 11) := by
  intro t ht
  have h := List.all_eq_true.1 edi04_trials_checked t ht
  simp only [Bool.and_eq_true] at h
  obtain ⟨a1, a2, a3, a4, _, a6⟩ := trialOK_spec h.1
  obtain ⟨b1, b2, b3, b4, _, b6⟩ := trialOK_spec h.2
  exact ⟨⟨a1, a2, a3, a4, a6⟩, ⟨b1, b2, b3, b4, b6⟩⟩

theorem edi04_trial_count : edi04Trials.length = 120 := by decide

end EDI
