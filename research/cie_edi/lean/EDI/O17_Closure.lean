/-
  EDI-M01 obligation 17 — endogenous closure.

  A machine is *endogenous with respect to a host interface* when its
  transition is deterministic given the state and an explicit environmental
  input, and ignores the host's decision channel.  We prove trace equivalence
  (noninterference) for that interface, its converse, that decision counts do
  not establish independence, and that finite-state realizability (O1) does not
  give efficiency (O10).

  Host interface by checkpoint (audited from the Python source):
  * EDI01 — the host enumerates, indexes `seen`, stores programs and decides
    retention: *not* closed (only gates and equality checks are neural);
  * EDI02 — the host supplies the candidate stream, cost and program id and
    clocks the bank; all accept/replace/full decisions are gate-computed from
    (state, input): closed for decisions given the candidate stream as explicit
    environmental input, not closed for candidate generation;
  * EDI03 — the host initialises leaves, clocks and observes `halt`; the tick
    `step3` reads only machine state: closed for the specified interface
    (`edi03_noninterference`);
  * EDI04 — the host supplies the module topology and clocks; scheduling and
    commit decisions are gate-computed: closed for the editing decisions on the
    supplied modules.
-/
import EDI.O01_Nand
import EDI.O08_Termination
import EDI.O10_Geometry

namespace EDI

section Closure
variable {S E Hc : Type}

/-- Run of a transition with explicit environment stream and host decision
stream. -/
def runH (δ : S → E → Hc → S) (s₀ : S) (env : Nat → E) (host : Nat → Hc) : Nat → S
  | 0 => s₀
  | t+1 => δ (runH δ s₀ env host t) (env t) (host t)

def HostIndependent (δ : S → E → Hc → S) : Prop := ∀ s e h h', δ s e h = δ s e h'

/-- **O17.a Noninterference.**  A host-independent transition produces the same
trace under every host decision stream (for every environment stream). -/
theorem noninterference (δ : S → E → Hc → S) (hI : HostIndependent δ) (s₀ : S)
    (env : Nat → E) (host₁ host₂ : Nat → Hc) : ∀ t, runH δ s₀ env host₁ t = runH δ s₀ env host₂ t := by
  intro t
  induction t with
  | zero => rfl
  | succ t ih => simp only [runH, ih]; exact hI _ _ _ _

/-- **O17.b Converse.**  If traces never depend on the host stream, the
transition ignores the host channel. -/
theorem trace_equiv_implies_independent (δ : S → E → Hc → S)
    (h : ∀ s₀ env (host₁ host₂ : Nat → Hc) t, runH δ s₀ env host₁ t = runH δ s₀ env host₂ t) :
    HostIndependent δ := by
  intro s e a b
  have := h s (fun _ => e) (fun _ => a) (fun _ => b) 1
  simpa [runH] using this

/-- Determinism: the trace is a function of the initial state and the
environment stream alone. -/
theorem trace_determined (δ : S → E → Hc → S) (hI : HostIndependent δ) (s₀ : S) (env : Nat → E)
    (host : Nat → Hc) (h₀ : Hc) : ∀ t, runH δ s₀ env host t = runH δ s₀ env (fun _ => h₀) t :=
  noninterference δ hI s₀ env host _

end Closure

/-- **O17.c (decision counts do not establish independence)**  A clock-enable
channel that a decision count does not count (count 0 for every stream) still
changes the trace. -/
theorem decision_count_insufficient :
    let δ : Nat → Unit → Bool → Nat := fun s _ enable => if enable then s + 1 else s
    let count : (Nat → Bool) → Nat := fun _ => 0
    count (fun _ => true) = count (fun _ => false) ∧
      runH δ 0 (fun _ => ()) (fun _ => true) 3 ≠ runH δ 0 (fun _ => ()) (fun _ => false) 3 ∧
      ¬ HostIndependent δ := by
  refine ⟨rfl, by decide, fun h => ?_⟩
  have := h 0 () true false
  simp at this

/-- **O17.d EDI03 is closed for its specified host interface.**  The EDI03
machine state is (memory, pc); its tick reads no environment and no host
decision.  Hence every host decision stream yields the same trace. -/
def edi03Tick (cap B : Nat) (op : Nat → Nat → Nat) (st : Mem × Nat) (_ : Unit) (_ : Bool) : Mem × Nat :=
  (step3 cap B op st.1 st.2, (st.2 + 1) % cap)

theorem edi03_noninterference (cap B : Nat) (op : Nat → Nat → Nat) (s₀ : Mem × Nat)
    (host₁ host₂ : Nat → Bool) (t : Nat) :
    runH (edi03Tick cap B op) s₀ (fun _ => ()) host₁ t = runH (edi03Tick cap B op) s₀ (fun _ => ()) host₂ t :=
  noninterference _ (fun _ _ _ _ => rfl) s₀ _ host₁ host₂ t

/-! ### Finite-state realizability does not establish efficiency -/

theorem restrict_asg {n : Nat} {l : List Bool} (hl : l.length = n) : restrict n (asg l) = l := by
  apply List.ext_getElem (by simp [restrict, hl])
  intro i h1 h2
  simp [restrict, asg, List.getD_eq_getElem?_getD, h2]

theorem getElem?_idxOf {α : Type} [BEq α] [LawfulBEq α] {l : α} :
    ∀ {L : List α}, l ∈ L → L[L.idxOf l]? = some l
  | [], h => by simp at h
  | x :: L, h => by
    by_cases hx : x = l
    · subst hx; simp
    · have hm : l ∈ L := by
        rcases List.mem_cons.1 h with h | h
        · exact absurd h.symm hx
        · exact h
      have hne : (x == l) = false := by rw [beq_eq_false_iff_ne]; exact hx
      simp only [List.idxOf_cons, hne, cond_false, List.getElem?_cons_succ]
      exact getElem?_idxOf hm

theorem map_idxOf {α : Type} [BEq α] [LawfulBEq α] (d : Bool) :
    ∀ (L : List α) (f : List Bool), L.Nodup → f.length = L.length →
      L.map (fun l => f.getD (L.idxOf l) d) = f
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by simp at h
  | _ :: _, [], _, h => by simp at h
  | x :: L, y :: f, hnd, hlen => by
    have ⟨hx, hL⟩ := List.nodup_cons.1 hnd
    simp only [List.map_cons, List.idxOf_cons_self, List.getD_cons_zero, List.cons.injEq, true_and]
    simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
    rw [← map_idxOf d L f hL hlen]
    apply List.map_congr_left
    intro l hl
    have hne : (x == l) = false := by
      rw [beq_eq_false_iff_ne]; exact fun h => hx (h ▸ hl)
    simp [List.idxOf_cons, hne, getElem?_idxOf hl]

/-- The function whose truth table (in `allAsg` lane order) is `f`. -/
def ofTable (n : Nat) (f : List Bool) : (Nat → Bool) → Bool :=
  fun ρ => f.getD ((allAsg n).idxOf (restrict n ρ)) false

theorem ofTable_depends (n : Nat) (f : List Bool) : DependsOnlyOn n (ofTable n f) := by
  intro ρ σ h
  unfold ofTable
  congr 2
  simp only [restrict]
  apply List.map_congr_left
  intro i hi
  exact h i (List.mem_range.1 hi)

theorem tt_of_computes {n : Nat} {f : List Bool} (hf : f.length = 2 ^ n) {e : Expr}
    (he : ∀ ρ, e.eval ρ = ofTable n f ρ) : tt n e = f := by
  unfold tt
  have : (allAsg n).map (fun l => e.eval (asg l)) = (allAsg n).map (fun l => f.getD ((allAsg n).idxOf l) false) := by
    apply List.map_congr_left
    intro l hl
    rw [he, ofTable, restrict_asg ((mem_allAsg n l).1 hl)]
  rw [this]; exact map_idxOf false _ f (nodup_allAsg n) (by rw [hf, length_allAsg])

set_option exponentiation.threshold 70000 in
/-- **O17.e (realizable ≠ efficient)**  There is a one-bit next-state function
of 16 state/input bits that NAND circuits realize (O1) but no NAND formula with
at most 7000 cells realizes (O10). -/
theorem realizable_not_efficient :
    ∃ δ : (Nat → Bool) → Bool, DependsOnlyOn 16 δ ∧
      (∃ e : Expr, e.VarsLt 16 ∧ ∀ ρ, e.eval ρ = δ ρ) ∧
      ∀ e : Expr, e.VarsLt 16 → (∀ ρ, e.eval ρ = δ ρ) → 7000 < e.size := by
  obtain ⟨f, hf, hno⟩ := counting_lower_bound 16 7000 (by decide +kernel)
  refine ⟨ofTable 16 f, ofTable_depends 16 f,
    functional_completeness 16 _ (ofTable_depends 16 f), fun e he hc => ?_⟩
  apply Classical.byContradiction
  intro hle
  exact hno e he (by omega) (tt_of_computes hf hc)

end EDI
