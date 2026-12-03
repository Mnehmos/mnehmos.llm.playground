/-
  Kernel-checked certificate C6S about persisted EDI06S node tables
  (`edi06s/results/edi06s_n{4,6}_retain.npz` with `workload_n{4,6}.json`, generated into
  `E06SCertData.lean`).  Built by the separate target `lake build EDI06SCert`.

  Semantics: truth tables over `2^n` lanes (MSB first, lane `l` ↔ assignment whose
  `x₀` is the most significant bit of `l`), NAND = `opN` (EDI03 certificate semantics).
  Every internal node's table is recomputed here from its stored child pointers; the
  generator exports no internal truth table.  This is a fact about the persisted
  state, not a proof that the NumPy machine is correct on other runs.
-/
import EDI.Certificates
import EDI.E06SCertData

namespace EDI

/-- (id, child a, child b, class id, is representative, internal). -/
abbrev NodeE := Nat × Nat × Nat × Nat × Bool × Bool

def NodeE.id (e : NodeE) : Nat := e.1
def NodeE.a (e : NodeE) : Nat := e.2.1
def NodeE.b (e : NodeE) : Nat := e.2.2.1
def NodeE.rep (e : NodeE) : Nat := e.2.2.2.1
def NodeE.isrep (e : NodeE) : Bool := e.2.2.2.2.1
def NodeE.int (e : NodeE) : Bool := e.2.2.2.2.2

def look (T : List (Nat × Nat)) (i : Nat) : Nat := ((T.find? (fun p => p.1 == i)).map (·.2)).getD 0

/-- Truth table of input `xᵢ` over `n` variables (MSB-first lanes). -/
def leafTbl (n i : Nat) : Nat :=
  (List.range (2 ^ n)).foldl (fun acc l => if (l >>> (n - 1 - i)) % 2 == 1 then acc ||| (1 <<< (2 ^ n - 1 - l)) else acc) 0

def fullTbl (n : Nat) : Nat := 2 ^ (2 ^ n) - 1

/-- Leaves `0 … n-1` are the inputs, `n` is constant 0, `n+1` is constant 1. -/
def baseTbls (n : Nat) : List Nat := (List.range n).map (leafTbl n) ++ [0, fullTbl n]

/-- Tables of all nodes, recomputed from child pointers (newest first). -/
def nodeTbls (n : Nat) (N : List NodeE) : List (Nat × Nat) :=
  N.foldl (fun T e => if e.int then (e.id, opN (2 ^ (2 ^ n)) (look T e.a) (look T e.b)) :: T else T)
    ((List.range (n + 2)).map (fun i => (i, (baseTbls n).getD i 0)))

/-- Table of an ingested circuit (refs `0 … n+1` leaves, `n+2+g` gate `g`). -/
def circTbl (n : Nat) (G : List (Nat × Nat)) (o : Nat) : Nat :=
  (G.foldl (fun V g => V ++ [opN (2 ^ (2 ^ n)) (V.getD g.1 0) (V.getD g.2 0)]) (baseTbls n)).getD o 0

def allDistinct : List Nat → Bool
  | [] => true
  | x :: xs => !xs.contains x && allDistinct xs

/-- Finite check of the persisted node table:
* ids strictly increasing; leaves are exactly the non-internal nodes `< n+2`;
* every internal node has canonical children (`a ≤ b`) that are earlier valid nodes;
* every node's recomputed table equals its class representative's table, and the
  class id names a representative that is its own class;
* representatives have pairwise distinct tables (functional reduction);
* every ingested circuit's table equals the table of its class register. -/
def c6sCheck (n : Nat) (N : List NodeE) (C : List (List (Nat × Nat) × Nat × Nat)) : Bool :=
  let T := nodeTbls n N
  let valid := fun i => N.any (fun f => f.id == i)
  let isRep := fun i => N.any (fun f => f.id == i && f.isrep && f.rep == i)
  (N.zip N.tail).all (fun p => decide (p.1.id < p.2.id)) &&
  N.all (fun e => if e.int then decide (e.a ≤ e.b) && decide (e.b < e.id) && valid e.a && valid e.b
                  else decide (e.id < n + 2)) &&
  N.all (fun e => look T e.id == look T e.rep && isRep e.rep && (!e.isrep || e.rep == e.id)) &&
  allDistinct ((N.filter NodeE.isrep).map (fun e => look T e.id)) &&
  C.all (fun c => circTbl n c.1 c.2.1 == look T c.2.2 && isRep c.2.2)

theorem allDistinct_sound : ∀ {l : List Nat}, allDistinct l = true → l.Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
      simp only [allDistinct, Bool.and_eq_true, Bool.not_eq_true'] at h
      refine List.nodup_cons.2 ⟨fun hm => ?_, allDistinct_sound h.2⟩
      have : xs.contains x = true := List.contains_iff_mem.2 hm
      rw [h.1] at this; exact Bool.false_ne_true this

/-- What a passing check means (unpacked). -/
theorem c6s_sound {n : Nat} {N : List NodeE} {C : List (List (Nat × Nat) × Nat × Nat)}
    (h : c6sCheck n N C = true) :
    (∀ e ∈ N, look (nodeTbls n N) e.id = look (nodeTbls n N) e.rep) ∧
    ((N.filter NodeE.isrep).map (fun e => look (nodeTbls n N) e.id)).Nodup ∧
    (∀ c ∈ C, circTbl n c.1 c.2.1 = look (nodeTbls n N) c.2.2) := by
  simp only [c6sCheck, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨_, _⟩, hcls⟩, hdist⟩, hcirc⟩ := h
  exact ⟨fun e he => (hcls e he).1.1, allDistinct_sound hdist, fun c hc => (hcirc c hc).1⟩

/-- Leaf tables at n = 4 (they equal the EDI05/EDI06 lane encodings). -/
theorem leafTbl_n4 : baseTbls 4 = [255, 3855, 13107, 21845, 0, 65535] := by decide

/-- **C6S (n = 4)** The persisted EDI06S S2+retain node table after the 208-circuit
workload is functionally reduced, class-consistent (retained alternatives included),
and every circuit's class register has the circuit's function. -/
theorem edi06s_n4_checked : c6sCheck 4 e6sN4Nodes e6sN4Circuits = true := by decide +kernel

theorem edi06s_n4_classes :
    ∀ e ∈ e6sN4Nodes, look (nodeTbls 4 e6sN4Nodes) (NodeE.id e) = look (nodeTbls 4 e6sN4Nodes) (NodeE.rep e) :=
  (c6s_sound edi06s_n4_checked).1

theorem edi06s_n4_reduced :
    ((e6sN4Nodes.filter NodeE.isrep).map (fun e => look (nodeTbls 4 e6sN4Nodes) e.id)).Nodup :=
  (c6s_sound edi06s_n4_checked).2.1

theorem edi06s_n4_circuits :
    ∀ c ∈ e6sN4Circuits, circTbl 4 c.1 c.2.1 = look (nodeTbls 4 e6sN4Nodes) c.2.2 :=
  (c6s_sound edi06s_n4_checked).2.2

/-- **C6S (n = 6)** The same for the persisted n = 6 node table. -/
theorem edi06s_n6_checked : c6sCheck 6 e6sN6Nodes e6sN6Circuits = true := by decide +kernel

theorem edi06s_n6_classes :
    ∀ e ∈ e6sN6Nodes, look (nodeTbls 6 e6sN6Nodes) (NodeE.id e) = look (nodeTbls 6 e6sN6Nodes) (NodeE.rep e) :=
  (c6s_sound edi06s_n6_checked).1

theorem edi06s_n6_reduced :
    ((e6sN6Nodes.filter NodeE.isrep).map (fun e => look (nodeTbls 6 e6sN6Nodes) e.id)).Nodup :=
  (c6s_sound edi06s_n6_checked).2.1

theorem edi06s_n6_circuits :
    ∀ c ∈ e6sN6Circuits, circTbl 6 c.1 c.2.1 = look (nodeTbls 6 e6sN6Nodes) c.2.2 :=
  (c6s_sound edi06s_n6_checked).2.2

/-- **Negative control.** Re-pointing one stored node to a different class makes the
check fail, so the class pointers are load-bearing in the certificate. -/
theorem edi06s_n4_corrupt_rejected : c6sCheck 4 e6sN4NodesCorrupt e6sN4Circuits = false := by decide +kernel

theorem edi06s_n6_corrupt_rejected : c6sCheck 6 e6sN6NodesCorrupt e6sN6Circuits = false := by decide +kernel

end EDI
