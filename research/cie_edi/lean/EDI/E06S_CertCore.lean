/-
  C6S certificate core: definitions and generic lemmas (no data).

  Semantics: truth tables over `2^n` lanes (MSB first, lane `l` ↔ assignment whose `x₀`
  is the most significant bit of `l`), NAND = `opN` (EDI03 certificate semantics).

  The generator exports each node's table as an UNTRUSTED claim `T`.  `nodeOK` checks every
  claim locally (a leaf's claim is its definition; an internal node has canonical, earlier,
  valid children and its claim is `opN` of its children's claims), plus the class
  conditions.  Because children are earlier, the local conditions determine every claim
  from the leaves, so `look T` is the NAND semantics of the stored child pointers.

  The check is split per node and per circuit, and the data into chunks, so that each
  kernel declaration stays small: a single whole-table `decide` peaked at 9.6 GB for
  n = 4 and ran out of memory (16 GB) for n = 6.  `all_of_chunks` reassembles the chunks.
-/
import EDI.Certificates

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

/-- Table of an ingested circuit (refs `0 … n+1` leaves, `n+2+g` gate `g`). -/
def circTbl (n : Nat) (G : List (Nat × Nat)) (o : Nat) : Nat :=
  (G.foldl (fun V g => V ++ [opN (2 ^ (2 ^ n)) (V.getD g.1 0) (V.getD g.2 0)]) (baseTbls n)).getD o 0

def validId (N : List NodeE) (i : Nat) : Bool := N.any (fun f => f.id == i)

def isRepId (N : List NodeE) (i : Nat) : Bool := N.any (fun f => f.id == i && f.isrep && f.rep == i)

/-- Per-node check: local semantics of the claimed table, and the class conditions. -/
def nodeOK (n : Nat) (N : List NodeE) (T : List (Nat × Nat)) (e : NodeE) : Bool :=
  (if e.int then decide (e.a ≤ e.b) && decide (e.b < e.id) && validId N e.a && validId N e.b &&
      look T e.id == opN (2 ^ (2 ^ n)) (look T e.a) (look T e.b)
   else decide (e.id < n + 2) && look T e.id == (baseTbls n).getD e.id 0) &&
  look T e.id == look T e.rep && isRepId N e.rep && (!e.isrep || e.rep == e.id)

/-- Per-circuit check: the circuit's table, recomputed from its gates, is its class's table. -/
def circOK (n : Nat) (N : List NodeE) (T : List (Nat × Nat)) (c : List (Nat × Nat) × Nat × Nat) : Bool :=
  circTbl n c.1 c.2.1 == look T c.2.2 && isRepId N c.2.2

def idsIncreasing (N : List NodeE) : Bool := (N.zip N.tail).all (fun p => decide (p.1.id < p.2.id))

def allDistinct : List Nat → Bool
  | [] => true
  | x :: xs => !xs.contains x && allDistinct xs

def repTbls (N : List NodeE) (T : List (Nat × Nat)) : List Nat :=
  (N.filter NodeE.isrep).map (fun e => look T e.id)

theorem allDistinct_sound : ∀ {l : List Nat}, allDistinct l = true → l.Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
      simp only [allDistinct, Bool.and_eq_true, Bool.not_eq_true'] at h
      refine List.nodup_cons.2 ⟨fun hm => ?_, allDistinct_sound h.2⟩
      have : xs.contains x = true := List.contains_iff_mem.2 hm
      rw [h.1] at this; exact Bool.false_ne_true this

/-- Reassembling per-chunk checks. -/
theorem all_of_chunks {α : Type} {f : α → Bool} {N : List α} {L : List (List α)}
    (hN : N = L.flatten) (h : ∀ S ∈ L, S.all f = true) : ∀ e ∈ N, f e = true := by
  intro e he
  rw [hN, List.mem_flatten] at he
  obtain ⟨S, hS, heS⟩ := he
  exact List.all_eq_true.1 (h S hS) e heS

/-- What `nodeOK` means. -/
theorem nodeOK_sound {n : Nat} {N : List NodeE} {T : List (Nat × Nat)} {e : NodeE}
    (h : nodeOK n N T e = true) :
    (NodeE.int e = true → look T (NodeE.id e) = opN (2 ^ (2 ^ n)) (look T (NodeE.a e)) (look T (NodeE.b e))) ∧
    (NodeE.int e = false → look T (NodeE.id e) = (baseTbls n).getD (NodeE.id e) 0) ∧
    look T (NodeE.id e) = look T (NodeE.rep e) := by
  unfold nodeOK at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨hloc, hcls⟩, _⟩, _⟩ := h
  refine ⟨fun hi => ?_, fun hi => ?_, hcls⟩
  · simp only [hi, if_true, Bool.and_eq_true, beq_iff_eq] at hloc; exact hloc.2
  · simp only [hi, Bool.false_eq_true, if_false, Bool.and_eq_true, beq_iff_eq] at hloc; exact hloc.2

theorem circOK_sound {n : Nat} {N : List NodeE} {T : List (Nat × Nat)} {c : List (Nat × Nat) × Nat × Nat}
    (h : circOK n N T c = true) : circTbl n c.1 c.2.1 = look T c.2.2 := by
  unfold circOK at h; simp only [Bool.and_eq_true, beq_iff_eq] at h; exact h.1

/-- Leaf tables at n = 4 (they equal the EDI05/EDI06 lane encodings). -/
theorem leafTbl_n4 : baseTbls 4 = [255, 3855, 13107, 21845, 0, 65535] := by decide

end EDI
