/-
  CIE_NEON_URD06.AutoregressiveSpec — Executable Lean 4 Specification for
  ANLU Ontology, Contextual Polysemy & Conversational Grounding
  =======================================================================
  Mirrors `research/cie_neon_urd06/src/ar_curriculum.py` for independent
  verification of NEON-AR v1's free-running autoregressive generations.
-/

namespace CIE_NEON_URD06

inductive Concept where
  | dog | cat | wolf | sparrow | eagle | car | boat
  | mammal | bird | animal | vehicle
  deriving DecidableEq, Repr

/-- Direct taxonomic parent in the 3-level ANLU conceptual ontology. -/
def parentConcept : Concept → Option Concept
  | .dog     => some .mammal
  | .cat     => some .mammal
  | .wolf    => some .mammal
  | .sparrow => some .bird
  | .eagle   => some .bird
  | .mammal  => some .animal
  | .bird    => some .animal
  | .car     => some .vehicle
  | .boat    => some .vehicle
  | .animal  => none
  | .vehicle => none

/-- Reflexive-transitive taxonomic subsumption (`isA c target`). -/
inductive IsA : Concept → Concept → Prop where
  | refl (c : Concept) : IsA c c
  | step {c p t : Concept} : parentConcept c = some p → IsA p t → IsA c t

theorem isA_trans {a b c : Concept} (h1 : IsA a b) (h2 : IsA b c) : IsA a c := by
  induction h1 with
  | refl => exact h2
  | step hp _ ih => exact IsA.step hp (ih h2)

/-- Verified unseen transitive inferences tested in NEON-AR v1 Stage 1 held-out eval. -/
theorem unseen_transitive_ontology_witnesses :
    IsA .wolf .animal ∧ IsA .eagle .animal ∧ IsA .dog .animal := by
  refine ⟨IsA.step rfl (IsA.step rfl (IsA.refl _)),
          IsA.step rfl (IsA.step rfl (IsA.refl _)),
          IsA.step rfl (IsA.step rfl (IsA.refl _))⟩

/-- True contextual polysemy specification (same surface word, disjoint senses). -/
inductive PolyWord where | bank | bat | light | bark deriving DecidableEq
inductive PolyCtx  where | river | money | night | sport | dark | weight | dog | tree deriving DecidableEq
inductive Sense    where | shore | vault | mammal | club | bright | small | sound | wood | unknown deriving DecidableEq

def resolvePolysemy (w : PolyWord) (ctx : PolyCtx) : Sense :=
  match w, ctx with
  | .bank,  .river  => .shore
  | .bank,  .money  => .vault
  | .bat,   .night  => .mammal
  | .bat,   .sport  => .club
  | .light, .dark   => .bright
  | .light, .weight => .small
  | .bark,  .dog    => .sound
  | .bark,  .tree   => .wood
  | _,      _       => .unknown

/-- Theorem: All four polysemous surface words map opposite contexts to strictly distinct senses. -/
theorem polysemy_disjoint_senses :
    resolvePolysemy .bank .river ≠ resolvePolysemy .bank .money ∧
    resolvePolysemy .bat .night ≠ resolvePolysemy .bat .sport ∧
    resolvePolysemy .light .dark ≠ resolvePolysemy .light .weight ∧
    resolvePolysemy .bark .dog ≠ resolvePolysemy .bark .tree := by
  decide

end CIE_NEON_URD06
