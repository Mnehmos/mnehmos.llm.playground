/-
  Kernel-checked certificate C6S about persisted EDI06S node tables
  (`edi06s/results/edi06s_n{4,6}_retain.npz` with `workload_n{4,6}.json`), generated into
  `E06SCertData.lean` (data) and `E06SCertChunks.lean` (one `decide +kernel` per chunk).
  Built by the separate target `lake build EDI06SCert`.  Definitions: `E06S_CertCore.lean`.

  This is a fact about the two persisted states, not a proof that the NumPy machine is
  correct on other runs.
-/
import EDI.E06SCertChunks

namespace EDI

/-- **C6S (n = 4), local semantics.** Every stored internal node's table is the NAND of its
children's tables, and every leaf's table is its definition. -/
theorem edi06s_n4_semantics : ∀ e ∈ e6sN4Nodes,
    (NodeE.int e = true → look e6sN4Tbls (NodeE.id e) = opN (2 ^ (2 ^ 4)) (look e6sN4Tbls (NodeE.a e)) (look e6sN4Tbls (NodeE.b e))) ∧
    (NodeE.int e = false → look e6sN4Tbls (NodeE.id e) = (baseTbls 4).getD (NodeE.id e) 0) :=
  fun e he => let h := nodeOK_sound (all_of_chunks e6sN4Nodes_chunks e6sN4_nodes_all e he); ⟨h.1, h.2.1⟩

/-- **C6S (n = 4), classes.** Every node (retained alternatives included) has its class
representative's function. -/
theorem edi06s_n4_classes : ∀ e ∈ e6sN4Nodes, look e6sN4Tbls (NodeE.id e) = look e6sN4Tbls (NodeE.rep e) :=
  fun e he => (nodeOK_sound (all_of_chunks e6sN4Nodes_chunks e6sN4_nodes_all e he)).2.2

/-- **C6S (n = 4), functional reduction.** Representatives have pairwise distinct functions. -/
theorem edi06s_n4_reduced : (repTbls e6sN4Nodes e6sN4Tbls).Nodup := allDistinct_sound e6sN4_reps_distinct

/-- **C6S (n = 4), circuits.** Every ingested circuit computes its class's function. -/
theorem edi06s_n4_circuits : ∀ c ∈ e6sN4Circuits, circTbl 4 c.1 c.2.1 = look e6sN4Tbls c.2.2 :=
  fun c hc => circOK_sound (all_of_chunks e6sN4Circuits_chunks e6sN4_circs_all c hc)

/-- **C6S (n = 6)** The same for the persisted n = 6 node table. -/
theorem edi06s_n6_semantics : ∀ e ∈ e6sN6Nodes,
    (NodeE.int e = true → look e6sN6Tbls (NodeE.id e) = opN (2 ^ (2 ^ 6)) (look e6sN6Tbls (NodeE.a e)) (look e6sN6Tbls (NodeE.b e))) ∧
    (NodeE.int e = false → look e6sN6Tbls (NodeE.id e) = (baseTbls 6).getD (NodeE.id e) 0) :=
  fun e he => let h := nodeOK_sound (all_of_chunks e6sN6Nodes_chunks e6sN6_nodes_all e he); ⟨h.1, h.2.1⟩

theorem edi06s_n6_classes : ∀ e ∈ e6sN6Nodes, look e6sN6Tbls (NodeE.id e) = look e6sN6Tbls (NodeE.rep e) :=
  fun e he => (nodeOK_sound (all_of_chunks e6sN6Nodes_chunks e6sN6_nodes_all e he)).2.2

theorem edi06s_n6_reduced : (repTbls e6sN6Nodes e6sN6Tbls).Nodup := allDistinct_sound e6sN6_reps_distinct

theorem edi06s_n6_circuits : ∀ c ∈ e6sN6Circuits, circTbl 6 c.1 c.2.1 = look e6sN6Tbls c.2.2 :=
  fun c hc => circOK_sound (all_of_chunks e6sN6Circuits_chunks e6sN6_circs_all c hc)

/-- **Negative control.** A stored node with its class pointer redirected to another class
fails the per-node check, so the class pointers are load-bearing in the certificate. -/
theorem edi06s_n4_corrupt_rejected : nodeOK 4 e6sN4Nodes e6sN4Tbls e6sN4CorruptNode = false := e6sN4_corrupt_fails
theorem edi06s_n6_corrupt_rejected : nodeOK 6 e6sN6Nodes e6sN6Tbls e6sN6CorruptNode = false := e6sN6_corrupt_fails

end EDI
