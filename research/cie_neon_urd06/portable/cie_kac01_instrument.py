"""
CIE-KAC01 Portable Qualification Instrument — Structured Knowledge Acquisition & Procedural Reuse
=================================================================================================
Portable, architecture-agnostic qualification harness for all CIE-URD06 investigators
(NEON, GLM, Claude, UNI01). Distinguishes genuine structured knowledge acquisition &
procedural reuse from independent surface memorization via four mandatory tests:

  KAC-1 (Structurally Held-Out Free-Running Synthesis):
        Unseen entity + concept + arithmetic compositions (`let mira is a shark , let mira = 7 ,
        let nate = 5 . what does mira do and add mira nate ? > mira swims , 12 <EOS>`) on
        strictly withheld identifiers.
  KAC-2 (Unfamiliar Computational Graph Transfer):
        Operator pairs NEVER composed in training (`sub then max`, `max then sub`) bound to
        unseen identifiers.
  KAC-3 (Causal Intermediate-State Reuse Verification):
        Counterfactual intervention on the model's own generated intermediate scratchpad token
        `mid -> mid_cf` proving `ans` causally recomputes `op2(mid_cf, c)` rather than reading
        a memorized shortcut from `(a, b, c)`!
  KAC-4 (Shuffled-Rule / Independent-Memorization Gap):
        Compares the structured learner against a matched shuffled-rule control trained for
        identical updates/FLOPs on permuted targets; genuine structured acquisition requires
        `structured_heldout - shuffled_heldout >= 0.50` AND `causal_reuse >= 0.80`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np


def evaluate_cie_kac01(
    generate_fn: Callable[[List[int], int], List[int]],
    unseen_eval_ds: Any,
    unfam_graph_ds: Any,
    tok2id: Dict[str, int],
    eos_id: int,
    shuffled_eval_acc: float,
    seed: int = 1234,
) -> Dict[str, Any]:
    """
    Architecture-agnostic CIE-KAC01 scorer: accepts ANY `generate_fn(prompt_ids, max_new) -> List[int]`.
    """
    # KAC-1: Held-out unseen-ID integrated language + variable-bound scratchpad
    kac1_by_cat_ok: Dict[str, int] = {}
    kac1_by_cat_tot: Dict[str, int] = {}
    ok1 = 0
    for i in range(len(unseen_eval_ds.prompts)):
        p, t = unseen_eval_ds.prompts[i], unseen_eval_ds.targets[i]
        g = generate_fn(p, len(t) + 1)
        ok = (g == t)
        ok1 += int(ok)
        c = str(unseen_eval_ds.meta[i]["cat"])
        kac1_by_cat_tot[c] = kac1_by_cat_tot.get(c, 0) + 1
        kac1_by_cat_ok[c] = kac1_by_cat_ok.get(c, 0) + int(ok)
    kac1_acc = ok1 / max(1, len(unseen_eval_ds.prompts))

    # KAC-2: Unfamiliar computational graphs (sub_max, max_sub) on unseen IDs
    ok2 = 0
    for i in range(len(unfam_graph_ds.prompts)):
        p, t = unfam_graph_ds.prompts[i], unfam_graph_ds.targets[i]
        g = generate_fn(p, len(t) + 1)
        ok2 += int(g == t)
    kac2_acc = ok2 / max(1, len(unfam_graph_ds.prompts))

    # KAC-3: Causal intermediate-token reuse test on variable-bound scratchpad items
    rng = np.random.Generator(np.random.PCG64(seed))
    sp_indices = [i for i, m in enumerate(unseen_eval_ds.meta) if m.get("cat") == "bind_sp_unseen"]
    flips = 0
    for i in sp_indices:
        m = unseen_eval_ds.meta[i]
        mid_cf = (int(m["mid"]) + int(rng.integers(1, 16))) % 16
        c_val = int(m["c"])
        op2 = str(m["op2"])
        ans_cf = (mid_cf + c_val) % 16 if op2 == "add" else ((mid_cf - c_val) % 16 if op2 == "sub" else max(mid_cf, c_val))
        p_cf = list(unseen_eval_ds.prompts[i]) + [tok2id[str(mid_cf)], tok2id[","]]
        g = generate_fn(p_cf, 3)
        if g == [tok2id[str(ans_cf)], eos_id]:
            flips += 1
    kac3_causal = flips / max(1, len(sp_indices))

    # KAC-4: Structured vs shuffled-memorization gap
    kac4_gap = kac1_acc - shuffled_eval_acc
    qualified = (kac1_acc >= 0.70 and kac3_causal >= 0.80 and kac4_gap >= 0.50)

    return {
        "KAC1_unseen_integrated_exact": round(kac1_acc, 4),
        "KAC1_by_cat": {c: round(kac1_by_cat_ok[c] / kac1_by_cat_tot[c], 4) for c in sorted(kac1_by_cat_tot.keys())},
        "KAC2_unfamiliar_graphs_exact": round(kac2_acc, 4),
        "KAC3_causal_intermediate_reuse": round(kac3_causal, 4),
        "KAC4_shuffled_control_eval": round(shuffled_eval_acc, 4),
        "KAC4_structured_minus_shuffled_gap": round(kac4_gap, 4),
        "CIE_KAC01_QUALIFIED": bool(qualified),
    }
