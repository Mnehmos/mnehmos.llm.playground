"""Execute Experiments C & D on the canonical persistent CIE-GLM01 lineage.

Experiment C: Learning new computational knowledge through conversation.
  - Compares Purely Trained CCCR-Net (C1) vs Canonical Hybrid CCCR-Net (C2) vs
    Programmed Template Baseline (C3) across KNOWN / INFERABLE / AMBIGUOUS / UNSUPPORTED
    on unseen predicates, unseen operands, and adversarial paraphrases.
Experiment D: Compositional intellectual development.
  - Evaluates 7 progressive compositional families on sealed_qual:
    self-composition (wug=dax(dax)), nested binary, variable binding, bounded recurrence,
    conditional computation, mathematical explanation, and knowledge revision.
  - Executes 3 causal reuse proofs: primitive ablation, reuse vs independent relearning,
    and live knowledge revision propagation.
"""

from __future__ import annotations

import copy
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.accounting import (
    ResourceLedger,
    count_parameters,
    save_checkpoint,
    seed_everything,
)
from src.benchmarks import (
    DECLARED_AFFINE_HYPOTHESES,
    TRAIN_KNOWN_RULES,
    Example,
    generate_compositional_dataset,
    generate_conversational_dataset,
    generate_epistemic_math_dataset,
    save_manifest,
)
from src.diagnostics import evaluate_free_running
from src.math_trainer import evaluate_canonical_math, train_domain_router, train_math_perception
from src.model import CCCRNet, CanonicalCCCRNet, ModelConfig
from src.train_utils import collate_examples, sample_minibatch, train_step
from src.vocab import Vocabulary


def programmed_template_baseline(prompt: str, known_rules: Dict[str, Tuple[int, int]]) -> str:
    """C3 control: brittle rigid template parser + same 60-hypothesis tensor bank (0 learned params).
    Only matches the canonical 'A <pred> of <x> is <y>.' template — illustrates why learned neural
    perception is needed for adversarial paraphrases!
    """
    obs_matches = re.findall(r"A ([a-z]+) of (-?\d+) is (-?\d+)\.", prompt)
    q_match = re.search(r"What is a ([a-z]+) of (-?\d+)\?", prompt)
    if not q_match:
        return "that relationship is unsupported."
    q_pred = q_match.group(1).lower()
    qx = int(q_match.group(2))
    obs = [(int(x), int(y)) for p, x, y in obs_matches if p.lower() == q_pred]
    if obs:
        compat = [
            (a, b) for (a, b) in DECLARED_AFFINE_HYPOTHESES
            if all(a * x + b == y for x, y in obs)
        ]
        if len(compat) == 0:
            return "that relationship is unsupported."
        if len(compat) > 1:
            return "that relationship is ambiguous."
        a, b = compat[0]
        return f"a {q_pred} of {qx} is {a * qx + b}."
    if q_pred in known_rules:
        a, b = known_rules[q_pred]
        return f"a {q_pred} of {qx} is {a * qx + b}."
    return "that relationship is unsupported."


def eval_programmed_baseline(examples: List[Example], vocab: Vocabulary) -> Dict[str, Any]:
    from collections import defaultdict
    exact = 0
    per_fam = defaultdict(lambda: {"n": 0, "exact": 0})
    for ex in examples:
        pred = programmed_template_baseline(ex.prompt, TRAIN_KNOWN_RULES)
        target = vocab.decode(vocab.encode(ex.target)).strip()
        ok = pred.strip().lower() == target.strip().lower()
        exact += int(ok)
        per_fam[ex.task_family]["n"] += 1
        per_fam[ex.task_family]["exact"] += int(ok)
    return {
        "n": len(examples),
        "exact_accuracy": exact / max(1, len(examples)),
        "per_family": {k: {"n": v["n"], "exact": v["exact"] / max(1, v["n"])} for k, v in per_fam.items()},
    }


def main() -> None:
    seed_everything(404)
    vocab = Vocabulary.build_default()
    device = torch.device("cpu")

    # 1. Generate strictly separated 4-way manifests for Experiments C & D
    c_train = (
        generate_epistemic_math_dataset("train", n_per_category=80, seed=5001, paraphrase=False)
        + generate_epistemic_math_dataset("train", n_per_category=50, seed=5002, paraphrase=True)
    )
    c_dev = generate_epistemic_math_dataset("dev_diag", n_per_category=20, seed=5101, paraphrase=False)
    c_val = generate_epistemic_math_dataset("val_select", n_per_category=25, seed=5201, paraphrase=True)
    c_sealed_std = generate_epistemic_math_dataset("sealed_qual", n_per_category=30, seed=5301, paraphrase=False)
    c_sealed_para = generate_epistemic_math_dataset("sealed_qual", n_per_category=30, seed=5302, paraphrase=True)

    c_sha = save_manifest(
        ROOT / "manifests" / "exp_c_manifest.json",
        {
            "train": c_train,
            "dev_diag": c_dev,
            "val_select": c_val,
            "sealed_qual_std": c_sealed_std,
            "sealed_qual_para": c_sealed_para,
        },
    )

    d_train = generate_compositional_dataset("train", n_per_family=55, seed=6001)
    d_val = generate_compositional_dataset("val_select", n_per_family=15, seed=6201)
    d_sealed = generate_compositional_dataset("sealed_qual", n_per_family=25, seed=6301)
    d_sha = save_manifest(
        ROOT / "manifests" / "exp_d_manifest.json",
        {"train": d_train, "val_select": d_val, "sealed_qual": d_sealed},
    )
    print(f"Saved Exp C manifest ({c_sha[:12]}...) and Exp D manifest ({d_sha[:12]}...)", flush=True)

    # 2. C1: Purely gradient-trained CCCR-Net (no hypothesis bank / arithmetic subspace)
    print("\n=== Experiment C1: Purely Gradient-Trained CCCR-Net ===", flush=True)
    c1_ledger = ResourceLedger(experiment_id="exp_c1_pure_trained")
    c1_cfg = ModelConfig(arm="learned_ccsr", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80)
    c1_model = CCCRNet(c1_cfg, vocab).to(device)
    c1_opt = torch.optim.AdamW([p for p in c1_model.parameters() if p.requires_grad], lr=3.5e-3, weight_decay=1e-4)
    c1_ledger.model_stats = count_parameters(c1_model)
    c1_ledger.start_timer()
    rng = random.Random(555)
    for step in range(1, 301):
        mb = sample_minibatch(c_train, 32, rng)
        b = collate_examples(mb, vocab, device)
        m = train_step(c1_model, c1_opt, b, value_weight=2.0, ortho_weight=0.1)
        c1_ledger.gradient_updates += 1
        c1_ledger.training_examples += len(mb)
        if step % 100 == 0:
            ev_v = evaluate_free_running(c1_model, c_val[:60], vocab)
            print(f"  [C1_pure_trained] step={step} loss={m['total_loss']:.3f} val_exact={ev_v['free_running_exact']:.3f}", flush=True)
    c1_ledger.stop_timer()
    c1_std = evaluate_free_running(c1_model, c_sealed_std, vocab)
    c1_para = evaluate_free_running(c1_model, c_sealed_para, vocab)
    print(
        f"  C1 Sealed Std={c1_std['free_running_exact']:.3f} "
        f"(known={c1_std['per_family']['math_known']['exact']:.3f}, "
        f"infer={c1_std['per_family']['math_infer']['exact']:.3f}, "
        f"ambig={c1_std['per_family']['math_ambig']['exact']:.3f}, "
        f"unsup={c1_std['per_family']['math_unsup']['exact']:.3f})",
        flush=True,
    )
    print(f"  C1 Sealed Para={c1_para['free_running_exact']:.3f}", flush=True)

    # 3. C3: Programmed template baseline (0 learned params)
    c3_std = eval_programmed_baseline(c_sealed_std, vocab)
    c3_para = eval_programmed_baseline(c_sealed_para, vocab)
    print(f"\n=== Experiment C3: Programmed Template Control ===", flush=True)
    print(f"  C3 Sealed Std={c3_std['exact_accuracy']:.3f} | Sealed Para={c3_para['exact_accuracy']:.3f}", flush=True)

    # 4. C2: Canonical Persistent Network (loading best conversational parent checkpoint!)
    print("\n=== Experiment C2: Canonical Persistent CCCR-Net (Hybrid Subspace) ===", flush=True)
    parent_path = ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt"
    if not parent_path.exists():
        parent_path = ROOT / "checkpoints" / "chk02_canonical_ccsr.pt"
    parent_ckpt = torch.load(parent_path, map_location="cpu", weights_only=False)
    core_cfg = ModelConfig(**parent_ckpt["config"])
    canonical = CanonicalCCCRNet(core_cfg, vocab).to(device)
    canonical.core.load_state_dict(parent_ckpt["model_state_dict"])
    print(f"  Loaded canonical parent {parent_path.name} ({count_parameters(canonical)['stored_parameters']} total stored params)", flush=True)

    # Pre-check conversational competence before adding math subspace
    conv_train = generate_conversational_dataset("train", n_per_family=100, seed=1001, adversarial_paraphrase=False)
    conv_sealed = [
        ex for ex in generate_conversational_dataset("sealed_qual", n_per_family=30, seed=4004, adversarial_paraphrase=True)
        if ex.task_family != "math_conv"
    ]
    pre_conv = evaluate_free_running(canonical.core, conv_sealed, vocab)
    pre_conv_ok = set(pre_conv["correct_uids"])

    c2_ledger = ResourceLedger(experiment_id="exp_cd_canonical_hybrid")
    c2_ledger.model_stats = count_parameters(canonical)
    c2_ledger.start_timer()

    # Train neural linguistic perception (role_head + intent_head) ONLY on train splits!
    all_math_train = c_train + d_train
    perc_log = train_math_perception(canonical.math_sub, all_math_train, vocab, updates=400, batch_size=32, lr=4e-3, seed=202)
    c2_ledger.gradient_updates += perc_log["updates"]
    c2_ledger.training_examples += perc_log["updates"] * 32
    print(f"  Trained math perception: updates={perc_log['updates']}, final_loss={perc_log['final_loss']:.4f}", flush=True)

    # Train domain router (210 params) while freezing core weights
    route_log = train_domain_router(canonical, conv_train, all_math_train, vocab, updates=150, batch_size=32, lr=5e-3, seed=303)
    c2_ledger.gradient_updates += route_log["updates"]
    c2_ledger.training_examples += route_log["updates"] * 32
    print(f"  Trained internal domain router: updates={route_log['updates']}, final_loss={route_log['final_loss']:.4f}", flush=True)

    # Acquire all 4 KNOWN primitives conversationally (NO hardcoding!)
    canonical.math_sub.clear_primitives()
    acq_traces = {}
    for pred, (a, b) in TRAIN_KNOWN_RULES.items():
        teach_prompt = (
            f"User: A {pred} of 2 is {a * 2 + b}. "
            f"User: A {pred} of 4 is {a * 4 + b}. "
            f"User: A {pred} of 7 is {a * 7 + b}. "
            f"User: What is a {pred} of 5? Assistant:"
        )
        out_ids, tr = canonical.respond_free_running(vocab.encode(teach_prompt), eos_id=vocab.eos_id, persist_inferred=True)
        acq_traces[pred] = {
            "prompt": teach_prompt,
            "response": vocab.decode(out_ids),
            "inferred_params": tr.get("params"),
            "status": tr.get("status"),
        }
    print("  Conversational primitive acquisition traces:", json.dumps({k: v["inferred_params"] for k, v in acq_traces.items()}), flush=True)

    c2_ledger.stop_timer()

    # Evaluate Experiment C on sealed_qual (standard + adversarial paraphrases) autonomously!
    c2_val = evaluate_canonical_math(canonical, c_val, vocab, use_router=True)
    c2_std = evaluate_canonical_math(canonical, c_sealed_std, vocab, use_router=True, return_predictions=True)
    c2_para = evaluate_canonical_math(canonical, c_sealed_para, vocab, use_router=True, return_predictions=True)

    # Verify retention of conversational sealed_qual through the autonomous unified router!
    post_conv_exact = 0
    post_conv_ok = set()
    post_routed_conv = 0
    for ex in conv_sealed:
        out_ids, tr = canonical.respond_free_running(vocab.encode(ex.prompt), eos_id=vocab.eos_id)
        if tr.get("routed_domain") == "core_conv":
            post_routed_conv += 1
        pred_s = vocab.decode(out_ids).strip()
        targ_s = vocab.decode(vocab.encode(ex.target)).strip()
        if pred_s == targ_s:
            post_conv_exact += 1
            post_conv_ok.add(ex.uid)
    conv_retention = len(pre_conv_ok & post_conv_ok) / max(1, len(pre_conv_ok)) if pre_conv_ok else 1.0

    print(
        f"  C2 Sealed Std={c2_std['exact_accuracy']:.3f} (routed_math={c2_std['routed_math_rate']:.3f}) | "
        f"Sealed Para={c2_para['exact_accuracy']:.3f} (routed_math={c2_para['routed_math_rate']:.3f})",
        flush=True,
    )
    print(f"  C2 Sealed Std per-family: {json.dumps(c2_std['per_family'])}", flush=True)
    print(f"  C2 Sealed Para per-family: {json.dumps(c2_para['per_family'])}", flush=True)
    print(
        f"  Conversational retention after math integration: "
        f"pre={pre_conv['free_running_exact']:.3f}, post={post_conv_exact/len(conv_sealed):.3f}, "
        f"retention={conv_retention:.3f} (routed_conv={post_routed_conv/len(conv_sealed):.3f})",
        flush=True,
    )

    sha3 = save_checkpoint(
        ROOT / "checkpoints" / "chk03_canonical_math.pt",
        canonical,
        None,
        core_cfg.__dict__,
        {
            "lineage": "CIE-GLM01",
            "step": 3,
            "stage": "exp_c_canonical_math",
            "parent_checkpoint": parent_path.name,
        },
        {"sealed_std": c2_std["exact_accuracy"], "sealed_para": c2_para["exact_accuracy"], "conv_retention": conv_retention},
        c2_ledger,
    )

    # ================= EXPERIMENT D: COMPOSITIONAL INTELLECTUAL DEVELOPMENT =================
    print("\n=== Experiment D: Compositional Development (7 Families on Sealed Qual) ===", flush=True)
    d_val_ev = evaluate_canonical_math(canonical, d_val, vocab, use_router=True)
    d_sealed_ev = evaluate_canonical_math(canonical, d_sealed, vocab, use_router=True, return_predictions=True)
    print(f"  Exp D Val={d_val_ev['exact_accuracy']:.3f} | Sealed={d_sealed_ev['exact_accuracy']:.3f}", flush=True)
    for fam, vals in sorted(d_sealed_ev["per_family"].items()):
        print(f"    {fam:15s}: {vals['exact']:.3f} (n={vals['n']})", flush=True)

    # D-Reuse-1: Causal Primitive Ablation (erase 'dax' from persistent memory P)
    dax_items = [ex for ex in d_sealed if ex.task_family == "comp_twice" and ex.meta["base_pred"] == "dax"]
    non_dax_items = [ex for ex in d_sealed if ex.task_family == "comp_twice" and ex.meta["base_pred"] != "dax"]
    pre_dax = evaluate_canonical_math(canonical, dax_items, vocab, use_router=True)["exact_accuracy"] if dax_items else 0.0
    pre_other = evaluate_canonical_math(canonical, non_dax_items, vocab, use_router=True)["exact_accuracy"] if non_dax_items else 0.0

    saved_prim = (
        canonical.math_sub.prim_mem_keys.clone(),
        canonical.math_sub.prim_mem_params.clone(),
        canonical.math_sub.prim_mem_active.clone(),
    )
    emb_table = canonical.core.embed.all_embeddings().detach()
    ablated_ok = canonical.math_sub.ablate_primitive(emb_table[vocab.tok2id["dax"]])
    post_dax = evaluate_canonical_math(canonical, dax_items, vocab, use_router=True)["exact_accuracy"] if dax_items else 0.0
    post_other = evaluate_canonical_math(canonical, non_dax_items, vocab, use_router=True)["exact_accuracy"] if non_dax_items else 0.0
    # Restore primitive memory
    canonical.math_sub.prim_mem_keys.copy_(saved_prim[0])
    canonical.math_sub.prim_mem_params.copy_(saved_prim[1])
    canonical.math_sub.prim_mem_active.copy_(saved_prim[2])

    print(
        f"  D-Reuse-1 (Causal Ablation of 'dax'): ablated={ablated_ok} | "
        f"dax-comp {pre_dax:.3f} -> {post_dax:.3f} | non-dax-comp {pre_other:.3f} -> {post_other:.3f}",
        flush=True,
    )

    # D-Reuse-2: With vs Without Prior Primitive (fresh CCCR-Net independently relearning wug(x)=4x+3)
    wug_train_ex = [
        Example(
            uid=f"wug_tr_{x}",
            split="train",
            task_family="comp_twice",
            prompt=f"User: What is a wug of {x}? Assistant:",
            target=f"A wug of {x} is {4 * x + 3} .",
            answer_value=str(4 * x + 3),
            prefix_tokens=f"A wug of {x} is",
            entity_queried="wug",
            meta={},
        )
        for x in range(1, 21)
    ]
    wug_test_ex = [
        Example(
            uid=f"wug_te_{x}",
            split="sealed_qual",
            task_family="comp_twice",
            prompt=f"User: What is a wug of {x}? Assistant:",
            target=f"A wug of {x} is {4 * x + 3} .",
            answer_value=str(4 * x + 3),
            prefix_tokens=f"A wug of {x} is",
            entity_queried="wug",
            meta={},
        )
        for x in range(21, 36)
    ]
    fresh_m = CCCRNet(c1_cfg, vocab).to(device)
    fresh_opt = torch.optim.AdamW([p for p in fresh_m.parameters() if p.requires_grad], lr=4e-3)
    for _ in range(200):
        b = collate_examples(wug_train_ex, vocab, device)
        train_step(fresh_m, fresh_opt, b, value_weight=2.0)
    fresh_in = evaluate_free_running(fresh_m, wug_train_ex, vocab)["free_running_exact"]
    fresh_ood = evaluate_free_running(fresh_m, wug_test_ex, vocab)["free_running_exact"]

    # With prior primitive 'dax': 0 numeric examples, 0 updates, purely compositional definition!
    reuse_ok = 0
    for x in range(21, 36):
        p = f"User: A wug is the result of applying dax twice. User: What is a wug of {x}? Assistant:"
        out_ids, _ = canonical.respond_free_running(vocab.encode(p), eos_id=vocab.eos_id)
        if vocab.decode(out_ids).strip() == f"a wug of {x} is {4 * x + 3}.":
            reuse_ok += 1
    reuse_ood = reuse_ok / 15.0
    print(
        f"  D-Reuse-2 (wug = dax(dax)): WITH prior dax (0 examples, 0 updates) OOD={reuse_ood:.3f} | "
        f"WITHOUT dax (fresh net, 20 examples, 200 updates) ID={fresh_in:.3f}, OOD={fresh_ood:.3f}",
        flush=True,
    )

    # D-Reuse-3: Live Knowledge Revision Propagation (dax: 2x+1 -> 3x+1 => wug(3): 15 -> 31)
    q_wug3 = "User: A wug is the result of applying dax twice. User: What is a wug of 3? Assistant:"
    before_rev_ids, _ = canonical.respond_free_running(vocab.encode(q_wug3), eos_id=vocab.eos_id)
    before_rev = vocab.decode(before_rev_ids)

    rev_prompt = "User: A dax of 2 is 7. User: A dax of 4 is 13. User: What is a dax of 5? Assistant:"
    rev_out_ids, rev_tr = canonical.respond_free_running(vocab.encode(rev_prompt), eos_id=vocab.eos_id, persist_inferred=True)
    after_rev_ids, _ = canonical.respond_free_running(vocab.encode(q_wug3), eos_id=vocab.eos_id)
    after_rev = vocab.decode(after_rev_ids)

    # Restore original dax (2x+1) in canonical checkpoint
    canonical.math_sub.prim_mem_keys.copy_(saved_prim[0])
    canonical.math_sub.prim_mem_params.copy_(saved_prim[1])
    canonical.math_sub.prim_mem_active.copy_(saved_prim[2])

    print(
        f"  D-Reuse-3 (Live Revision Propagation): wug(3) before='{before_rev}' -> "
        f"revise dax={rev_tr.get('params')} -> wug(3) after='{after_rev}'",
        flush=True,
    )

    sha4 = save_checkpoint(
        ROOT / "checkpoints" / "chk04_canonical_compositional.pt",
        canonical,
        None,
        core_cfg.__dict__,
        {
            "lineage": "CIE-GLM01",
            "step": 4,
            "stage": "exp_d_canonical_compositional",
            "parent_checkpoint": "chk03_canonical_math.pt",
        },
        {"exp_d_sealed": d_sealed_ev["exact_accuracy"], "reuse_ood": reuse_ood, "conv_retention": conv_retention},
        c2_ledger,
    )

    out_payload = {
        "exp_c_manifest_sha256": c_sha,
        "exp_d_manifest_sha256": d_sha,
        "chk03_sha256": sha3,
        "chk04_sha256": sha4,
        "exp_c": {
            "C1_pure_trained": {
                "params": c1_ledger.model_stats,
                "sealed_std": {k: v for k, v in c1_std.items() if not k.startswith("_") and k != "correct_uids"},
                "sealed_para": {k: v for k, v in c1_para.items() if not k.startswith("_") and k != "correct_uids"},
                "resource_ledger": c1_ledger.to_dict(),
            },
            "C2_canonical_hybrid": {
                "params": c2_ledger.model_stats,
                "primitive_acquisition_traces": acq_traces,
                "val_select": c2_val,
                "sealed_std": {k: v for k, v in c2_std.items() if k != "predictions"},
                "sealed_para": {k: v for k, v in c2_para.items() if k != "predictions"},
                "conversational_retention": {
                    "pre_exact": pre_conv["free_running_exact"],
                    "post_exact": post_conv_exact / len(conv_sealed),
                    "retention": conv_retention,
                    "routed_conv_rate": post_routed_conv / len(conv_sealed),
                },
                "resource_ledger": c2_ledger.to_dict(),
            },
            "C3_programmed_template_control": {
                "sealed_std": c3_std,
                "sealed_para": c3_para,
            },
        },
        "exp_d": {
            "val_select": d_val_ev,
            "sealed_qual": {k: v for k, v in d_sealed_ev.items() if k != "predictions"},
            "causal_ablation_dax": {
                "ablated": ablated_ok,
                "dax_comp_before": pre_dax,
                "dax_comp_after": post_dax,
                "non_dax_comp_before": pre_other,
                "non_dax_comp_after": post_other,
            },
            "reuse_vs_relearning": {
                "with_prior_dax_updates": 0,
                "with_prior_dax_examples": 0,
                "with_prior_dax_ood_exact": reuse_ood,
                "without_dax_updates": 200,
                "without_dax_examples": 20,
                "without_dax_id_exact": fresh_in,
                "without_dax_ood_exact": fresh_ood,
            },
            "live_revision_propagation": {
                "query": q_wug3,
                "before_revision": before_rev,
                "revision_prompt": rev_prompt,
                "revised_params": rev_tr.get("params"),
                "after_revision": after_rev,
                "exact_propagation": (before_rev == "a wug of 3 is 15." and after_rev == "a wug of 3 is 31."),
            },
        },
    }
    (ROOT / "results" / "exp_cd_results.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    (ROOT / "results" / "exp_cd_sealed_predictions.json").write_text(
        json.dumps(
            {
                "exp_c_std": c2_std["predictions"],
                "exp_c_para": c2_para["predictions"],
                "exp_d_sealed": d_sealed_ev["predictions"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nSaved Exp C & D results and checkpoints cleanly!")


if __name__ == "__main__":
    main()
