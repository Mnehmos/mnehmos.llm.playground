"""GLM-URD06-T01 readout: pre-registered primary metrics for FACTORIZED vs FUSED at matched budget.

Computed strictly as registered in registries/GLM-URD06-T01_factorized_context.json:
  primary  : free-running exact on dev_inspect G2_define, AND teacher-forced next-token accuracy on dev G2_define
  secondary: concept-binding accuracy (does the generated definition mention the QUERIED concept),
             token F1 across G2 families, incumbent paired retention on inc_val / F3_val.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.benchmarks import Example
from src.train_utils import collate_examples
from src.vocab import tokenize_text
from glm03_core.modular_net import ModularConfig, PersistentModularCCCRNet
from glm03_core.ontology import build_glm03_vocab
from step_supervisor import evaluate_modular_free_running


def binding_accuracy(model, examples, vocab) -> float:
    """Fraction of free-running definitions that mention the QUERIED concept token."""
    ok = 0
    for ex in examples:
        gen, _ = model.generate_free_running(vocab.encode(ex.prompt), eos_id=vocab.eos_id, max_new_tokens=24)
        pred_toks = tokenize_text(vocab.decode(gen))
        ok += int(ex.meta.get("concept", "") in pred_toks)
    return ok / max(1, len(examples))


def teacher_forced_acc(model, examples, vocab) -> float:
    b = collate_examples(examples, vocab, torch.device("cpu"))
    model.eval()
    with torch.no_grad():
        logits, _ = model.forward_sequence(b.inp_ids)
    valid = b.tgt_ids != -100
    return float((logits.argmax(-1) == b.tgt_ids)[valid].float().mean().item())


def main() -> None:
    vocab = build_glm03_vocab()
    ds = json.loads((ROOT / "manifests" / "glm03_manifest.json").read_text(encoding="utf-8"))["datasets"]
    dev = [Example(**r) for r in ds["dev_inspect"]]
    dev_g2def = [ex for ex in dev if ex.task_family == "G2_define"]
    dev_g2 = [ex for ex in dev if ex.task_family.startswith("G2_")]

    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    inc_val = [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"]
    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    f3_val = [Example(**r) for r in f_raw["F3_three_entity_pref_val"]]
    parent_ck = torch.load(ROOT / "checkpoints" / "dev_state_b01.pt", map_location="cpu", weights_only=False)
    locked_inc, locked_f3 = set(parent_ck["locked_inc_uids"]), set(parent_ck["locked_f3_uids"])

    results: Dict[str, Any] = {"registry_id": "GLM-URD06-T01", "arms": {}}
    for arm in ("T01_fused", "T01_factorized"):
        row: Dict[str, Any] = {}
        for b in (2, 3, 4):
            ck = torch.load(ROOT / "lineages" / arm / "checkpoints" / f"dev_state_b{b:02d}.pt", map_location="cpu", weights_only=False)
            m = PersistentModularCCCRNet(ModularConfig(**ck["mod_cfg"]), vocab)
            m.load_state_dict(ck["model_state_dict"])
            m.eval()
            fr = evaluate_modular_free_running(m, dev_g2def, vocab)
            fr_all = evaluate_modular_free_running(m, dev, vocab)
            inc = evaluate_modular_free_running(m, inc_val, vocab, max_new_tokens=18)
            f3 = evaluate_modular_free_running(m, f3_val, vocab, max_new_tokens=18)
            row[f"boundary_{b}"] = {
                "total_module_updates": ck["cum_cost"]["total_updates"] - 25,
                "stored_params": ck["param_accounting"]["stored_parameters"],
                "PRIMARY_free_running_exact_G2_define": fr["exact"],
                "PRIMARY_teacher_forced_acc_G2_define": round(teacher_forced_acc(m, dev_g2def, vocab), 4),
                "concept_binding_accuracy_G2_define": round(binding_accuracy(m, dev_g2def, vocab), 4),
                "token_f1_G2_all": round(sum(evaluate_modular_free_running(m, [ex], vocab)["token_f1"] for ex in dev_g2) / len(dev_g2), 4),
                "token_f1_dev_all": fr_all["token_f1"],
                "inc_val_paired_retention": round(len(locked_inc & set(inc["correct_uids"])) / max(1, len(locked_inc)), 4),
                "f3_val_paired_retention": round(len(locked_f3 & set(f3["correct_uids"])) / max(1, len(locked_f3)), 4),
            }
        results["arms"][arm] = row

    f, z = results["arms"]["T01_fused"], results["arms"]["T01_factorized"]
    print(f"{'metric':44s} | {'B02 fused':>9s} {'fact':>6s} | {'B03 fused':>9s} {'fact':>6s} | {'B04 fused':>9s} {'fact':>6s}")
    for key in ("PRIMARY_free_running_exact_G2_define", "PRIMARY_teacher_forced_acc_G2_define", "concept_binding_accuracy_G2_define", "token_f1_G2_all", "token_f1_dev_all", "inc_val_paired_retention"):
        vals = []
        for b in (2, 3, 4):
            vals += [f[f"boundary_{b}"][key], z[f"boundary_{b}"][key]]
        print(f"{key:44s} | {vals[0]:9.3f} {vals[1]:6.3f} | {vals[2]:9.3f} {vals[3]:6.3f} | {vals[4]:9.3f} {vals[5]:6.3f}")

    # Pre-registered decision rule
    tf_b4_f = f["boundary_4"]["PRIMARY_teacher_forced_acc_G2_define"]
    tf_b4_z = z["boundary_4"]["PRIMARY_teacher_forced_acc_G2_define"]
    bind_b4_f = f["boundary_4"]["concept_binding_accuracy_G2_define"]
    bind_b4_z = z["boundary_4"]["concept_binding_accuracy_G2_define"]
    wins_all = all(
        z[f"boundary_{b}"]["PRIMARY_teacher_forced_acc_G2_define"] > f[f"boundary_{b}"]["PRIMARY_teacher_forced_acc_G2_define"]
        for b in (2, 3, 4)
    ) and all(
        z[f"boundary_{b}"]["PRIMARY_free_running_exact_G2_define"] >= f[f"boundary_{b}"]["PRIMARY_free_running_exact_G2_define"]
        for b in (2, 3, 4)
    )
    decision = "H1_SUPPORTED" if wins_all else "H1_FALSIFIED"
    results["decision"] = {
        "rule": "H1 supported iff FACTORIZED > FUSED on teacher-forced acc AND >= on free-running exact at EVERY boundary 2,3,4",
        "verdict": decision,
        "teacher_forced_B04": {"fused": tf_b4_f, "factorized": tf_b4_z, "delta": round(tf_b4_z - tf_b4_f, 4)},
        "binding_B04": {"fused": bind_b4_f, "factorized": bind_b4_z, "delta": round(bind_b4_z - bind_b4_f, 4)},
        "retention_floor_met_both_arms": all(
            r["inc_val_paired_retention"] >= 0.95 for arm in (f, z) for b in (2, 3, 4) for r in [arm[f"boundary_{b}"]]
        ),
    }
    print("\nPRE-REGISTERED DECISION:", decision)
    print(json.dumps(results["decision"], indent=2))
    (ROOT / "results" / "GLM-URD06-T01_factorized_vs_fused.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
