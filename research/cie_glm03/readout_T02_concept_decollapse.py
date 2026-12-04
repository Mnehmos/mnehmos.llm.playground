"""GLM-URD06-T02 readout: pre-registered metrics for concept-separation (T02_sep) vs control (T02_control).

Computed strictly as registered in registries/GLM-URD06-T02_concept_decollapse.json:
  primary  : concept-binding accuracy on dev_inspect G2_define AND free-running exact on dev G2_define
  secondary: effective rank of h_sem across 12 concepts, output rank of the queried concept token at
             the first answer position, teacher-forced accuracy, incumbent paired retention.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F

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

CONCEPTS12 = ["lantern", "kettle", "compass", "cloak", "owl", "fox", "flute", "anchor", "mug", "boat", "torch", "hammer"]


@torch.no_grad()
def hsem_geometry(m: PersistentModularCCCRNet, vocab) -> Dict[str, float]:
    emb = m.core.embed.all_embeddings()
    H = []
    for c in CONCEPTS12:
        ids = torch.tensor(vocab.encode(f"User: What is a {c}? Assistant:"))
        st = m.init_state(1, torch.device("cpu"))
        for t in range(len(ids)):
            _, st, _ = m.step(emb[ids[t : t + 1]], st, tok_id=ids[t : t + 1])
        H.append(st["h_sem"][0])
    H = torch.stack(H)
    Hc = H - H.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(Hc)
    p = (sv ** 2) / (sv ** 2).sum()
    eff_rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())
    C = F.normalize(Hc, dim=-1) @ F.normalize(Hc, dim=-1).t()
    C.fill_diagonal_(0.0)
    return {"effective_rank": round(eff_rank, 3), "mean_offdiag_cosine_centred": round(float(C.mean().item()), 4)}


@torch.no_grad()
def concept_token_output_rank(m: PersistentModularCCCRNet, vocab, concepts) -> Dict[str, float]:
    """Rank of the queried concept token in the output distribution at the FIRST answer position."""
    emb = m.core.embed.all_embeddings()
    ranks = []
    for c in concepts:
        ids = torch.tensor(vocab.encode(f"User: What is a {c}? Assistant:"))
        st = m.init_state(1, torch.device("cpu"))
        out = None
        for t in range(len(ids)):
            out, st, _ = m.step(emb[ids[t : t + 1]], st, tok_id=ids[t : t + 1])
        lg = m.core.embed.logits_from_output(out, emb)[0]
        ranks.append(int((lg.argsort(descending=True) == vocab.tok2id[c]).nonzero()[0].item()))
    ranks_t = torch.tensor(ranks, dtype=torch.float32)
    return {"mean_rank": round(float(ranks_t.mean().item()), 1), "median_rank": float(ranks_t.median().item()), "vocab_size": vocab.size}


def binding_accuracy(m, examples, vocab) -> float:
    ok = 0
    for ex in examples:
        gen, _ = m.generate_free_running(vocab.encode(ex.prompt), eos_id=vocab.eos_id, max_new_tokens=24)
        ok += int(ex.meta.get("concept", "") in tokenize_text(vocab.decode(gen)))
    return ok / max(1, len(examples))


def teacher_forced_acc(m, examples, vocab) -> float:
    b = collate_examples(examples, vocab, torch.device("cpu"))
    m.eval()
    with torch.no_grad():
        logits, _ = m.forward_sequence(b.inp_ids)
    valid = b.tgt_ids != -100
    return float((logits.argmax(-1) == b.tgt_ids)[valid].float().mean().item())


def main() -> None:
    vocab = build_glm03_vocab()
    ds = json.loads((ROOT / "manifests" / "glm03_manifest.json").read_text(encoding="utf-8"))["datasets"]
    dev_g2def = [Example(**r) for r in ds["dev_inspect"] if r["task_family"] == "G2_define"]
    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    inc_val = [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"]
    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    f3_val = [Example(**r) for r in f_raw["F3_three_entity_pref_val"]]
    parent_ck = torch.load(ROOT / "checkpoints" / "dev_state_b01.pt", map_location="cpu", weights_only=False)
    locked_inc, locked_f3 = set(parent_ck["locked_inc_uids"]), set(parent_ck["locked_f3_uids"])

    results: Dict[str, Any] = {"registry_id": "GLM-URD06-T02", "arms": {}}
    for arm in ("T02_control", "T02_sep"):
        row: Dict[str, Any] = {}
        for b in (2, 3, 4):
            ck = torch.load(ROOT / "lineages" / arm / "checkpoints" / f"dev_state_b{b:02d}.pt", map_location="cpu", weights_only=False)
            m = PersistentModularCCCRNet(ModularConfig(**ck["mod_cfg"]), vocab)
            m.load_state_dict(ck["model_state_dict"])
            m.eval()
            fr = evaluate_modular_free_running(m, dev_g2def, vocab)
            inc = evaluate_modular_free_running(m, inc_val, vocab, max_new_tokens=18)
            f3 = evaluate_modular_free_running(m, f3_val, vocab, max_new_tokens=18)
            geo = hsem_geometry(m, vocab)
            row[f"boundary_{b}"] = {
                "PRIMARY_free_running_exact_G2_define": fr["exact"],
                "PRIMARY_concept_binding_accuracy_G2_define": round(binding_accuracy(m, dev_g2def, vocab), 4),
                "h_sem_effective_rank_12concepts": geo["effective_rank"],
                "h_sem_mean_offdiag_cosine": geo["mean_offdiag_cosine_centred"],
                "concept_token_output_rank": concept_token_output_rank(m, vocab, CONCEPTS12),
                "teacher_forced_acc_G2_define": round(teacher_forced_acc(m, dev_g2def, vocab), 4),
                "token_f1_G2_define": fr["per_family"]["G2_define"]["f1"],
                "inc_val_paired_retention": round(len(locked_inc & set(inc["correct_uids"])) / max(1, len(locked_inc)), 4),
                "f3_val_paired_retention": round(len(locked_f3 & set(f3["correct_uids"])) / max(1, len(locked_f3)), 4),
            }
        results["arms"][arm] = row

    c, s = results["arms"]["T02_control"], results["arms"]["T02_sep"]
    print(f"{'metric':46s} | {'B02 ctrl':>8s} {'sep':>8s} | {'B03 ctrl':>8s} {'sep':>8s} | {'B04 ctrl':>8s} {'sep':>8s}")
    for key in ("PRIMARY_concept_binding_accuracy_G2_define", "PRIMARY_free_running_exact_G2_define",
                "h_sem_effective_rank_12concepts", "h_sem_mean_offdiag_cosine", "teacher_forced_acc_G2_define",
                "token_f1_G2_define", "inc_val_paired_retention"):
        v = []
        for b in (2, 3, 4):
            v += [c[f"boundary_{b}"][key], s[f"boundary_{b}"][key]]
        print(f"{key:46s} | {v[0]:8.3f} {v[1]:8.3f} | {v[2]:8.3f} {v[3]:8.3f} | {v[4]:8.3f} {v[5]:8.3f}")
    for b in (2, 3, 4):
        print(f"concept-token output rank B0{b}: ctrl={c[f'boundary_{b}']['concept_token_output_rank']} | sep={s[f'boundary_{b}']['concept_token_output_rank']}")

    b4c, b4s = c["boundary_4"], s["boundary_4"]
    binding_up = b4s["PRIMARY_concept_binding_accuracy_G2_define"] > b4c["PRIMARY_concept_binding_accuracy_G2_define"]
    exact_up = b4s["PRIMARY_free_running_exact_G2_define"] > b4c["PRIMARY_free_running_exact_G2_define"]
    rank_up = b4s["h_sem_effective_rank_12concepts"] > b4c["h_sem_effective_rank_12concepts"]
    verdict = "H1_SUPPORTED" if (binding_up and exact_up and rank_up) else "H1_FALSIFIED"
    results["decision"] = {
        "rule": "H1 supported iff T02_sep > T02_control on BOTH binding acc AND free-running exact at boundary 4, AND effective rank higher",
        "verdict": verdict,
        "binding_up": binding_up, "exact_up": exact_up, "rank_up": rank_up,
        "B04": {"control": b4c, "sep": b4s},
    }
    print("\nPRE-REGISTERED DECISION:", verdict, "| binding_up:", binding_up, "| exact_up:", exact_up, "| rank_up:", rank_up)
    (ROOT / "results" / "GLM-URD06-T02_sep_vs_control.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
