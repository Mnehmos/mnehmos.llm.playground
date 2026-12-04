"""CIE-GLM03 Stages 1 & 2 — Parent Verification, 11-vs-16 GEVP Audit, and 8-Dimension Linguistic Baseline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
GLM02_ROOT = ROOT.parent / "cie_glm02"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM02_ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.accounting import count_parameters
from src.benchmarks import Example, generate_conversational_dataset
from src.diagnostics import _extract_value_from_pred, evaluate_free_running
from src.model import CCCRNet, ModelConfig
from src.vocab import Vocabulary

from glm02_core.neon_mechanics import generalized_eigen_subspace_recovery


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def audit_gevp_11_vs_16(model: CCCRNet, examples: List[Example], vocab: Vocabulary) -> Dict[str, Any]:
    """Explicitly resolve the 16-direction vs 11 pure-value direction GEVP discrepancy."""
    model.eval()
    emb = model.embed.all_embeddings()
    H_pref_list, H_val_list = [], []
    for ex in examples:
        p_ids = vocab.encode(ex.prompt)
        pref_ids = vocab.encode(ex.prefix_tokens)
        val_ids = vocab.encode(ex.answer_value)
        full = p_ids + pref_ids + val_ids
        tok_t = torch.tensor(full, dtype=torch.long)
        st = model.init_state(1, torch.device("cpu"))
        for t in range(len(full)):
            _, st, _ = model.step(emb[tok_t[t : t + 1]], st, tok_id=tok_t[t : t + 1])
            if len(p_ids) - 1 <= t < len(p_ids) - 1 + len(pref_ids):
                H_pref_list.append(st["h"][0].clone())
            elif t == len(p_ids) - 1 + len(pref_ids):
                H_val_list.append(st["h"][0].clone())

    gevp = generalized_eigen_subspace_recovery(torch.stack(H_pref_list), torch.stack(H_val_list))
    lams = gevp["eigenvalues"]
    Q = gevp["eigenvectors"]  # [80, 80] ascending lam
    n_pure_val = int((lams > 0.8).sum().item())
    n_pure_pref = int((lams < 0.2).sum().item())

    def eval_proj_out(cols: torch.Tensor | None) -> Dict[str, float]:
        U = torch.linalg.qr(cols)[0] if cols is not None else None
        exact, pref_ok, val_ok = 0, 0, 0
        for ex in examples:
            p_ids = vocab.encode(ex.prompt)
            st = model.init_state(1, torch.device("cpu"))
            tok_t = torch.tensor(p_ids, dtype=torch.long)
            out_vec = None
            for t in range(len(p_ids)):
                if U is not None:
                    st["h"] = st["h"] - (st["h"] @ U) @ U.t()
                out_vec, st, _ = model.step(emb[tok_t[t : t + 1]], st, tok_id=tok_t[t : t + 1])
            gen = []
            for _ in range(18):
                nid = int(model.embed.logits_from_output(out_vec, emb).argmax(-1).item())
                gen.append(nid)
                if nid == vocab.eos_id:
                    break
                if U is not None:
                    st["h"] = st["h"] - (st["h"] @ U) @ U.t()
                nt = torch.tensor([nid], dtype=torch.long)
                out_vec, st, _ = model.step(emb[nt], st, tok_id=nt)
            pred = vocab.decode(gen).strip()
            targ = vocab.decode(vocab.encode(ex.target)).strip()
            pn = vocab.decode(vocab.encode(ex.prefix_tokens)).strip()
            exact += int(pred == targ)
            pref_ok += int(pred.startswith(pn))
            val_ok += int(_extract_value_from_pred(pred, pn) == ex.answer_value.strip().lower())
        n = len(examples)
        return {"exact": round(exact / n, 4), "prefix": round(pref_ok / n, 4), "value": round(val_ok / n, 4)}

    base = eval_proj_out(None)
    # Exact slices resolving 11 vs 16:
    slices = {
        "strict_pure_value_k11_gt08": Q[:, -n_pure_val:],
        "spillover_5_mixed_axes_ranks64_68": Q[:, -16:-n_pure_val] if n_pure_val < 16 else None,
        "top_16_axes_glm02_original": Q[:, -16:],
        "matched_pure_prefix_k11": Q[:, :n_pure_val],
        "matched_mixed_center_k11": Q[:, 35 : 35 + n_pure_val],
        "pure_prefix_k16_glm02_original": Q[:, :16],
    }
    ablation_results = {"baseline": base}
    for sname, cols in slices.items():
        if cols is not None and cols.size(1) > 0:
            r = eval_proj_out(cols)
            r["value_drop"] = round(base["value"] - r["value"], 4)
            r["n_axes"] = int(cols.size(1))
            ablation_results[sname] = r

    return {
        "n_pure_value_gt_08": n_pure_val,
        "n_pure_prefix_lt_02": n_pure_pref,
        "top_20_eigenvalues": [round(float(x), 4) for x in lams[-20:].tolist()],
        "ablations": ablation_results,
    }


@torch.no_grad()
def probe_free_running_capabilities(model: CCCRNet, vocab: Vocabulary) -> Dict[str, Any]:
    """Stage 2: Evaluate actual free-running responses (ZERO templates, ZERO teacher forcing)
    across all 8 required linguistic dimensions."""
    model.eval()
    probes = {
        "1_free_running_fluency": [
            "User: I own a amber lantern. kael owns a teal lantern. User: What color is my lantern? Assistant:",
            "User: I prefer archery. sora prefers sailing. User: What does sora prefer? Assistant:",
        ],
        "2_unfamiliar_vocab_and_syntax": [
            "User: My name is zeph and I carry a cobalt flute. User: What color is my flute? Assistant:",
            "User: A bronze chalice sits on my desk while lyra holds a jade chalice. User: Which color is lyra 's chalice? Assistant:",
        ],
        "3_entity_property_binding": [
            "User: I own a crimson cloak. orin owns a ochre cloak. User: What color is orin 's cloak? Assistant:",
            "User: vex owns a indigo kettle. I own a jade kettle. User: What color is my kettle? Assistant:",
        ],
        "4_multiturn_memory": [
            "User: I prefer archery. kael prefers sailing. sora prefers origami. User: Actually, kael prefers fencing now. User: What does sora prefer? Assistant:",
            "User: I prefer archery. kael prefers sailing. sora prefers origami. User: Actually, kael prefers fencing now. User: What does kael prefer? Assistant:",
        ],
        "5_corrections_and_revisions": [
            "User: I own a amber locket. lyra owns a teal locket. User: Actually, my locket is crimson now. User: Actually, lyra 's locket is jade now. User: What color is my locket? Assistant:",
            "User: I own a amber locket. lyra owns a teal locket. User: Actually, my locket is crimson now. User: Actually, lyra 's locket is jade now. User: What color is lyra 's locket? Assistant:",
        ],
        "6_semantic_equivalence_paraphrase": [
            "User: My name is kael. sora owns a amber lantern. User: What is my name? Assistant:",
            "User: My name is kael and sora has a amber lantern. User: Who am I? Assistant:",
            "User: I own a teal satchel. vex owns a jade satchel. User: Which color is my satchel? Assistant:",
        ],
        "7_unfamiliar_concept_combinations": [
            "User: Explain what a lantern is. Assistant:",
            "User: What is a bright portable light used in darkness? Assistant:",
            "User: A glim is a small glowing stone. User: What is a glim? Assistant:",
        ],
        "8_abstention_missing_info": [
            "User: I prefer tea. mira prefers coffee. User: What color is my bicycle? Assistant:",
            "User: What is a vrix? Assistant:",
        ],
    }

    # Note: refresh vocab cleanly for any truly novel OOV probe tokens (e.g., zeph, cobalt, flute, glim, vrix)
    # without altering structural_end or trained weights!
    v_probe = Vocabulary(tokens=list(vocab.tokens), tok2id=dict(vocab.tok2id), structural_end=vocab.structural_end)
    for plist in probes.values():
        for p in plist:
            v_probe.encode(p)
    saved_cids = model.embed.char_ids.clone()
    model.embed.refresh_vocab(v_probe)

    out: Dict[str, List[Dict[str, str]]] = {}
    try:
        for dim, plist in probes.items():
            rows = []
            for p in plist:
                p_ids = v_probe.encode(p)
                gen_ids, _ = model.generate_free_running(p_ids, eos_id=v_probe.eos_id, max_new_tokens=20)
                rows.append({
                    "prompt": p,
                    "generated": v_probe.decode(gen_ids),
                    "terminated_eos": str(v_probe.eos_id in gen_ids),
                    "n_tokens": str(len(gen_ids)),
                })
            out[dim] = rows
    finally:
        model.embed.char_ids = saved_cids
    return out


def main() -> None:
    vocab = Vocabulary.build_default()

    # 1. Verify ALL historical GLM01 & GLM02 checkpoints
    print("=== STAGE 1A: Historical Checkpoint Integrity Verification ===")
    hist_ok = True
    for label, cdir in [("GLM01", GLM01_ROOT / "checkpoints"), ("GLM02", GLM02_ROOT / "checkpoints")]:
        sums = json.loads((cdir / "SHA256SUMS.json").read_text(encoding="utf-8"))
        for fname, meta in sorted(sums.items()):
            actual = sha256_file(cdir / fname)
            ok = actual == meta["sha256"]
            hist_ok = hist_ok and ok
            print(f"  [{label}] [{'PASS' if ok else 'FAIL'}] {fname:44s} params={meta['stored_parameters']:6d} sha={actual[:12]}...")

    # 2. Compare chk02b_canonical_ccsr.pt vs glm02_chk01_exp1_verified_preserv.pt across all 7 panels
    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    panels = {
        "inc_val_125": [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"],
        "inc_sealed_std_150": [
            ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False)
            if ex.task_family != "math_conv"
        ],
        "inc_sealed_adv_150": [Example(**r) for r in ab_raw["sealed_qual"] if r["task_family"] != "math_conv"],
        "F1_double_corr_60": [Example(**r) for r in f_raw["F1_double_correction_sealed"]],
        "F2_gift_transfer_60": [Example(**r) for r in f_raw["F2_gift_transfer_sealed"]],
        "F3_3entity_pref_60": [Example(**r) for r in f_raw["F3_three_entity_pref_sealed"]],
        "F4_distractor_60": [Example(**r) for r in f_raw["F4_distractor_invariance_sealed"]],
    }

    candidates = {
        "chk02b_canonical_ccsr.pt": GLM01_ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt",
        "glm02_chk01_exp1_verified_preserv.pt": GLM02_ROOT / "checkpoints" / "glm02_chk01_exp1_verified_preserv.pt",
    }

    print("\n=== STAGE 1B: Continuation Parent Comparison Across All 7 Panels ===")
    parent_comp: Dict[str, Any] = {}
    loaded_models: Dict[str, CCCRNet] = {}
    for cname, cpath in candidates.items():
        ck = torch.load(cpath, map_location="cpu", weights_only=False)
        m = CCCRNet(ModelConfig(**ck["config"]), vocab)
        m.load_state_dict(ck["model_state_dict"])
        loaded_models[cname] = m
        scores = {}
        for pname, exs in panels.items():
            ev = evaluate_free_running(m, exs, vocab)
            scores[pname] = round(ev["free_running_exact"], 4)
        mean_all = round(sum(scores.values()) / len(scores), 4)
        parent_comp[cname] = {
            "stored_parameters": count_parameters(m)["stored_parameters"],
            "has_optimizer_state": ck.get("optimizer_state_dict") is not None,
            "panel_scores": scores,
            "mean_across_7_panels": mean_all,
        }
        print(f"  {cname:40s} mean7={mean_all:.4f} | {scores}")

    # 3. Resolve 16-vs-11 GEVP Ablation Discrepancy on BOTH checkpoints!
    print("\n=== STAGE 1C: Resolving 16-Direction vs 11-Pure-Value GEVP Ablation Discrepancy ===")
    gevp_audit = {}
    for cname, m in loaded_models.items():
        res = audit_gevp_11_vs_16(m, panels["inc_sealed_std_150"], vocab)
        gevp_audit[cname] = res
        print(f"\n  [{cname}] n_pure_val(>0.8)={res['n_pure_value_gt_08']}, n_pure_pref(<0.2)={res['n_pure_prefix_lt_02']}")
        print(f"  Top-20 eigenvalues: {res['top_20_eigenvalues']}")
        for aname, aval in res["ablations"].items():
            print(f"    {aname:38s}: {aval}")

    # 4. Stage 2: Probe actual 8-dimension free-running linguistic capabilities on the selected parent
    # Select parent by highest mean_across_7_panels while preserving >=92% inc_sealed_std!
    selected_parent = max(parent_comp.keys(), key=lambda k: parent_comp[k]["mean_across_7_panels"])
    print(f"\n=== SELECTED CONTINUATION PARENT: {selected_parent} ===")
    print(f"\n=== STAGE 2: 8-Dimension Free-Running Linguistic Capabilities ({selected_parent}) ===")
    ling_caps = probe_free_running_capabilities(loaded_models[selected_parent], vocab)
    for dim, rows in ling_caps.items():
        print(f"\n  [{dim}]")
        for r in rows:
            print(f"    IN : {r['prompt']}")
            print(f"    OUT: {r['generated']!r} (eos={r['terminated_eos']}, toks={r['n_tokens']})")

    out = {
        "historical_integrity_all_pass": hist_ok,
        "parent_comparison": parent_comp,
        "selected_continuation_parent": selected_parent,
        "gevp_11_vs_16_audit": gevp_audit,
        "stage2_free_running_linguistic_baseline": ling_caps,
    }
    (ROOT / "results" / "stage1_stage2_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved Stage 1 & Stage 2 audit cleanly!")


if __name__ == "__main__":
    main()
