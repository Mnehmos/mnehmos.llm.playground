"""Active 25-Update Supervised Development Driver for CIE-GLM03 (Parallel Semantic Modularity).

Executes EXACTLY ONE 25-update developmental step from a specified parent state, then STOPS
so GLM 5.4 inspects actual generated responses, g_sem gate separation, gradient cosines,
AdamW anisotropy, incumbent paired retention, and per-family G1-G6 dev scores before deciding
the next developmental step.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
GLM02_ROOT = ROOT.parent / "cie_glm02"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM02_ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.accounting import count_parameters, get_rng_state, seed_everything, set_rng_state, sha256_file
from src.benchmarks import Example
from src.train_utils import collate_examples, compute_phased_losses, sample_minibatch
from src.vocab import Vocabulary, tokenize_text

from glm02_core.neon_mechanics import (
    apply_flat_displacement,
    commit_adamw_state,
    extract_adamw_diag_preconditioner_and_momentum,
    flatten_tensors,
    metric_pcgrad_project,
    propose_adamw_displacement,
    total_displacement_safe_project,
    trainable_params,
)
from glm03_core.modular_net import ModularConfig, PersistentModularCCCRNet
from glm03_core.ontology import build_glm03_vocab, compute_anlu_token_types


def token_f1(pred: str, targ: str) -> float:
    pt = tokenize_text(pred)
    tt = tokenize_text(targ)
    if not pt and not tt:
        return 1.0
    if not pt or not tt:
        return 0.0
    pc, tc = Counter(pt), Counter(tt)
    inter = sum((pc & tc).values())
    if inter == 0:
        return 0.0
    p, r = inter / len(pt), inter / len(tt)
    return 2 * p * r / (p + r)


@torch.no_grad()
def evaluate_modular_free_running(
    model: PersistentModularCCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
    max_new_tokens: int = 24,
    ablate_m1: bool = False,
    ablate_m2: bool = False,
) -> Dict[str, Any]:
    model.eval()
    per_fam: Dict[str, Dict[str, float]] = defaultdict(lambda: {"n": 0, "exact": 0, "f1": 0.0, "eos": 0})
    exact_tot, f1_tot, eos_tot = 0, 0.0, 0
    g_sems, correct_uids = [], []
    samples: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    for ex in examples:
        p_ids = vocab.encode(ex.prompt)
        gen_ids, tr = model.generate_free_running(
            p_ids, eos_id=vocab.eos_id, max_new_tokens=max_new_tokens,
            ablate_m1=ablate_m1, ablate_m2=ablate_m2,
        )
        pred = vocab.decode(gen_ids).strip()
        targ = vocab.decode(vocab.encode(ex.target)).strip()
        is_ex = pred == targ
        f1 = token_f1(pred, targ)
        has_eos = vocab.eos_id in gen_ids
        exact_tot += int(is_ex)
        f1_tot += f1
        eos_tot += int(has_eos)
        g_sems.append(tr["mean_gen_g_sem"])
        if is_ex:
            correct_uids.append(ex.uid)
        fam = per_fam[ex.task_family]
        fam["n"] += 1
        fam["exact"] += int(is_ex)
        fam["f1"] += f1
        fam["eos"] += int(has_eos)
        if len(samples[ex.task_family]) < 2:
            samples[ex.task_family].append({"prompt": ex.prompt, "target": targ, "pred": pred, "exact": str(is_ex), "f1": f"{f1:.2f}"})

    n = max(1, len(examples))
    return {
        "n": len(examples),
        "exact": round(exact_tot / n, 4),
        "token_f1": round(f1_tot / n, 4),
        "eos_rate": round(eos_tot / n, 4),
        "mean_gen_g_sem": round(float(np.mean(g_sems)) if g_sems else 0.0, 4),
        "per_family": {
            k: {"n": int(v["n"]), "exact": round(v["exact"] / max(1, v["n"]), 4), "f1": round(v["f1"] / max(1, v["n"]), 4)}
            for k, v in sorted(per_fam.items())
        },
        "correct_uids": correct_uids,
        "samples": dict(samples),
    }


def compute_modular_grad(
    model: PersistentModularCCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
    device: torch.device,
    anlu_aux_weight: float = 0.0,
    sep_weight: float = 0.0,
    sep_margin: float = 0.5,
) -> Tuple[float, torch.Tensor, float]:
    batch = collate_examples(examples, vocab, device)
    params = trainable_params(model)
    model.train()
    model.zero_grad(set_to_none=True)
    use_anlu = anlu_aux_weight > 0.0 and model.m1_anlu_head is not None
    logits, aux = model.forward_sequence(batch.inp_ids, return_anlu_logits=use_anlu)
    ce_loss, _, _ = compute_phased_losses(logits, batch, value_weight=1.2)
    loss = ce_loss
    anlu_val = 0.0
    if use_anlu and "anlu_logits" in aux:
        B, T = batch.inp_ids.shape
        t_types = torch.full((B, T), -100, dtype=torch.long, device=device)
        for i in range(B):
            ids_i = batch.inp_ids[i].tolist()
            types_i = compute_anlu_token_types([vocab.tokens[idx] for idx in ids_i])
            for j, tid in enumerate(ids_i):
                if tid != vocab.pad_id:
                    t_types[i, j] = types_i[j]
        a_loss = F.cross_entropy(aux["anlu_logits"].reshape(-1, 8), t_types.reshape(-1), ignore_index=-100)
        loss = loss + anlu_aux_weight * a_loss
        anlu_val = float(a_loss.item())

    if sep_weight > 0.0 and "h_sem_seq" in aux:
        # GLM-URD06-T02: concept-code separation. Take h_sem at each row's LAST REAL token.
        h_seq = aux["h_sem_seq"]                      # [B, T, d_sem]
        real = batch.inp_ids != vocab.pad_id
        lengths = real.sum(dim=1)                     # [B]
        last = (lengths - 1).clamp(min=0)
        h_last = h_seq[torch.arange(h_seq.size(0), device=device), last]
        # Stable integer id per distinct concept word (-1 when the item is not about one concept).
        seen: Dict[str, int] = {}
        cids: List[int] = []
        for ex in examples:
            w = ex.meta.get("concept") or ex.meta.get("nonce") or ex.meta.get("word")
            if w is None:
                cids.append(-1)
            else:
                cids.append(seen.setdefault(w, len(seen)))
        s_loss = model.concept_separation_loss(h_last, cids, margin=sep_margin)
        loss = loss + sep_weight * s_loss

    grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
    flat = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1) for p, g in zip(params, grads)])
    return float(ce_loss.item()), flat, anlu_val


def filter_curriculum(train_all: List[Example], stage: str) -> List[Example]:
    if stage == "A_dictionary":
        return [ex for ex in train_all if ex.task_family.startswith("G2_")]
    if stage == "B_dict_plus_lex":
        out = [ex for ex in train_all if ex.task_family.startswith(("G2_", "G3_"))]
        # Balance G3_synonym / G3_antonym / G3_polysemy against G2
        for ex in train_all:
            if ex.task_family in ("G3_synonym", "G3_antonym"):
                out.extend([ex, ex])
        return out
    if stage == "C_full_ontology":
        out = list(train_all)
        for ex in train_all:
            if ex.task_family in ("G2_define", "G2_paraphrase", "G2_props", "G3_synonym", "G3_antonym", "G3_polysemy", "G5_abstain_unk", "G5_abstain_missing"):
                out.extend([ex, ex])
        return out
    if stage == "D_balanced_polish":
        out = list(train_all)
        for ex in train_all:
            if not ex.task_family.startswith("G4_"):
                out.extend([ex, ex, ex])
        return out
    raise ValueError(f"Unknown curriculum stage: {stage}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundary", type=int, required=True)
    ap.add_argument("--from-boundary", type=int, default=None, help="Parent boundary index (default: boundary - 1)")
    ap.add_argument("--updates", type=int, default=25)
    ap.add_argument("--curriculum", type=str, default="A_dictionary")
    ap.add_argument("--lr", type=float, default=6.0e-3)
    ap.add_argument("--replay-frac", type=float, default=0.25)
    ap.add_argument("--protect", action="store_true")
    ap.add_argument("--anlu-aux", type=float, default=0.20)
    ap.add_argument("--insert-semantic-modules", action="store_true")
    ap.add_argument("--no-feedback", action="store_true", help="Insert M2 WITHOUT autoregressive feedback (matched control, hidden=40)")
    ap.add_argument("--factorized", action="store_true", help="Factorized concept/sequence readout (GLM-URD06-T01 intervention, hidden=43)")
    ap.add_argument("--sep-weight", type=float, default=0.0, help="GLM-URD06-T02 concept-separation regularizer weight")
    ap.add_argument("--sep-margin", type=float, default=0.5)
    ap.add_argument("--lineage", type=str, default="main", help="Lineage name; isolates checkpoints/results per arm (e.g. T01_fused, T01_factorized)")
    ap.add_argument("--train-modules-only", action="store_true")
    ap.add_argument("--rollback-floor", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=3000)
    args = ap.parse_args()

    vocab = build_glm03_vocab()
    device = torch.device("cpu")
    manifest = json.loads((ROOT / "manifests" / "glm03_manifest.json").read_text(encoding="utf-8"))["datasets"]
    train_all = [Example(**r) for r in manifest["train"]]
    dev_all = [Example(**r) for r in manifest["dev_inspect"]]

    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    inc_train = [Example(**r) for r in ab_raw["train"] if r["task_family"] != "math_conv"]
    inc_val = [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"]
    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    f3_train = [Example(**r) for r in f_raw["F3_three_entity_pref_train"]]
    f3_val = [Example(**r) for r in f_raw["F3_three_entity_pref_val"]]
    inc_replay_pool = inc_train + f3_train

    prev_b = args.from_boundary if args.from_boundary is not None else args.boundary - 1
    # Lineage isolation (GLM-URD06-T01): each arm reads the SHARED clean parent (b01) but writes its
    # own checkpoints/results, so arms never read each other's trained weights.
    lin_dir = ROOT / "lineages" / args.lineage
    lin_ckpt = lin_dir / "checkpoints"
    lin_ckpt.mkdir(parents=True, exist_ok=True)
    if prev_b <= 1:
        state_path = ROOT / "checkpoints" / "dev_state_b01.pt"   # shared clean 78k parent
    else:
        state_path = lin_ckpt / f"dev_state_b{prev_b:02d}.pt"
    ck = torch.load(state_path, map_location="cpu", weights_only=False)

    # Support upgrading cleanly from Boundary 1 (unchanged 78k core) to parallel semantic modules.
    # Ignore stale keys from the retired additive-adapter design in early dev states.
    old_cfg = {k: v for k, v in ck["mod_cfg"].items() if k in ModularConfig.__dataclass_fields__}
    mcfg = ModularConfig(
        core_cfg=old_cfg["core_cfg"],
        has_m1_semantic_cell=old_cfg.get("has_m1_semantic_cell", False),
        d_sem=old_cfg.get("d_sem", 40),
        has_m1_anlu_aux_head=old_cfg.get("has_m1_anlu_aux_head", False),
        has_m2_semantic_readout=old_cfg.get("has_m2_semantic_readout", False),
        m2_hidden=old_cfg.get("m2_hidden", 36),
        m2_autoregressive_feedback=old_cfg.get("m2_autoregressive_feedback", True),
        m2_factorized=old_cfg.get("m2_factorized", False),
    )
    model = PersistentModularCCCRNet(mcfg, vocab).to(device)
    model.load_state_dict(ck["model_state_dict"])
    locked_inc_uids = ck["locked_inc_uids"]
    locked_f3_uids = ck["locked_f3_uids"]
    cum_cost = dict(ck["cum_cost"])
    set_rng_state(ck["rng_state"])

    insertion_events: List[Dict[str, Any]] = []
    if args.insert_semantic_modules:
        inc_b = collate_examples(inc_val[:64], vocab, device)
        model.eval()
        with torch.no_grad():
            log_before, _ = model.forward_sequence(inc_b.inp_ids)
        added = model.insert_semantic_modules(
            d_sem=40,
            m2_hidden=(43 if args.factorized else (40 if args.no_feedback else 36)),
            with_anlu_head=True,
            autoregressive_feedback=not args.no_feedback,
            factorized=args.factorized,
        )
        with torch.no_grad():
            log_after, _ = model.forward_sequence(inc_b.inp_ids)
        max_pert = float((log_after - log_before).abs().max().item())
        insertion_events.append({
            "modules_added": added,
            "autoregressive_feedback": not args.no_feedback,
            "factorized": args.factorized,
            "total_added_params": sum(added.values()),
            "step0_max_logit_perturbation": max_pert,
            "new_total_stored_params": count_parameters(model)["stored_parameters"],
        })
        print(f"INSERTED PARALLEL SEMANTIC MODULES: {insertion_events[0]}", flush=True)

    # Set trainability
    if args.train_modules_only:
        for n, p in model.named_parameters():
            p.requires_grad_(not n.startswith("core."))
    else:
        for n, p in model.named_parameters():
            p.requires_grad_(not any(k in n for k in ("char_emb", "pos_mod", "char_proj")))

    params = trainable_params(model)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    if not insertion_events and ck.get("optimizer_state_dict") is not None:
        try:
            opt.load_state_dict(ck["optimizer_state_dict"])
            for pg in opt.param_groups:
                pg["lr"] = args.lr
        except Exception:
            pass
    anchor_flat = flatten_tensors(params).clone()

    t0 = time.perf_counter()
    cur_pool = filter_curriculum(train_all, args.curriculum)
    rng = random.Random(args.seed + args.boundary * 97)
    inc_locked_ex = inc_val[:64]

    safe_msd = copy.deepcopy(model.state_dict())
    safe_osd = copy.deepcopy(opt.state_dict())
    safe_rng = get_rng_state()
    losses, anlu_losses, cos_new_old_list = [], [], []
    step_rollbacks = 0

    for _u in range(1, args.updates + 1):
        n_rep = int(round(32 * args.replay_frac))
        n_new = 32 - n_rep
        mb_new = sample_minibatch(cur_pool, n_new, rng)
        mb_rep = sample_minibatch(inc_replay_pool, n_rep, rng) if n_rep > 0 else []

        ce_loss, g_mix, a_loss = compute_modular_grad(
            model, mb_new + mb_rep, vocab, device, anlu_aux_weight=args.anlu_aux,
            sep_weight=args.sep_weight, sep_margin=args.sep_margin,
        )
        losses.append(ce_loss)
        anlu_losses.append(a_loss)
        cum_cost["total_updates"] += 1

        if args.protect:
            _, g_old, _ = compute_modular_grad(model, inc_locked_ex, vocab, device, anlu_aux_weight=0.0)
            cum_cost["inc_grad_calls"] += 1
            cos_no = float(torch.dot(g_mix, g_old).item() / (g_mix.norm().item() * g_old.norm().item() + 1e-12))
            cos_new_old_list.append(cos_no)
            m_inv, _, _ = extract_adamw_diag_preconditioner_and_momentum(opt, params)
            g_proj = metric_pcgrad_project(g_mix, g_old, m_inv)
            u_cand, st_info = propose_adamw_displacement(opt, params, g_proj, anchor_params=anchor_flat)
            delta = total_displacement_safe_project(u_cand, g_old, slack=0.0)
            commit_adamw_state(opt, st_info["next_states"], project_momentum_against=g_old)
            apply_flat_displacement(params, delta)
        else:
            u_cand, st_info = propose_adamw_displacement(opt, params, g_mix, anchor_params=None)
            commit_adamw_state(opt, st_info["next_states"])
            apply_flat_displacement(params, u_cand)

    inc_ev = evaluate_modular_free_running(model, inc_val, vocab, max_new_tokens=18)
    f3_ev = evaluate_modular_free_running(model, f3_val, vocab, max_new_tokens=18)
    cum_cost["ver_passes"] += 2
    inc_paired_ret = len(set(locked_inc_uids) & set(inc_ev["correct_uids"])) / max(1, len(locked_inc_uids))
    f3_paired_ret = len(set(locked_f3_uids) & set(f3_ev["correct_uids"])) / max(1, len(locked_f3_uids))

    if args.protect and inc_paired_ret < args.rollback_floor:
        model.load_state_dict(safe_msd)
        opt.load_state_dict(safe_osd)
        set_rng_state(safe_rng)
        step_rollbacks += 1
        cum_cost["rollbacks"] += 1
        inc_ev = evaluate_modular_free_running(model, inc_val, vocab, max_new_tokens=18)
        inc_paired_ret = len(set(locked_inc_uids) & set(inc_ev["correct_uids"])) / max(1, len(locked_inc_uids))
        print(f"  [ROLLBACK TRIGGERED] inc_paired_ret < {args.rollback_floor:.2f}; restored {inc_paired_ret:.3f}", flush=True)

    dev_ev = evaluate_modular_free_running(model, dev_all, vocab, max_new_tokens=24)
    m_inv_now, _, _ = extract_adamw_diag_preconditioner_and_momentum(opt, params)
    aniso = float(m_inv_now.max().item() / max(float(m_inv_now.median().item()), 1e-8))
    cum_cost["wall_sec"] = round(cum_cost["wall_sec"] + (time.perf_counter() - t0), 2)

    out_state = lin_ckpt / f"dev_state_b{args.boundary:02d}.pt"
    torch.save(
        {
            "boundary": args.boundary,
            "parent_boundary": prev_b,
            "mod_cfg": model.mod_cfg.__dict__,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "rng_state": get_rng_state(),
            "locked_inc_uids": locked_inc_uids,
            "locked_f3_uids": locked_f3_uids,
            "cum_cost": cum_cost,
            "param_accounting": count_parameters(model),
        },
        out_state,
    )

    dossier = {
        "boundary": args.boundary,
        "parent_boundary": prev_b,
        "total_updates": cum_cost["total_updates"],
        "curriculum": args.curriculum,
        "lr": args.lr,
        "replay_frac": args.replay_frac,
        "protect": args.protect,
        "train_modules_only": args.train_modules_only,
        "anlu_aux": args.anlu_aux,
        "sep_weight": args.sep_weight,
        "sep_margin": args.sep_margin,
        "insertion_events": insertion_events,
        "stored_parameters": count_parameters(model)["stored_parameters"],
        "trainable_parameters": sum(p.numel() for p in params),
        "mean_ce_loss": round(float(np.mean(losses)), 4),
        "final_ce_loss": round(losses[-1], 4),
        "mean_anlu_loss": round(float(np.mean(anlu_losses)), 4),
        "mean_cos_new_old": round(float(np.mean(cos_new_old_list)), 4) if cos_new_old_list else None,
        "adamw_anisotropy_max_med": round(aniso, 2),
        "inc_val_exact": inc_ev["exact"],
        "inc_val_paired_retention": round(inc_paired_ret, 4),
        "inc_val_g_sem": inc_ev["mean_gen_g_sem"],
        "f3_val_exact": f3_ev["exact"],
        "f3_val_paired_retention": round(f3_paired_ret, 4),
        "dev_concept_exact": dev_ev["exact"],
        "dev_concept_f1": dev_ev["token_f1"],
        "dev_concept_eos": dev_ev["eos_rate"],
        "dev_concept_g_sem": dev_ev["mean_gen_g_sem"],
        "dev_per_family": dev_ev["per_family"],
        "step_rollbacks": step_rollbacks,
        "cum_cost": cum_cost,
        "sample_generations": dev_ev["samples"],
        "state_sha256": sha256_file(out_state),
    }

    log_path = lin_dir / "supervision_boundaries.json"
    logs = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    logs = [x for x in logs if x["boundary"] != args.boundary]
    logs.append(dossier)
    log_path.write_text(json.dumps(logs, indent=2), encoding="utf-8")

    print(f"\n================ ACTIVE SUPERVISION BOUNDARY {args.boundary:02d} (from B{prev_b:02d}, Updates={cum_cost['total_updates']}, Params={dossier['stored_parameters']}) ================")
    print(f"  Loss={dossier['final_ce_loss']:.3f} (ANLU={dossier['mean_anlu_loss']:.3f}) | Aniso={aniso:.1f}x | cos(new,old)={dossier['mean_cos_new_old']}")
    print(f"  INCUMBENT: inc_val={inc_ev['exact']:.3f} (paired_ret={inc_paired_ret:.3f}, g_sem={inc_ev['mean_gen_g_sem']:.3f}) | F3_val={f3_ev['exact']:.3f} (ret={f3_paired_ret:.3f})")
    print(f"  CONCEPT DEV: exact={dev_ev['exact']:.3f} | F1={dev_ev['token_f1']:.3f} | EOS={dev_ev['eos_rate']:.3f} | g_sem={dev_ev['mean_gen_g_sem']:.3f}")
    print(f"  PER-FAMILY: {json.dumps(dev_ev['per_family'])}")
    print("  SAMPLE ACTUAL GENERATED RESPONSES:")
    for fam in ["G2_define", "G3_synonym", "G3_polysemy", "G4_compare", "G4_shared", "G5_abstain_unk", "G6_novel_def"]:
        if fam in dev_ev["samples"]:
            s = dev_ev["samples"][fam][0]
            print(f"    [{fam:14s}] IN : {s['prompt']}")
            print(f"    {'':16s} TARG: {s['target']}")
            print(f"    {'':16s} PRED: {s['pred']!r} (exact={s['exact']}, F1={s['f1']})")


if __name__ == "__main__":
    main()
