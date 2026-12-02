"""Experiment A mechanistic diagnostics: separating information availability from native use.

Measures separately:
  1. Information presence       - temporary linear diagnostic probe on encoder state h(T_prompt)
  2. Computational accessibility - temporary probe on h(t_val) AFTER prefix generation
  3. Correct contextual binding  - counterfactual entity-swap test (free-running)
  4. Native causal utilization   - causal state patching at the answer-value step (free-running)
  5. Complete free-running response accuracy (exact match, prefix match, value match, per-family)
  6. Context-routing causal ablation & subspace overlap geometry
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .benchmarks import Example
from .model import CCCRNet
from .vocab import Vocabulary


def _extract_value_from_pred(pred_text: str, prefix_tokens: str) -> str:
    p = pred_text.strip().lower()
    if p.endswith("."):
        p = p[:-1].strip()
    pref = prefix_tokens.strip().lower()
    if pref and p.startswith(pref):
        return p[len(pref) :].strip()
    parts = p.split()
    return parts[-1] if parts else ""


@torch.no_grad()
def evaluate_free_running(
    model: CCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
    ablate_z: bool = False,
    ablate_mode: Optional[int] = None,
    subspace_ablate_mask: Optional[torch.Tensor] = None,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Independent free-running autoregressive evaluation (zero teacher forcing, zero probes)."""
    model.eval()
    total = len(examples)
    exact_ok = 0
    prefix_ok = 0
    value_ok = 0
    per_fam: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "exact": 0, "prefix": 0, "value": 0})
    correct_uids: List[str] = []
    predictions: List[Dict[str, Any]] = []
    enc_hs: List[torch.Tensor] = []
    val_hs: List[torch.Tensor] = []
    val_labels: List[str] = []
    mode_entropies: List[float] = []
    total_steps = 0

    for ex in examples:
        p_ids = vocab.encode(ex.prompt)
        gen_ids, trace = model.generate_free_running(
            p_ids,
            eos_id=vocab.eos_id,
            max_new_tokens=20,
            ablate_z=ablate_z,
            ablate_mode=ablate_mode,
            subspace_ablate_mask=subspace_ablate_mask,
        )
        total_steps += len(p_ids) + len(gen_ids)
        pred_str = vocab.decode(gen_ids).strip()
        target_str = vocab.decode(vocab.encode(ex.target)).strip()

        is_exact = pred_str == target_str
        pref_norm = vocab.decode(vocab.encode(ex.prefix_tokens)).strip()
        is_prefix = pred_str.startswith(pref_norm) if pref_norm else True
        pred_val = _extract_value_from_pred(pred_str, pref_norm)
        is_val = pred_val == ex.answer_value.strip().lower()

        exact_ok += int(is_exact)
        prefix_ok += int(is_prefix)
        value_ok += int(is_val)
        fam = per_fam[ex.task_family]
        fam["n"] += 1
        fam["exact"] += int(is_exact)
        fam["prefix"] += int(is_prefix)
        fam["value"] += int(is_val)
        if is_exact:
            correct_uids.append(ex.uid)

        enc_hs.append(trace["enc_h"].squeeze(0).cpu())
        pref_len = len(vocab.encode(ex.prefix_tokens))
        gh = trace["gen_hs"]
        val_step = min(pref_len, gh.size(0) - 1)
        val_hs.append(gh[val_step].cpu())
        val_labels.append(ex.answer_value.strip().lower())

        if trace["gen_alphas"] is not None:
            a = trace["gen_alphas"].clamp(min=1e-8)
            ent = float(-(a * a.log()).sum(dim=-1).mean().item())
            mode_entropies.append(ent)

        if return_predictions:
            predictions.append({
                "uid": ex.uid,
                "family": ex.task_family,
                "prompt": ex.prompt,
                "target": target_str,
                "prediction": pred_str,
                "exact": is_exact,
                "prefix_ok": is_prefix,
                "value_ok": is_val,
            })

    fam_summary = {
        k: {
            "n": v["n"],
            "exact": v["exact"] / max(1, v["n"]),
            "prefix": v["prefix"] / max(1, v["n"]),
            "value": v["value"] / max(1, v["n"]),
        }
        for k, v in per_fam.items()
    }

    res: Dict[str, Any] = {
        "n": total,
        "free_running_exact": exact_ok / max(1, total),
        "prefix_accuracy": prefix_ok / max(1, total),
        "value_accuracy": value_ok / max(1, total),
        "per_family": fam_summary,
        "correct_uids": correct_uids,
        "mean_routing_entropy": float(np.mean(mode_entropies)) if mode_entropies else 0.0,
        "inference_token_steps": total_steps,
        "_enc_hs": torch.stack(enc_hs, dim=0) if enc_hs else None,
        "_val_hs": torch.stack(val_hs, dim=0) if val_hs else None,
        "_val_labels": val_labels,
    }
    if return_predictions:
        res["predictions"] = predictions
    return res


def _fit_linear_probe_accuracy(X: torch.Tensor, labels: List[str], train_frac: float = 0.7) -> float:
    """Temporary ridge-regularized linear diagnostic probe (for Experiment A investigation ONLY)."""
    uniq = sorted(set(labels))
    if len(uniq) < 2 or len(labels) < 10:
        return 0.0
    lbl2i = {l: i for i, l in enumerate(uniq)}
    y = torch.tensor([lbl2i[l] for l in labels], dtype=torch.long)

    g = torch.Generator().manual_seed(12345)
    perm = torch.randperm(len(labels), generator=g)
    n_tr = max(2, int(len(labels) * train_frac))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
    if len(te_idx) == 0:
        return 0.0

    X_tr = torch.cat([X[tr_idx].float(), torch.ones(len(tr_idx), 1)], dim=1)
    X_te = torch.cat([X[te_idx].float(), torch.ones(len(te_idx), 1)], dim=1)
    Y_tr = F.one_hot(y[tr_idx], num_classes=len(uniq)).float()

    D = X_tr.size(1)
    A = X_tr.t() @ X_tr + 1.0 * torch.eye(D)
    B = X_tr.t() @ Y_tr
    W = torch.linalg.solve(A, B)
    preds = (X_te @ W).argmax(dim=-1)
    return float((preds == y[te_idx]).float().mean().item())


@torch.no_grad()
def measure_contextual_binding(
    model: CCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
) -> Dict[str, float]:
    """Counterfactual entity-swap binding test on 2-entity ownership & preference items."""
    model.eval()
    tested = 0
    both_correct = 0
    flipped_correctly = 0

    for ex in examples:
        if ex.task_family not in ("ownership", "preference"):
            continue
        m = ex.meta
        if ex.task_family == "ownership":
            c1, c2 = m["c_user"], m["c_other"]
            cf_prompt = ex.prompt.replace(f" {c1} ", " __TMP__ ").replace(f" {c2} ", f" {c1} ").replace(" __TMP__ ", f" {c2} ")
            cf_expected = c2 if m["ask_user"] else c1
        else:
            if m.get("has_update"):
                continue
            p1, p2 = m["p_user"], m["p_other"]
            cf_prompt = ex.prompt.replace(f" {p1}.", " __TMP__.").replace(f" {p2}.", f" {p1}.").replace(" __TMP__.", f" {p2}.")
            cf_expected = p2 if m["ask_user"] else p1

        gen_orig, _ = model.generate_free_running(vocab.encode(ex.prompt), vocab.eos_id, max_new_tokens=16)
        gen_cf, _ = model.generate_free_running(vocab.encode(cf_prompt), vocab.eos_id, max_new_tokens=16)

        pref_norm = vocab.decode(vocab.encode(ex.prefix_tokens)).strip()
        v_orig = _extract_value_from_pred(vocab.decode(gen_orig), pref_norm)
        v_cf = _extract_value_from_pred(vocab.decode(gen_cf), pref_norm)

        tested += 1
        orig_ok = v_orig == ex.answer_value.strip().lower()
        cf_ok = v_cf == cf_expected.strip().lower()
        if orig_ok and cf_ok:
            both_correct += 1
        if v_orig != v_cf and cf_ok:
            flipped_correctly += 1

    return {
        "binding_pairs_tested": tested,
        "contextual_binding_accuracy": both_correct / max(1, tested),
        "counterfactual_flip_rate": flipped_correctly / max(1, tested),
    }


@torch.no_grad()
def measure_native_causal_utilization(
    model: CCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
    max_pairs: int = 40,
) -> Dict[str, float]:
    """Causal activation/state patching at the exact answer-value generation step."""
    model.eval()
    by_prefix: Dict[str, List[Example]] = defaultdict(list)
    for ex in examples:
        if ex.task_family in ("ownership", "correction", "preference", "identity"):
            by_prefix[ex.prefix_tokens].append(ex)

    tested = 0
    causal_flips = 0
    for pref, group in by_prefix.items():
        if len(group) < 2:
            continue
        pref_len = len(vocab.encode(pref))
        pref_norm = vocab.decode(vocab.encode(pref)).strip()
        for i in range(len(group) - 1):
            if tested >= max_pairs:
                break
            ex_a, ex_b = group[i], group[i + 1]
            if ex_a.answer_value == ex_b.answer_value:
                continue
            gen_b, tr_b = model.generate_free_running(vocab.encode(ex_b.prompt), vocab.eos_id, max_new_tokens=16)
            val_b = _extract_value_from_pred(vocab.decode(gen_b), pref_norm)
            if val_b != ex_b.answer_value.strip().lower():
                continue
            donor_idx = max(0, min(pref_len - 1, len(tr_b["gen_states"]) - 1))
            donor_state = tr_b["gen_states"][donor_idx]

            gen_patched, _ = model.generate_free_running(
                vocab.encode(ex_a.prompt),
                vocab.eos_id,
                max_new_tokens=16,
                patch_at_step=(pref_len, donor_state),
            )
            val_patched = _extract_value_from_pred(vocab.decode(gen_patched), pref_norm)
            tested += 1
            if val_patched == ex_b.answer_value.strip().lower():
                causal_flips += 1

    return {
        "causal_patch_pairs": tested,
        "native_causal_utilization": causal_flips / max(1, tested),
    }


def run_experiment_a_diagnostics(
    model: CCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Run complete 5-axis Experiment A evaluation + z-ablation + subspace overlap."""
    ev = evaluate_free_running(model, examples, vocab, return_predictions=return_predictions)

    conv_idx = [i for i, ex in enumerate(examples) if ex.task_family != "math_conv"]
    enc_hs = ev.pop("_enc_hs")
    val_hs = ev.pop("_val_hs")
    val_labels = ev.pop("_val_labels")

    if enc_hs is not None and len(conv_idx) >= 12:
        info_presence = _fit_linear_probe_accuracy(enc_hs[conv_idx], [val_labels[i] for i in conv_idx])
        comp_access = _fit_linear_probe_accuracy(val_hs[conv_idx], [val_labels[i] for i in conv_idx])
    else:
        info_presence = 0.0
        comp_access = 0.0

    binding = measure_contextual_binding(model, examples, vocab)
    causal = measure_native_causal_utilization(model, examples, vocab)

    z_ablate_exact = None
    if not model.is_monolithic:
        ev_ab = evaluate_free_running(model, examples[:60], vocab, ablate_z=True)
        z_ablate_exact = ev_ab["free_running_exact"]

    subspace_overlap = 0.0
    if not model.is_monolithic:
        U = F.normalize(model.mode_U.detach().reshape(model.R, -1), dim=-1, eps=1e-6)
        gram = (U @ U.t()).abs()
        gram.fill_diagonal_(0.0)
        subspace_overlap = float(gram.sum().item() / max(1, model.R * (model.R - 1)))

    ev.update({
        "info_presence_probe": info_presence,
        "comp_accessibility_probe": comp_access,
        "availability_vs_use_gap": info_presence - ev["value_accuracy"],
        "prefix_erasure_gap": info_presence - comp_access,
        "contextual_binding_accuracy": binding["contextual_binding_accuracy"],
        "counterfactual_flip_rate": binding["counterfactual_flip_rate"],
        "native_causal_utilization": causal["native_causal_utilization"],
        "causal_patch_pairs": causal["causal_patch_pairs"],
        "z_ablated_free_running_exact": z_ablate_exact,
        "mode_subspace_overlap": subspace_overlap,
    })
    return ev
