"""CIE-GLM02 Experiment 2 — Computational Accessibility & Generalized Eigen-Subspace Diagnostics.

Operationalizes NEON's Lean 4 Problem 1 & Problem 3 theorems on our real persistent checkpoints:
  - chk01_baseline_conventional.pt  (monolithic baseline)
  - chk02_canonical_ccsr.pt         (Phase 1: norm collapse + slot symmetry collapse)
  - chk02b_canonical_ccsr.pt        (Phase 2c canonical: 0.967 sealed_std, 0.693 sealed_adv)

Implements:
  1. linear_pathway_accessibility_exact : exact counterfactual logit-contrast shift vs linear pathway
  2. simultaneous_pairwise_utilization_iff : decomposes failures into baseline bias b_base vs swing Delta_mu
  3. layernorm_prefix_flooding_exact : tracks contrast survival ratio across prefix generation steps
  4. 5-cause mechanistic failure taxonomy (Missing info, Transport/Flooding, Output Nullspace,
     Nuisance Competition, Incorrect Routing) validated with counterfactual state/workspace patching
  5. generalized_eigen_subspace_recovery : solves Sigma_V q = lam (Sigma_P + Sigma_V) q and performs
     CAUSAL directional ablation along pure-prefix (lam->0) vs pure-value (lam->1) eigenvectors!
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.benchmarks import Example, generate_conversational_dataset
from src.diagnostics import _extract_value_from_pred, evaluate_free_running
from src.model import CCCRNet, ModelConfig
from src.vocab import SEALED_COLORS, SEALED_NAMES, SEALED_PREFS, Vocabulary

from glm02_core.neon_mechanics import generalized_eigen_subspace_recovery


def build_counterfactual_pair(ex: Example) -> Tuple[str, str]:
    """Build a minimal counterfactual prompt changing ONLY the queried entity's ground-truth value y -> y'."""
    val = ex.answer_value.strip().lower()
    if ex.task_family in ("ownership", "correction", "coref"):
        pool = SEALED_COLORS
    elif ex.task_family == "preference":
        pool = SEALED_PREFS
    else:
        pool = SEALED_NAMES
    alt = next(w for w in pool if w != val and f" {w}" not in ex.prompt.lower())
    # Replace the occurrence of val in prompt with alt
    cf_prompt = ex.prompt.replace(f" {val} ", f" {alt} ").replace(f" {val}.", f" {alt}.")
    return cf_prompt, alt


@torch.no_grad()
def run_trace_with_logits(
    model: CCCRNet,
    prompt_ids: List[int],
    prefix_ids: List[int],
    vocab: Vocabulary,
    patch_workspace_at_val: Dict[str, torch.Tensor] | None = None,
    patch_h_at_val: torch.Tensor | None = None,
    ablate_proj_basis: torch.Tensor | None = None,  # [d_h, k] orthonormal columns to project out of h
) -> Dict[str, Any]:
    """Run prompt + prefix (teacher-forced prefix ONLY for exact alignment, OR free-running) and capture
    encoder state, answer-step state, workspace state, linear readout logits, and free-running prediction."""
    device = torch.device("cpu")
    emb = model.embed.all_embeddings()
    st = model.init_state(1, device)
    toks = prompt_ids + prefix_ids
    tok_t = torch.tensor(toks, dtype=torch.long, device=device)

    enc_state = None
    val_state = None
    out_vec_val = None
    h_norms_prefix: List[float] = []
    g_mem_val = 0.0
    alpha_val = None

    for t in range(len(toks)):
        if t == len(prompt_ids) - 1:
            pass
        if ablate_proj_basis is not None:
            # Project out subspace U (columns): h <- h - (h U) U^T
            h_cur = st["h"]
            st["h"] = h_cur - (h_cur @ ablate_proj_basis) @ ablate_proj_basis.t()

        if t == len(toks) - 1:
            if patch_workspace_at_val is not None and not model.is_monolithic:
                st["K"] = patch_workspace_at_val["K"].clone()
                st["V"] = patch_workspace_at_val["V"].clone()
                st["u"] = patch_workspace_at_val["u"].clone()
            if patch_h_at_val is not None:
                st["h"] = patch_h_at_val.clone()

        out_vec, st, diag = model.step(emb[tok_t[t : t + 1]], st, tok_id=tok_t[t : t + 1])
        if t == len(prompt_ids) - 1:
            enc_state = {k: v.clone() for k, v in st.items()}
        if t >= len(prompt_ids):
            h_norms_prefix.append(float(st["h"].norm().item()))
        if t == len(toks) - 1:
            val_state = {k: v.clone() for k, v in st.items()}
            out_vec_val = out_vec.clone()
            if diag["g_mem"] is not None:
                g_mem_val = float(diag["g_mem"].item())
            if diag["alpha"] is not None:
                alpha_val = diag["alpha"][0].clone()

    logits_val = model.embed.logits_from_output(out_vec_val, emb)[0]  # [V]
    return {
        "enc_state": enc_state,
        "val_state": val_state,
        "out_vec_val": out_vec_val[0],
        "logits_val": logits_val,
        "g_mem_val": g_mem_val,
        "alpha_val": alpha_val,
        "h_norms_prefix": h_norms_prefix,
    }


@torch.no_grad()
def audit_checkpoint_accessibility(
    ckpt_name: str,
    model: CCCRNet,
    examples: List[Example],
    vocab: Vocabulary,
) -> Dict[str, Any]:
    """Run NEON Problem 1 counterfactual accessibility & 5-cause failure attribution."""
    model.eval()
    emb = model.embed.all_embeddings()
    cause_counts: Counter = Counter()
    per_family_causes: Dict[str, Counter] = defaultdict(Counter)

    enc_h_contrasts: List[float] = []
    enc_v_contrasts: List[float] = []
    val_h_contrasts: List[float] = []
    contraction_ratios: List[float] = []
    delta_mus: List[float] = []
    b_bases: List[float] = []
    pair_util_ok = 0
    ws_patch_flips = 0
    h_patch_flips = 0
    failed_examples = 0
    total_pairs = 0

    for ex in examples:
        cf_prompt, y_alt = build_counterfactual_pair(ex)
        y_id = vocab.tok2id.get(ex.answer_value.strip().lower())
        yp_id = vocab.tok2id.get(y_alt)
        if y_id is None or yp_id is None:
            continue

        p_orig = vocab.encode(ex.prompt)
        p_cf = vocab.encode(cf_prompt)
        pref_ids = vocab.encode(ex.prefix_tokens)

        # Free-running behavioral check (never mistake probe or teacher-forced logits for native use!)
        gen_orig, _ = model.generate_free_running(p_orig, vocab.eos_id, max_new_tokens=18)
        pred_orig = vocab.decode(gen_orig).strip()
        target_str = vocab.decode(vocab.encode(ex.target)).strip()
        pref_norm = vocab.decode(pref_ids).strip()
        is_exact = pred_orig == target_str
        is_val_ok = _extract_value_from_pred(pred_orig, pref_norm) == ex.answer_value.strip().lower()

        tr_orig = run_trace_with_logits(model, p_orig, pref_ids, vocab)
        tr_cf = run_trace_with_logits(model, p_cf, pref_ids, vocab)

        # Counterfactual state contrasts
        d_h0 = float((tr_orig["enc_state"]["h"] - tr_cf["enc_state"]["h"]).norm().item())
        d_hv = float((tr_orig["val_state"]["h"] - tr_cf["val_state"]["h"]).norm().item())
        d_v0 = 0.0
        if not model.is_monolithic:
            d_v0 = float((tr_orig["enc_state"]["V"] - tr_cf["enc_state"]["V"]).norm().item())
        d_out = float((tr_orig["out_vec_val"] - tr_cf["out_vec_val"]).norm().item())

        # NEON Theorem 1.1 & 1.1(3): exact pairwise utilization decomposition!
        # l = logits(orig), l' = logits(cf)
        # b_base = l'(y) - l'(y') (must be < 0 for cf to prefer y')
        # Delta_mu = (l(y) - l(y')) - (l'(y) - l'(y'))  (exact counterfactual logit-contrast shift!)
        l_o = tr_orig["logits_val"]
        l_c = tr_cf["logits_val"]
        margin_orig = float((l_o[y_id] - l_o[yp_id]).item())
        b_base = float((l_c[y_id] - l_c[yp_id]).item())
        delta_mu = margin_orig - b_base

        # Check simultaneous_pairwise_utilization_iff: b_base < 0 AND -b_base < delta_mu
        if b_base < 0.0 and (-b_base < delta_mu):
            pair_util_ok += 1

        # Counterfactual causal patching at answer step: patch workspace (K,V,u) vs patch h
        tr_ws_patch = run_trace_with_logits(
            model, p_orig, pref_ids, vocab,
            patch_workspace_at_val=None if model.is_monolithic else tr_cf["val_state"],
        )
        tr_h_patch = run_trace_with_logits(
            model, p_orig, pref_ids, vocab,
            patch_h_at_val=tr_cf["val_state"]["h"],
        )
        ws_flipped = int(tr_ws_patch["logits_val"].argmax().item()) == yp_id
        h_flipped = int(tr_h_patch["logits_val"].argmax().item()) == yp_id
        ws_patch_flips += int(ws_flipped)
        h_patch_flips += int(h_flipped)

        enc_h_contrasts.append(d_h0)
        enc_v_contrasts.append(d_v0)
        val_h_contrasts.append(d_hv)
        if d_h0 > 1e-6:
            contraction_ratios.append(d_hv / d_h0)
        delta_mus.append(delta_mu)
        b_bases.append(b_base)
        total_pairs += 1

        # Classify EVERY failure into NEON's 5 exact mechanistic causes!
        if not is_exact:
            failed_examples += 1
            if d_h0 < 0.05 and d_v0 < 0.05:
                cause = "C1_missing_information"
            elif d_hv < 0.25 * max(d_h0, 1e-6) and d_v0 < 0.10:
                cause = "C2_inaccessible_transport_prefix_flooding"
            elif d_out < 0.08 or abs(delta_mu) < 0.25:
                # Contrast exists in state/workspace, yet readout shift is ~0 -> O2 nullspace or wrong routing!
                if not model.is_monolithic and d_v0 > 0.30:
                    cause = "C5_incorrect_routing_or_slot_read"
                else:
                    cause = "C3_output_consumer_nullspace"
            elif delta_mu > 0.25 and (margin_orig <= 0.0 or not is_val_ok):
                cause = "C4_nuisance_competition"
            else:
                # Value logit was fine under aligned prefix, so failure happened during prefix generation / routing!
                cause = "C5_incorrect_routing_or_prefix_syntax"
            cause_counts[cause] += 1
            per_family_causes[ex.task_family][cause] += 1

    return {
        "checkpoint": ckpt_name,
        "total_pairs": total_pairs,
        "failed_examples": failed_examples,
        "exact_rate": round(1.0 - failed_examples / max(1, total_pairs), 4),
        "simultaneous_pairwise_utilization_rate": round(pair_util_ok / max(1, total_pairs), 4),
        "mean_enc_h_contrast": round(float(np.mean(enc_h_contrasts)), 4),
        "mean_enc_workspace_V_contrast": round(float(np.mean(enc_v_contrasts)), 4),
        "mean_val_h_contrast": round(float(np.mean(val_h_contrasts)), 4),
        "mean_prefix_survival_ratio": round(float(np.mean(contraction_ratios)), 4) if contraction_ratios else 0.0,
        "mean_logit_contrast_shift_delta_mu": round(float(np.mean(delta_mus)), 4),
        "mean_baseline_bias_b_base": round(float(np.mean(b_bases)), 4),
        "causal_workspace_patch_flip_rate": round(ws_patch_flips / max(1, total_pairs), 4),
        "causal_h_patch_flip_rate": round(h_patch_flips / max(1, total_pairs), 4),
        "failure_cause_taxonomy": dict(cause_counts),
        "per_family_failure_causes": {k: dict(v) for k, v in per_family_causes.items()},
    }


@torch.no_grad()
def run_gevp_causal_verification(
    model: CCCRNet,
    examples: List[Example],
    vocab: Vocabulary,
    k_ablate: int = 16,
) -> Dict[str, Any]:
    """NEON Theorem 3.1a(2) (generalized_eigen_subspace_recovery) + CAUSAL directional ablation!

    Separates H_prefix vs H_value via Sigma_V q = lam (Sigma_P + Sigma_V) q, then
    orthogonally projects out ONLY the bottom-k pure-prefix eigenvectors (lam -> 0) vs
    ONLY the top-k pure-value eigenvectors (lam -> 1) during FREE-RUNNING generation!
    """
    model.eval()
    emb = model.embed.all_embeddings()
    H_pref_list: List[torch.Tensor] = []
    H_val_list: List[torch.Tensor] = []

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

    H_pref = torch.stack(H_pref_list, dim=0)
    H_val = torch.stack(H_val_list, dim=0)
    gevp = generalized_eigen_subspace_recovery(H_pref, H_val)
    Q = gevp["eigenvectors"]  # [d_h, d_h], ascending lam

    # Orthonormalize top-k (pure value, lam->1), bottom-k (pure prefix, lam->0), and middle-k (mixed)
    Q_pref_k, _ = torch.linalg.qr(Q[:, :k_ablate])
    Q_val_k, _ = torch.linalg.qr(Q[:, -k_ablate:])
    mid_s = (Q.size(1) - k_ablate) // 2
    Q_mid_k, _ = torch.linalg.qr(Q[:, mid_s : mid_s + k_ablate])

    def eval_with_basis_ablation(U_basis: torch.Tensor | None) -> Dict[str, float]:
        exact, pref_ok, val_ok = 0, 0, 0
        for ex in examples:
            p_ids = vocab.encode(ex.prompt)
            st = model.init_state(1, torch.device("cpu"))
            tok_t = torch.tensor(p_ids, dtype=torch.long)
            out_vec = None
            for t in range(len(p_ids)):
                if U_basis is not None:
                    st["h"] = st["h"] - (st["h"] @ U_basis) @ U_basis.t()
                out_vec, st, _ = model.step(emb[tok_t[t : t + 1]], st, tok_id=tok_t[t : t + 1])
            gen: List[int] = []
            for _ in range(18):
                logits = model.embed.logits_from_output(out_vec, emb)
                nid = int(logits.argmax(dim=-1).item())
                gen.append(nid)
                if nid == vocab.eos_id:
                    break
                if U_basis is not None:
                    st["h"] = st["h"] - (st["h"] @ U_basis) @ U_basis.t()
                nt = torch.tensor([nid], dtype=torch.long)
                out_vec, st, _ = model.step(emb[nt], st, tok_id=nt)
            pred = vocab.decode(gen).strip()
            targ = vocab.decode(vocab.encode(ex.target)).strip()
            pn = vocab.decode(vocab.encode(ex.prefix_tokens)).strip()
            exact += int(pred == targ)
            pref_ok += int(pred.startswith(pn))
            val_ok += int(_extract_value_from_pred(pred, pn) == ex.answer_value.strip().lower())
        n = len(examples)
        return {
            "exact": round(exact / n, 4),
            "prefix": round(pref_ok / n, 4),
            "value": round(val_ok / n, 4),
        }

    base = eval_with_basis_ablation(None)
    abl_pref = eval_with_basis_ablation(Q_pref_k)
    abl_val = eval_with_basis_ablation(Q_val_k)
    abl_mid = eval_with_basis_ablation(Q_mid_k)

    # Double dissociation specificity:
    # Does ablating pure-prefix axes hurt prefix MORE than value, and vice versa?
    return {
        "k_ablated_axes": k_ablate,
        "spectrum_summary": {
            "n_pure_prefix_lt_02": gevp["n_pure_prefix_lt_02"],
            "n_mixed_02_08": gevp["n_mixed_02_08"],
            "n_pure_value_gt_08": gevp["n_pure_value_gt_08"],
            "min_lam": round(gevp["min_lam"], 4),
            "median_lam": round(gevp["median_lam"], 4),
            "max_lam": round(gevp["max_lam"], 4),
        },
        "baseline_free_running": base,
        "ablate_pure_prefix_axes": abl_pref,
        "ablate_mixed_axes": abl_mid,
        "ablate_pure_value_axes": abl_val,
        "prefix_drop_on_pref_axes": round(base["prefix"] - abl_pref["prefix"], 4),
        "value_drop_on_pref_axes": round(base["value"] - abl_pref["value"], 4),
        "prefix_drop_on_val_axes": round(base["prefix"] - abl_val["prefix"], 4),
        "value_drop_on_val_axes": round(base["value"] - abl_val["value"], 4),
    }


def main() -> None:
    vocab = Vocabulary.build_default()
    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    sealed_adv = [Example(**r) for r in ab_raw["sealed_qual"] if r["task_family"] != "math_conv"]
    sealed_std = [
        ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False)
        if ex.task_family != "math_conv"
    ]

    ckpts = [
        ("chk01_baseline_conventional.pt", GLM01_ROOT / "checkpoints" / "chk01_baseline_conventional.pt"),
        ("chk02_canonical_ccsr.pt", GLM01_ROOT / "checkpoints" / "chk02_canonical_ccsr.pt"),
        ("chk02b_canonical_ccsr.pt", GLM01_ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt"),
    ]

    results: Dict[str, Any] = {"accessibility_audits": {}, "gevp_causal_verification": {}}

    for name, path in ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = CCCRNet(ModelConfig(**ck["config"]), vocab)
        m.load_state_dict(ck["model_state_dict"])
        print(f"\n=== Auditing {name} on sealed_std (unseen IDs) & sealed_adv (adversarial paraphrases) ===", flush=True)
        a_std = audit_checkpoint_accessibility(f"{name}::sealed_std", m, sealed_std, vocab)
        a_adv = audit_checkpoint_accessibility(f"{name}::sealed_adv", m, sealed_adv, vocab)
        results["accessibility_audits"][name] = {"sealed_std": a_std, "sealed_adv": a_adv}
        print(
            f"  [std] exact={a_std['exact_rate']:.3f} pairUtil={a_std['simultaneous_pairwise_utilization_rate']:.3f} "
            f"dMu={a_std['mean_logit_contrast_shift_delta_mu']:+.2f} bBase={a_std['mean_baseline_bias_b_base']:+.2f} "
            f"wsFlip={a_std['causal_workspace_patch_flip_rate']:.3f} hFlip={a_std['causal_h_patch_flip_rate']:.3f} "
            f"causes={a_std['failure_cause_taxonomy']}",
            flush=True,
        )
        print(
            f"  [adv] exact={a_adv['exact_rate']:.3f} pairUtil={a_adv['simultaneous_pairwise_utilization_rate']:.3f} "
            f"dMu={a_adv['mean_logit_contrast_shift_delta_mu']:+.2f} bBase={a_adv['mean_baseline_bias_b_base']:+.2f} "
            f"wsFlip={a_adv['causal_workspace_patch_flip_rate']:.3f} hFlip={a_adv['causal_h_patch_flip_rate']:.3f} "
            f"causes={a_adv['failure_cause_taxonomy']}",
            flush=True,
        )

        if name == "chk02b_canonical_ccsr.pt":
            print("\n=== Running NEON GEVP Subspace Recovery & Causal Ablation on chk02b ===", flush=True)
            gevp_res = run_gevp_causal_verification(m, sealed_std, vocab, k_ablate=16)
            results["gevp_causal_verification"] = gevp_res
            print("  GEVP spectrum:", json.dumps(gevp_res["spectrum_summary"]), flush=True)
            print("  Baseline:", gevp_res["baseline_free_running"], flush=True)
            print("  Ablate pure-prefix (lam->0):", gevp_res["ablate_pure_prefix_axes"], flush=True)
            print("  Ablate mixed (0.2..0.8):    ", gevp_res["ablate_mixed_axes"], flush=True)
            print("  Ablate pure-value  (lam->1):", gevp_res["ablate_pure_value_axes"], flush=True)

    (ROOT / "results" / "exp2_accessibility_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved Experiment 2 accessibility & GEVP results cleanly!")


if __name__ == "__main__":
    main()
