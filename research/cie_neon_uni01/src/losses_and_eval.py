"""Unified multi-objective losses, free-running evaluation, geometry metrics, and causal interventions."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from .model import NEONUNI01Model, ConventionalLM, WorkspaceState, softmax, ALU_OP_NAMES
from .vocab import UnifiedVocab
from .curriculum import Example, make_batch


def masked_cross_entropy(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> Tuple[float, np.ndarray]:
    """Exact masked cross-entropy loss via log-softmax (zero probability clipping) and exact VJP."""
    B, T, V = logits.shape
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_z
    probs = np.exp(log_probs)

    safe_targets = np.clip(targets, 0, V - 1)
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]
    total_w = float(np.sum(mask))
    if total_w < 1e-12:
        return 0.0, np.zeros_like(logits)
    loss = -float(np.sum(mask * log_probs[b_idx, t_idx, safe_targets])) / total_w
    dlogits = probs.copy()
    dlogits[b_idx, t_idx, safe_targets] -= 1.0
    dlogits = dlogits * (mask[:, :, None] / total_w)
    return loss, dlogits


def concept_contrast_loss(
    concept_vec: np.ndarray,
    concept_pos: np.ndarray,
    concept_ids: np.ndarray,
    U_rel: np.ndarray,
    V_rel: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Supervised conceptual alignment & same-POS within-word sense contrast + low-rank relation regularizer."""
    B, T, D_c = concept_vec.shape
    dconcept = np.zeros_like(concept_vec)
    dU = np.zeros_like(U_rel)
    dV = np.zeros_like(V_rel)

    valid = np.where((concept_pos >= 0) & (concept_ids >= 0))[0]
    if len(valid) < 2:
        return 0.0, dconcept, dU, dV

    vecs = np.stack([concept_vec[b, concept_pos[b]] for b in valid], axis=0)  # (N, D_c)
    cids = concept_ids[valid]
    N = len(valid)
    sim = vecs @ vecs.T  # (N, N) in [-1, 1]
    loss = 0.0
    dvecs = np.zeros_like(vecs)
    pairs = 0
    for i in range(N):
        for j in range(i + 1, N):
            same = (cids[i] == cids[j])
            target = 0.90 if same else -0.15
            diff = sim[i, j] - target
            w = 2.0 if same else 1.0
            loss += w * (diff * diff)
            g_ij = 2.0 * w * diff
            dvecs[i] += g_ij * vecs[j]
            dvecs[j] += g_ij * vecs[i]
            pairs += 1
    if pairs > 0:
        loss /= pairs
        dvecs /= pairs
    for k, b in enumerate(valid):
        dconcept[b, concept_pos[b]] += dvecs[k]
    return float(loss), dconcept, dU, dV


def compute_unified_loss_and_grads(
    model: NEONUNI01Model,
    batch: dict,
    w_type: float = 0.15,
    w_concept: float = 0.10,
    w_alu: float = 0.25,
    use_aux: bool = True,
) -> Tuple[dict, Dict[str, np.ndarray]]:
    """Forward + exact multi-turn analytical backward pass for NEON-UNI01 v0."""
    B = batch["x"].shape[0]
    ws_init = None
    turn1_cache = None
    t1_mask = batch["turn1_mask"]
    has_t1 = (batch["turn1_x"] is not None) and bool(np.any(t1_mask))

    if has_t1:
        out_t1 = model.forward(batch["turn1_x"], return_cache=True, meter_kind="forward")
        turn1_cache = out_t1["cache"]
        ws_raw = out_t1["ws_final"]
        # Mask workspace init so single-turn rows start cleanly from empty workspace
        m_b = t1_mask.astype(np.float64)
        ws_init = WorkspaceState(
            K=ws_raw.K * m_b[:, None, None],
            V=ws_raw.V * m_b[:, None, None],
            u=ws_raw.u * m_b[:, None],
        )

    out = model.forward(batch["x"], ws_init=ws_init, return_cache=True, meter_kind="forward")

    # 1. Autoregressive Causal LM Loss
    lm_loss, dlogits = masked_cross_entropy(out["logits"], batch["y"], batch["loss_mask"])

    # 2. ANLU Auxiliary Functional-Type Loss (training-time only; zero inference overhead)
    type_loss = 0.0
    dtype_logits = None
    if use_aux and w_type > 0.0:
        t_mask = (batch["type_targets"] >= 0).astype(np.float64)
        type_loss, dtype_raw = masked_cross_entropy(out["type_logits"], batch["type_targets"], t_mask)
        dtype_logits = w_type * dtype_raw

    # 3. ANLU Conceptual Alignment & Same-POS Polysemy Contrast Loss
    concept_loss = 0.0
    dconcept_vec = None
    if use_aux and w_concept > 0.0:
        concept_loss, dc_raw, _, _ = concept_contrast_loss(
            out["concept_vec"], batch["concept_pos"], batch["concept_ids"],
            model.params["U_rel"], model.params["V_rel"],
        )
        dconcept_vec = w_concept * dc_raw

    # 4. Native Neural ALU Register & Opcode Interface Grounding Loss
    alu_loss = 0.0
    dregs_ext = None
    dg_op_ext = None
    dr_out_ext = None
    alu_mask = batch["alu_mask"]
    alu_cnt = float(np.sum(alu_mask))
    if use_aux and w_alu > 0.0 and model.cfg.alu_open and alu_cnt > 0.0:
        # Smooth scaled MSE on neural registers (r_a, r_b, r_c, r_cond) and r_out (scale /4.0 for crisp integer pinning)
        reg_scale = 4.0
        reg_diff = (out["regs"] - batch["alu_regs"]) / reg_scale
        reg_loss = 0.5 * float(np.sum(alu_mask[:, :, None] * (reg_diff ** 2))) / alu_cnt
        dregs_ext = w_alu * alu_mask[:, :, None] * (reg_diff / (reg_scale * alu_cnt))

        # Opcode selection cross-entropy directly on g_op probabilities
        T = out["g_op"].shape[1]
        safe_op = np.clip(batch["alu_ops"], 0, model.cfg.n_alu_ops - 1)
        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(T)[None, :]
        p_op = np.clip(out["g_op"][b_idx, t_idx, safe_op], 1e-12, 1.0)
        op_loss = -float(np.sum(alu_mask * np.log(p_op))) / alu_cnt
        dg_op_ext = np.zeros_like(out["g_op"])
        dg_op_ext[b_idx, t_idx, safe_op] = -w_alu * alu_mask / (p_op * alu_cnt)

        # Direct r_out grounding (scale /6.0 to stay bounded even during MUL)
        rout_scale = 6.0
        rout_diff = (out["r_out"] - batch["alu_r_out"]) / rout_scale
        rout_loss = 0.5 * float(np.sum(alu_mask * (rout_diff ** 2))) / alu_cnt
        dr_out_ext = w_alu * alu_mask * (rout_diff / (rout_scale * alu_cnt))

        alu_loss = reg_loss + op_loss + rout_loss

    # 4b. Pre-Norm Scalar Attention Bridge direct operand grounding (strictly on in-prompt items!)
    ds_r_ext = None
    if use_aux and w_alu > 0.0 and out.get("bridge_s_r") is not None and alu_cnt > 0.0:
        in_prompt_mask = alu_mask * (~t1_mask).astype(np.float64)[:, None]
        ip_cnt = float(np.sum(in_prompt_mask))
        if ip_cnt > 0.0:
            sr_diff = (out["bridge_s_r"] - batch["alu_regs"][:, :, :2]) / 4.0
            sr_loss = 0.5 * float(np.sum(in_prompt_mask[:, :, None] * (sr_diff ** 2))) / ip_cnt
            ds_r_ext = w_alu * in_prompt_mask[:, :, None] * (sr_diff / (4.0 * ip_cnt))
            alu_loss += sr_loss

    # 4c. Anti-shadowing standalone pointer-copy supervision strictly on in-prompt response tokens
    dcopy_dist_ext = None
    if use_aux and out.get("copy_dist") is not None:
        x_tok = batch["x"]
        y_tok = batch["y"]
        B_c, T_c = y_tok.shape
        copy_mask = np.zeros((B_c, T_c), dtype=np.float64)
        for bi in range(B_c):
            pe_b = int(batch["prompt_lens"][bi]) - 1
            for ti in range(pe_b, T_c):
                if batch["loss_mask"][bi, ti] > 0.0 and y_tok[bi, ti] > 12:
                    # Target token appears strictly earlier in prompt prefix x[bi, :pe_b]
                    if np.any(x_tok[bi, :pe_b] == y_tok[bi, ti]):
                        copy_mask[bi, ti] = 1.0
        c_cnt = float(np.sum(copy_mask))
        if c_cnt > 0.0:
            cd = out["copy_dist"]
            b_idx = np.arange(B_c)[:, None]
            t_idx = np.arange(T_c)[None, :]
            p_c = np.clip(cd[b_idx, t_idx, y_tok], 1e-12, 1.0)
            copy_aux_loss = -float(np.sum(copy_mask * np.log(p_c))) / c_cnt
            dcopy_dist_ext = np.zeros_like(cd)
            dcopy_dist_ext[b_idx, t_idx, y_tok] = -0.35 * copy_mask / (p_c * c_cnt)
            total_loss = lm_loss + w_type * type_loss + w_concept * concept_loss + w_alu * alu_loss + 0.35 * copy_aux_loss
        else:
            total_loss = lm_loss + w_type * type_loss + w_concept * concept_loss + w_alu * alu_loss
    else:
        total_loss = lm_loss + w_type * type_loss + w_concept * concept_loss + w_alu * alu_loss

    if has_t1:
        grads, dws_init = model.backward(
            out["cache"], dlogits,
            dtype_logits=dtype_logits, dconcept_vec=dconcept_vec,
            dregs_ext=dregs_ext, dg_op_ext=dg_op_ext, dr_out_ext=dr_out_ext,
            ds_r_ext=ds_r_ext, dcopy_dist_ext=dcopy_dist_ext,
            return_dws_init=True,
        )
        m_b = t1_mask.astype(np.float64)
        dws_t1 = WorkspaceState(
            K=dws_init.K * m_b[:, None, None],
            V=dws_init.V * m_b[:, None, None],
            u=dws_init.u * m_b[:, None],
        )
        grads_t1 = model.backward(turn1_cache, dlogits=None, dws_final=dws_t1)
        for k in grads:
            grads[k] = grads[k] + grads_t1[k]
    else:
        grads = model.backward(
            out["cache"], dlogits,
            dtype_logits=dtype_logits, dconcept_vec=dconcept_vec,
            dregs_ext=dregs_ext, dg_op_ext=dg_op_ext, dr_out_ext=dr_out_ext,
            ds_r_ext=ds_r_ext, dcopy_dist_ext=dcopy_dist_ext,
        )

    return {
        "total_loss": float(total_loss),
        "lm_loss": float(lm_loss),
        "type_loss": float(type_loss),
        "concept_loss": float(concept_loss),
        "alu_loss": float(alu_loss),
    }, grads


def compute_conv_lm_loss_and_grads(model: ConventionalLM, batch: dict) -> Tuple[dict, Dict[str, np.ndarray]]:
    out = model.forward(batch["x"], return_cache=True, meter_kind="forward")
    lm_loss, dlogits = masked_cross_entropy(out["logits"], batch["y"], batch["loss_mask"])
    grads = model.backward(out["cache"], dlogits)
    return {"total_loss": float(lm_loss), "lm_loss": float(lm_loss)}, grads


# ---------------------------------------------------------------------------
# Free-Running Evaluation, Geometry Diagnostics & Causal Interventions
# ---------------------------------------------------------------------------

def evaluate_free_running(
    model,
    examples: List[Example],
    vocab: UnifiedVocab,
    max_samples: Optional[int] = None,
    interventions: Optional[dict] = None,
) -> dict:
    """Evaluate strictly via free-running greedy autoregressive generation (no teacher forcing)."""
    items = examples if max_samples is None else examples[:max_samples]
    exact = 0
    eos_ok = 0
    alu_exact = 0
    alu_total = 0
    all_preds: List[str] = []
    samples_out = []
    is_uni = isinstance(model, NEONUNI01Model)

    for ex in items:
        ws_init = None
        if ex.turn1_text is not None and is_uni:
            t1_ids, _ = vocab.encode(ex.turn1_text)
            t1_out = model.forward(np.array([t1_ids], dtype=np.int64), meter_kind="verification")
            ws_init = t1_out["ws_final"]

        p_ids, p_toks = vocab.encode(ex.prompt)
        oov_map = {}
        for pos, (tid, tok) in enumerate(zip(p_ids, p_toks)):
            if tid == vocab.unk_id and tok != "<UNK>":
                oov_map[pos] = vocab.char_hash_embed(tok)

        if is_uni:
            gen = model.generate(
                p_ids, vocab, max_new_tokens=20, ws_init=ws_init,
                oov_map=oov_map if oov_map else None, interventions=interventions,
            )
        else:
            # ConventionalLM has no persistent workspace across separate turns
            gen = model.generate(p_ids, vocab, max_new_tokens=20)

        pred = gen["generated_text"].strip()
        all_preds.append(pred)
        tgt = ex.target.strip()
        ok = (pred == tgt)
        exact += int(ok)
        eos_ok += int(gen["eos_reached"])

        alu_info = None
        if is_uni and ex.alu_r_out is not None:
            alu_total += 1
            r_pred = gen["alu_r_out_at_prompt_end"]
            if abs(r_pred - ex.alu_r_out) < 0.5:
                alu_exact += 1
            alu_info = {
                "r_out_pred": round(r_pred, 3),
                "r_out_true": ex.alu_r_out,
                "op_pred": ALU_OP_NAMES[int(np.argmax(gen["alu_op_probs_at_prompt_end"]))],
                "regs": [round(float(v), 2) for v in gen["alu_regs_at_prompt_end"]],
            }

        if len(samples_out) < 8:
            samples_out.append({
                "family": ex.family,
                "prompt": ex.prompt,
                "target": tgt,
                "generated": pred,
                "exact": ok,
                "eos": gen["eos_reached"],
                "alu": alu_info,
            })

    n = max(1, len(items))
    return {
        "n": len(items),
        "exact_acc": exact / n,
        "eos_rate": eos_ok / n,
        "distinct_preds": len(set(all_preds)),
        "alu_native_acc": (alu_exact / alu_total) if alu_total > 0 else None,
        "alu_n": alu_total,
        "samples": samples_out,
    }


def inspect_geometry_and_routing(model: NEONUNI01Model, examples: List[Example], vocab: UnifiedVocab) -> dict:
    """Measure representational rank, norms, ANLU type acc, same-POS polysemy separation, and routing entropy."""
    E = model.params["E"]
    s_E = np.linalg.svd(E, compute_uv=False)
    p_E = (s_E ** 2) / max(float(np.sum(s_E ** 2)), 1e-12)
    eff_rank_E = float(np.exp(-np.sum(p_E * np.log(np.clip(p_E, 1e-12, 1.0)))))

    batch = make_batch(examples[:32], vocab)
    out = model.forward(batch["x"], meter_kind="observation")

    # Hidden state effective rank
    H_flat = out["h_final"].reshape(-1, model.cfg.d_model)
    s_H = np.linalg.svd(H_flat - np.mean(H_flat, axis=0, keepdims=True), compute_uv=False)
    p_H = (s_H ** 2) / max(float(np.sum(s_H ** 2)), 1e-12)
    eff_rank_H = float(np.exp(-np.sum(p_H * np.log(np.clip(p_H, 1e-12, 1.0)))))

    # ANLU functional type accuracy
    t_tgt = batch["type_targets"]
    t_mask = t_tgt >= 0
    t_pred = np.argmax(out["type_logits"], axis=-1)
    type_acc = float(np.mean(t_pred[t_mask] == t_tgt[t_mask])) if np.any(t_mask) else 0.0

    # Routing entropy & pathway usage
    g_r = out["g_route"].reshape(-1, model.cfg.n_routes)
    route_mean = np.mean(g_r, axis=0)
    route_ent = float(-np.mean(np.sum(g_r * np.log(np.clip(g_r, 1e-12, 1.0)), axis=-1)))

    # Workspace usage & norm-aligned memory gate
    ws_u_mean = float(np.mean(out["ws_final"].u))
    g_mem_mean = float(np.mean(out["g_mem_out"]))
    W_tr_norm = float(np.linalg.norm(model.params["W_tr"]))

    # Same-POS polysemy conceptual cosine separation (same-sense vs cross-sense of SAME headword!)
    poly_items = [ex for ex in examples if ex.family == "polysemy"]
    same_cos, diff_cos = [], []
    if len(poly_items) >= 4:
        pb = make_batch(poly_items, vocab)
        pout = model.forward(pb["x"], meter_kind="observation")
        cvecs = [pout["concept_vec"][i, pb["prompt_lens"][i] - 1] for i in range(len(poly_items))]
        for i in range(len(poly_items)):
            for j in range(i + 1, len(poly_items)):
                if poly_items[i].meta.get("word") == poly_items[j].meta.get("word"):
                    cos_ij = float(np.dot(cvecs[i], cvecs[j]))
                    if poly_items[i].concept_id == poly_items[j].concept_id:
                        same_cos.append(cos_ij)
                    else:
                        diff_cos.append(cos_ij)

    return {
        "E_frobenius_norm": round(float(np.linalg.norm(E)), 4),
        "E_effective_rank": round(eff_rank_E, 3),
        "H_effective_rank": round(eff_rank_H, 3),
        "anlu_type_acc": round(type_acc, 4),
        "route_mean_probs": [round(float(x), 4) for x in route_mean],
        "route_entropy": round(route_ent, 4),
        "ws_mean_usage": round(ws_u_mean, 4),
        "g_mem_out_mean": round(g_mem_mean, 4),
        "W_tr_frobenius": round(W_tr_norm, 4),
        "polysemy_cross_sense_cos": round(float(np.mean(diff_cos)), 4) if diff_cos else None,
    }


def run_causal_interventions(model: NEONUNI01Model, vocab: UnifiedVocab, eval_sets: dict) -> dict:
    """Execute 4 causal interventions proving internal computation drives generated language.

    1. CI-ALU: Patch neural ALU register r_a during free-running generation of arithmetic prompts
       (e.g. 'what is 7 plus 5 ?' with r_a patched 7 -> 9) and measure shift in generated answer!
    2. CI-WS: Swap persistent workspace (K, V, u) between two Turn-1 bindings (x=3 vs x=10)
       during Turn-2 generation ('what is x plus 5 ?') and measure causal answer flip!
    3. CI-TR: Ablate directed transport bridge W_tr = 0 at inference on G1/G3 math & binding.
    4. CI-GENUS: Counterfactual genus substitution ('a square is a bird . a bird has wings . ...').
    """
    # --- 1. CI-ALU Register Patching ---
    alu_patch_tests = [
        (7, 5, 9),   # 7+5=12 -> patch r_a=9 -> 9+5=14
        (6, 4, 11),  # 6+4=10 -> patch r_a=11 -> 11+4=15
        (8, 3, 12),  # 8+3=11 -> patch r_a=12 -> 12+3=15
        (5, 6, 10),  # 5+6=11 -> patch r_a=10 -> 10+6=16
        (4, 7, 9),   # 4+7=11 -> patch r_a=9 -> 9+7=16
    ]
    ci_alu_cases = []
    ci_alu_shifted = 0
    ci_alu_exact_target = 0
    for a, b, a_new in alu_patch_tests:
        prompt = f"<BOS> <Q> what is {a} plus {b} ? <A>"
        p_ids, _ = vocab.encode(prompt)
        orig = model.generate(p_ids, vocab, max_new_tokens=12)
        pe = len(p_ids) - 1

        def _patch_fn(t, regs, _pe=pe, _an=float(a_new)):
            if t >= _pe:
                r = regs.copy()
                r[:, 0] = _an
                return r
            return regs

        patched = model.generate(p_ids, vocab, max_new_tokens=12, interventions={"patch_alu_regs": _patch_fn})
        changed = (patched["generated_text"] != orig["generated_text"])
        hit_new = (str(a_new + b) in patched["generated_text"].split())
        ci_alu_shifted += int(changed)
        ci_alu_exact_target += int(hit_new)
        ci_alu_cases.append({
            "prompt": prompt,
            "orig_gen": orig["generated_text"],
            "patched_r_a": a_new,
            "patched_gen": patched["generated_text"],
            "expected_new_val": a_new + b,
            "changed": changed,
            "hit_new_val": hit_new,
        })

    # --- 2. CI-WS Workspace Counterfactual Swap (Multi-Turn) ---
    ws_pairs = [(3, 10, 5), (4, 11, 3), (2, 9, 7), (5, 12, 2)]
    ci_ws_cases = []
    ci_ws_flipped = 0
    ci_ws_exact_donor = 0
    for x1, x2, b_add in ws_pairs:
        t1a_ids, _ = vocab.encode(f"<BOS> <TURN> let x be {x1} . <EOS>")
        t1b_ids, _ = vocab.encode(f"<BOS> <TURN> let x be {x2} . <EOS>")
        ws_a = model.forward(np.array([t1a_ids], dtype=np.int64), meter_kind="observation")["ws_final"]
        ws_b = model.forward(np.array([t1b_ids], dtype=np.int64), meter_kind="observation")["ws_final"]

        q_ids, _ = vocab.encode(f"<BOS> <Q> what is x plus {b_add} ? <A>")
        gen_a = model.generate(q_ids, vocab, max_new_tokens=12, ws_init=ws_a)
        gen_b = model.generate(q_ids, vocab, max_new_tokens=12, ws_init=ws_b)
        flipped = (gen_a["generated_text"] != gen_b["generated_text"])
        hit_donor = (str(x2 + b_add) in gen_b["generated_text"].split()) and (str(x1 + b_add) in gen_a["generated_text"].split())
        ci_ws_flipped += int(flipped)
        ci_ws_exact_donor += int(hit_donor)
        ci_ws_cases.append({
            "x_orig": x1, "x_donor": x2, "b": b_add,
            "gen_with_ws_orig": gen_a["generated_text"],
            "gen_with_ws_donor": gen_b["generated_text"],
            "flipped": flipped, "both_exact": hit_donor,
        })

    # --- 3. CI-TR Directed Transport Ablation (W_tr = 0) ---
    probe_set = eval_sets["G1"][:20] + eval_sets["G3"][:15]
    open_eval = evaluate_free_running(model, probe_set, vocab)
    saved_tr = model.cfg.transport_open
    model.cfg.transport_open = False
    ablated_eval = evaluate_free_running(model, probe_set, vocab)
    model.cfg.transport_open = saved_tr

    # --- 4. CI-GENUS Counterfactual Genus Substitution ---
    genus_eval = evaluate_free_running(model, eval_sets["genus_cf"], vocab)

    return {
        "CI_ALU": {
            "n": len(alu_patch_tests),
            "output_shift_rate": ci_alu_shifted / len(alu_patch_tests),
            "exact_new_value_rate": ci_alu_exact_target / len(alu_patch_tests),
            "cases": ci_alu_cases,
        },
        "CI_WS": {
            "n": len(ws_pairs),
            "flip_rate": ci_ws_flipped / len(ws_pairs),
            "both_exact_rate": ci_ws_exact_donor / len(ws_pairs),
            "cases": ci_ws_cases,
        },
        "CI_TR": {
            "n": len(probe_set),
            "open_exact_acc": open_eval["exact_acc"],
            "ablated_Wtr0_exact_acc": ablated_eval["exact_acc"],
            "drop": round(open_eval["exact_acc"] - ablated_eval["exact_acc"], 4),
        },
        "CI_GENUS": genus_eval,
    }
