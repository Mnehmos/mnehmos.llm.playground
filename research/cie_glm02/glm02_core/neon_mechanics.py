"""NEON-guided formal developmental mechanics implemented directly from CIE_NEON_GLM01.lean.

Implements:
  - Optimizer-metric inner product M_t^{-1} extracted from live AdamW state
  - Euclidean PCGrad vs Metric-PCGrad (Theorem 2.2(2): metric_pcgrad_optimal)
  - Exact momentum leakage diagnostic (Theorem 2.2(3): momentum_leakage_exact)
  - Complete proposed displacement projection (Theorem P2a: total_update_safe_proj_optimal)
    + anchor-centered weight decay (Theorem P1: anchor_centered_decay_exact_invariance)
    + deadband curvature barrier & restoring step (Theorem P3b/P3c)
  - Trust-region certified step & nullspace feasibility diagnostics (Theorem 6.1)
  - Exact O(m) cross-context gradient coherence polarization (Theorem 6.2)
  - Generalized Eigen-Subspace Recovery (Theorem 3.1a(2): generalized_eigen_subspace_recovery)
  - Bounded-activation global channel pruning bound & Asymmetric Zero-Perturbation
    Reactivation vs Doubly-Zeroed Deadlock (Theorems 7.2, 7.3, P5b)
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GLM01_ROOT = Path(__file__).resolve().parents[2] / "cie_glm01"
if str(GLM01_ROOT) not in sys.path:
    sys.path.insert(0, str(GLM01_ROOT))

from src.benchmarks import Example
from src.model import CCCRNet, ModelConfig
from src.train_utils import EncodedBatch, collate_examples, compute_phased_losses
from src.vocab import Vocabulary


def trainable_params(model: nn.Module) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def flatten_tensors(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.detach().reshape(-1) for t in tensors])


def unflatten_like(vec: torch.Tensor, ref_params: Sequence[nn.Parameter]) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    offset = 0
    for p in ref_params:
        n = p.numel()
        out.append(vec[offset : offset + n].view_as(p).clone())
        offset += n
    return out


def compute_task_grad(
    model: CCCRNet,
    batch: EncodedBatch,
    value_weight: float = 2.0,
    equivariant_rot: bool = False,
) -> Tuple[float, torch.Tensor]:
    """Compute exact loss and flat gradient vector over trainable_params."""
    params = trainable_params(model)
    saved_proj = None
    if equivariant_rot:
        saved_proj = model.embed.char_proj.weight.data.clone()
        Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e, device=saved_proj.device))
        model.embed.char_proj.weight.data = Q @ saved_proj

    try:
        model.train()
        model.zero_grad(set_to_none=True)
        logits, _ = model.forward_sequence(batch.inp_ids)
        loss, _, _ = compute_phased_losses(logits, batch, value_weight=value_weight)
        grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
        flat = torch.cat(
            [
                (torch.zeros_like(p) if g is None else g.detach()).reshape(-1)
                for p, g in zip(params, grads)
            ]
        )
        return float(loss.item()), flat
    finally:
        if saved_proj is not None:
            model.embed.char_proj.weight.data.copy_(saved_proj)


@torch.no_grad()
def evaluate_incumbent_loss_and_logits(
    model: CCCRNet,
    batch: EncodedBatch,
    value_weight: float = 2.0,
) -> Tuple[float, torch.Tensor]:
    """Return exact incumbent loss and valid-position output logits [N_valid, V]."""
    model.eval()
    logits, _ = model.forward_sequence(batch.inp_ids)
    loss, _, _ = compute_phased_losses(logits, batch, value_weight=value_weight)
    valid = batch.tgt_ids != -100
    return float(loss.item()), logits[valid].detach().clone()


def extract_adamw_diag_preconditioner_and_momentum(
    optimizer: torch.optim.AdamW,
    params: Sequence[nn.Parameter],
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Extract live diagonal preconditioner M_t^{-1} = 1/(sqrt(v_hat) + eps) and momentum m_t."""
    group = optimizer.param_groups[0]
    beta1, beta2 = group["betas"]
    eps = group["eps"]
    m_inv_list: List[torch.Tensor] = []
    mom_list: List[torch.Tensor] = []

    for p in params:
        st = optimizer.state.get(p, {})
        if "exp_avg_sq" in st and "step" in st:
            step = float(st["step"].item()) if torch.is_tensor(st["step"]) else float(st["step"])
            step = max(step, 1.0)
            bias_corr2 = 1.0 - (beta2 ** step)
            v_hat = st["exp_avg_sq"].detach() / max(bias_corr2, 1e-12)
            m_inv = 1.0 / (v_hat.sqrt() + eps)
            mom = st["exp_avg"].detach()
        else:
            m_inv = torch.ones_like(p)
            mom = torch.zeros_like(p)
        m_inv_list.append(m_inv.reshape(-1))
        mom_list.append(mom.reshape(-1))

    return torch.cat(m_inv_list), torch.cat(mom_list), float(beta1)


def euclidean_pcgrad_project(g_new: torch.Tensor, g_old: torch.Tensor) -> torch.Tensor:
    """Standard Euclidean PCGrad projection."""
    denom = float(torch.dot(g_old, g_old).item())
    if denom < 1e-18:
        return g_new.clone()
    dot = float(torch.dot(g_new, g_old).item())
    if dot < 0.0:
        return g_new - (dot / denom) * g_old
    return g_new.clone()


def metric_pcgrad_project(
    g_new: torch.Tensor,
    g_old: torch.Tensor,
    m_inv_diag: torch.Tensor,
) -> torch.Tensor:
    """NEON Theorem 2.2(2) (metric_pcgrad_optimal): exact M^{-1}-orthogonal projection.

    g_proj = g_new - (min(0, <g_new, M^{-1} g_old>) / <g_old, M^{-1} g_old>) * g_old
    Guarantees <g_old, -M^{-1} g_proj> <= 0 with minimum M^{-1}-norm distortion.
    """
    m_g_old = m_inv_diag * g_old
    denom = float(torch.dot(g_old, m_g_old).item())
    if denom < 1e-18:
        return g_new.clone()
    dot_m = float(torch.dot(g_new, m_g_old).item())
    if dot_m < 0.0:
        return g_new - (dot_m / denom) * g_old
    return g_new.clone()


def total_displacement_safe_project(
    u_cand: torch.Tensor,
    g_old: torch.Tensor,
    slack: float = 0.0,
) -> torch.Tensor:
    """NEON Theorem P2a (total_update_safe_proj_optimal): exact projection of COMPLETE displacement.

    Delta_safe = u_cand - (max(0, <g_old, u_cand> + slack) / ||g_old||^2) * g_old
    Guarantees <g_old, Delta_safe> <= -slack identically (zero momentum/decay/preconditioner leakage).
    """
    denom = float(torch.dot(g_old, g_old).item())
    if denom < 1e-18:
        return u_cand.clone()
    viol = float(torch.dot(g_old, u_cand).item()) + slack
    if viol > 0.0:
        return u_cand - (viol / denom) * g_old
    return u_cand.clone()


def propose_adamw_displacement(
    optimizer: torch.optim.AdamW,
    params: Sequence[nn.Parameter],
    g_eff: torch.Tensor,
    anchor_params: Optional[torch.Tensor] = None,
    grad_clip: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute the EXACT proposed AdamW displacement u_cand = theta_proposed - theta_t
    WITHOUT mutating model weights yet, returning u_cand and updated AdamW state snapshots.

    If `anchor_params` is provided, uses NEON Theorem P1 (anchor-centered weight decay
    `-lr * wd * (theta - theta_anc)` instead of `-lr * wd * theta`).
    """
    # Clip gradient vector identically to torch.nn.utils.clip_grad_norm_
    g_norm = float(g_eff.norm().item())
    if grad_clip > 0 and g_norm > grad_clip:
        g_eff = g_eff * (grad_clip / (g_norm + 1e-12))

    group = optimizer.param_groups[0]
    lr = float(group["lr"])
    beta1, beta2 = group["betas"]
    eps = float(group["eps"])
    wd = float(group["weight_decay"])

    g_chunks = unflatten_like(g_eff, params)
    anc_chunks = unflatten_like(anchor_params, params) if anchor_params is not None else None

    disp_chunks: List[torch.Tensor] = []
    next_states: List[Tuple[nn.Parameter, float, torch.Tensor, torch.Tensor]] = []

    for idx, (p, g) in enumerate(zip(params, g_chunks)):
        st = optimizer.state.get(p, {})
        if "step" in st:
            step = (float(st["step"].item()) if torch.is_tensor(st["step"]) else float(st["step"])) + 1.0
            m_prev = st["exp_avg"].detach()
            v_prev = st["exp_avg_sq"].detach()
        else:
            step = 1.0
            m_prev = torch.zeros_like(p)
            v_prev = torch.zeros_like(p)

        m_next = beta1 * m_prev + (1.0 - beta1) * g
        v_next = beta2 * v_prev + (1.0 - beta2) * (g * g)

        bc1 = 1.0 - (beta1 ** step)
        bc2 = 1.0 - (beta2 ** step)
        step_size = lr / bc1
        denom = (v_next.sqrt() / math.sqrt(bc2)) + eps
        adam_step = -step_size * (m_next / denom)

        if anc_chunks is not None:
            # NEON Theorem P1: anchor-centered weight decay (zero drift at theta_anc!)
            decay_step = -lr * wd * (p.detach() - anc_chunks[idx])
        else:
            # Standard AdamW decoupled weight decay
            decay_step = -lr * wd * p.detach()

        disp_chunks.append((adam_step + decay_step).reshape(-1))
        next_states.append((p, step, m_next, v_next))

    return torch.cat(disp_chunks), {"next_states": next_states}


def commit_adamw_state(
    optimizer: torch.optim.AdamW,
    next_states: List[Tuple[nn.Parameter, float, torch.Tensor, torch.Tensor]],
    project_momentum_against: Optional[torch.Tensor] = None,
) -> None:
    """Commit updated AdamW state; optionally project momentum buffer against g_old to prevent windup (P2b)."""
    if project_momentum_against is not None:
        m_flat = torch.cat([m.reshape(-1) for _, _, m, _ in next_states])
        m_safe = euclidean_pcgrad_project(m_flat, project_momentum_against)
        m_chunks = unflatten_like(m_safe, [p for p, _, _, _ in next_states])
    else:
        m_chunks = [m for _, _, m, _ in next_states]

    for (p, step, _, v_next), m_use in zip(next_states, m_chunks):
        st = optimizer.state[p]
        st["step"] = torch.tensor(step, dtype=torch.float32, device=p.device)
        st["exp_avg"] = m_use.clone()
        st["exp_avg_sq"] = v_next.clone()


@torch.no_grad()
def apply_flat_displacement(params: Sequence[nn.Parameter], delta_flat: torch.Tensor) -> None:
    chunks = unflatten_like(delta_flat, params)
    for p, d in zip(params, chunks):
        p.add_(d)


def compute_nullspace_feasibility(g_new: torch.Tensor, g_old: torch.Tensor) -> Dict[str, float]:
    """NEON Theorem 6.1(1) (nullspace_feasibility_iff): norm fraction of g_new in ker(g_old^T)."""
    gn = float(g_new.norm().item())
    go = float(g_old.norm().item())
    if gn < 1e-12:
        return {"nullspace_ratio": 0.0, "cos_new_old": 0.0, "g_new_norm": 0.0, "g_old_norm": go}
    if go < 1e-12:
        return {"nullspace_ratio": 1.0, "cos_new_old": 0.0, "g_new_norm": gn, "g_old_norm": 0.0}
    dot = float(torch.dot(g_new, g_old).item())
    proj = g_new - (dot / (go * go)) * g_old
    return {
        "nullspace_ratio": float(proj.norm().item() / (gn + 1e-12)),
        "cos_new_old": float(dot / (gn * go + 1e-12)),
        "g_new_norm": gn,
        "g_old_norm": go,
    }


def compute_cross_context_coherence(
    model: CCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
    device: torch.device,
    n_groups: int = 4,
) -> Dict[str, float]:
    """NEON Theorem 6.2 (cross_context_coherence_polarization): exact O(m) polarization identity.

    sum_{i != j} <g_i, g_j> = ||sum_i g_i||^2 - sum_i ||g_i||^2
    Returns normalized coherence in [-1/(m-1), +1].
    """
    m = min(n_groups, max(2, len(examples) // 4))
    chunk_sz = max(1, len(examples) // m)
    grads: List[torch.Tensor] = []
    sum_sq = 0.0
    for i in range(m):
        sub = examples[i * chunk_sz : (i + 1) * chunk_sz]
        if not sub:
            continue
        b = collate_examples(sub, vocab, device)
        _, g = compute_task_grad(model, b, value_weight=2.0)
        grads.append(g)
        sum_sq += float(torch.dot(g, g).item())
    if len(grads) < 2:
        return {"polarization_cross_sum": 0.0, "normalized_coherence": 0.0}
    v_sum = torch.stack(grads, dim=0).sum(dim=0)
    norm_sum_sq = float(torch.dot(v_sum, v_sum).item())
    cross_sum = norm_sum_sq - sum_sq
    m_eff = len(grads)
    # Normalized coherence: cross_sum / ((m - 1) * sum_sq) in [-1/(m-1), 1]
    norm_coh = cross_sum / max(1e-12, (m_eff - 1) * sum_sq)
    return {
        "polarization_cross_sum": round(cross_sum, 4),
        "normalized_coherence": round(norm_coh, 4),
        "n_groups": m_eff,
    }


def estimate_trust_region_certificate(
    model: CCCRNet,
    new_batch: EncodedBatch,
    old_batch: EncodedBatch,
    g_new: torch.Tensor,
    g_old: torch.Tensor,
    tau_k: float = 0.05,
    probe_eps: float = 1e-2,
) -> Dict[str, float]:
    """NEON Theorem 6.1(2) (trust_region_certified_step): empirical second-order curvature estimate.

    Evaluates safe unit direction u = -P_N g_new / ||P_N g_new|| at probe step `probe_eps`
    to measure local L_D (new-task smoothness) and L_K (incumbent curvature), then computes
    the certified step radius eps_cert = min(2*d/L_D, sqrt(2*tau_k/L_K)).
    """
    params = trainable_params(model)
    go_sq = float(torch.dot(g_old, g_old).item())
    p_n_g = g_new - (float(torch.dot(g_new, g_old).item()) / max(go_sq, 1e-12)) * g_old if go_sq > 1e-12 else g_new
    d = float(p_n_g.norm().item())
    if d < 1e-10:
        return {"safe_descent_slope_d": 0.0, "L_D": 0.0, "L_K": 0.0, "eps_certified": 0.0, "predicted_gain": 0.0}

    u = -p_n_g / d  # unit safe descent direction (<g_new, u> = -d, <g_old, u> = 0)
    l_new0, _ = evaluate_incumbent_loss_and_logits(model, new_batch)
    l_old0, _ = evaluate_incumbent_loss_and_logits(model, old_batch)

    saved = [p.detach().clone() for p in params]
    apply_flat_displacement(params, probe_eps * u)
    l_new1, _ = evaluate_incumbent_loss_and_logits(model, new_batch)
    l_old1, _ = evaluate_incumbent_loss_and_logits(model, old_batch)
    for p, s in zip(params, saved):
        p.data.copy_(s)

    # Exact second-order curvature estimates from finite-step residuals:
    # l_new1 - l_new0 = -eps * d + 0.5 * L_D * eps^2
    # l_old1 - l_old0 = 0 + 0.5 * L_K * eps^2
    L_D = max(1e-4, 2.0 * ((l_new1 - l_new0) + probe_eps * d) / (probe_eps * probe_eps))
    L_K = max(1e-4, 2.0 * max(0.0, l_old1 - l_old0) / (probe_eps * probe_eps))
    eps_new = 0.9 * (2.0 * d / L_D)
    eps_old = math.sqrt(2.0 * tau_k / L_K)
    eps_cert = min(eps_new, eps_old)
    pred_gain = max(0.0, eps_cert * d - 0.5 * L_D * eps_cert * eps_cert)
    return {
        "safe_descent_slope_d": round(d, 5),
        "L_D": round(L_D, 4),
        "L_K": round(L_K, 4),
        "eps_new_bound": round(eps_new, 5),
        "eps_old_bound": round(eps_old, 5),
        "eps_certified": round(eps_cert, 5),
        "predicted_gain": round(pred_gain, 5),
        "probe_l_old_drift": round(l_old1 - l_old0, 6),
    }


@torch.no_grad()
def generalized_eigen_subspace_recovery(
    H_prefix: torch.Tensor,
    H_value: torch.Tensor,
    reg: float = 1e-5,
) -> Dict[str, Any]:
    """NEON Theorem 3.1a(2) (generalized_eigen_subspace_recovery):
    Solve Sigma_V q_j = lam_j (Sigma_P + Sigma_V + reg I) q_j.
    lam_j -> 0 identifies pure-prefix axes; lam_j -> 1 identifies pure-value axes.
    """
    Hp = H_prefix.double() - H_prefix.double().mean(dim=0, keepdim=True)
    Hv = H_value.double() - H_value.double().mean(dim=0, keepdim=True)
    d = Hp.size(1)
    Sp = (Hp.t() @ Hp) / max(1, Hp.size(0) - 1)
    Sv = (Hv.t() @ Hv) / max(1, Hv.size(0) - 1)
    Stot = Sp + Sv + reg * torch.eye(d, dtype=torch.float64)

    # Symmetric whitening reduction: Stot^{-1/2} Sv Stot^{-1/2}
    evals_t, evecs_t = torch.linalg.eigh(Stot)
    inv_sqrt = evecs_t @ torch.diag(evals_t.clamp(min=1e-9).rsqrt()) @ evecs_t.t()
    M = inv_sqrt @ Sv @ inv_sqrt
    M = 0.5 * (M + M.t())
    lams, U = torch.linalg.eigh(M)  # ascending lam in [0, 1]
    # Generalized eigenvectors Q = Stot^{-1/2} U, column-normalized
    Q = inv_sqrt @ U
    Q = Q / Q.norm(dim=0, keepdim=True).clamp(min=1e-12)

    return {
        "eigenvalues": lams.float(),          # [d] ascending: 0=pure prefix, 1=pure value
        "eigenvectors": Q.float(),            # [d, d] columns q_j
        "n_pure_prefix_lt_02": int((lams < 0.2).sum().item()),
        "n_pure_value_gt_08": int((lams > 0.8).sum().item()),
        "n_mixed_02_08": int(((lams >= 0.2) & (lams <= 0.8)).sum().item()),
        "min_lam": float(lams.min().item()),
        "max_lam": float(lams.max().item()),
        "median_lam": float(lams.median().item()),
    }


@torch.no_grad()
def compute_channel_pruning_bounds(
    model: CCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
) -> List[Dict[str, Any]]:
    """NEON Theorem 7.2 (bounded_activation_global_pruning_bound):
    Rank all R * mode_rank = 72 rank-1 channels in mode_V / mode_U by their exact
    empirical upper bound on state perturbation:
      Delta_prune(r, k) = max_t |alpha_r(t) * tanh(V_{r,k}^T f_in(t) + bV_{r,k})| * ||U_{r,:,k}||_1
    """
    model.eval()
    emb_table = model.embed.all_embeddings()
    R, K_rank = model.R, model.cfg.mode_rank
    max_act = torch.zeros(R, K_rank)
    mean_act = torch.zeros(R, K_rank)
    total_steps = 0

    for ex in examples:
        ids = vocab.encode(ex.prompt) + vocab.encode(ex.target, add_eos=True)
        tok_t = torch.tensor(ids, dtype=torch.long)
        st = model.init_state(1, torch.device("cpu"))
        for t in range(len(ids)):
            x_t = emb_table[tok_t[t : t + 1]]
            # Replicate f_in & alpha exact read
            K, V, u = st["K"], st["V"], st["u"]
            ctrl_in = torch.cat([st["h"], x_t, st["z"]], dim=-1)
            alpha, _ = model._compute_routing(st["z"], tok_t[t : t + 1], st.get("prog_phase"))
            ctrl = model.mem_ctrl(ctrl_in)
            beta_r = F.softplus(ctrl[:, 4:5]) + 1.5
            q = F.normalize(model.mem_q(ctrl_in), dim=-1, eps=1e-6)
            K_norm = F.normalize(K, dim=-1, eps=1e-6)
            slot_active = (u > 1e-3).float()
            read_scores = beta_r * torch.bmm(K_norm, q.unsqueeze(-1)).squeeze(-1) + (slot_active - 1.0) * 1e4
            has_any = (slot_active.sum(dim=-1, keepdim=True) > 0).float()
            read_attn = F.softmax(read_scores, dim=-1) * has_any
            m_read = torch.bmm(read_attn.unsqueeze(1), V).squeeze(1)

            f_in = torch.cat([st["h"], x_t, m_read], dim=-1)
            mid = torch.tanh(torch.einsum("bi,rki->brk", f_in, model.mode_V) + model.mode_bV.unsqueeze(0))[0]  # [R, K]
            eff = (alpha[0].unsqueeze(-1) * mid).abs()  # [R, K]
            max_act = torch.maximum(max_act, eff)
            mean_act += eff
            total_steps += 1
            _, st, _ = model.step(x_t, st, tok_id=tok_t[t : t + 1])

    mean_act = mean_act / max(1, total_steps)
    u_l1 = model.mode_U.detach().abs().sum(dim=1)  # [R, K]
    u_l2 = model.mode_U.detach().norm(dim=1)       # [R, K]

    records: List[Dict[str, Any]] = []
    for r in range(R):
        for k in range(K_rank):
            bound = float((max_act[r, k] * u_l1[r, k]).item())
            records.append({
                "mode": r,
                "rank_idx": k,
                "pruning_l1_bound": round(bound, 6),
                "max_eff_act": round(float(max_act[r, k].item()), 6),
                "mean_eff_act": round(float(mean_act[r, k].item()), 6),
                "u_l1_norm": round(float(u_l1[r, k].item()), 6),
                "u_l2_norm": round(float(u_l2[r, k].item()), 6),
            })
    records.sort(key=lambda d: d["pruning_l1_bound"])
    return records


@torch.no_grad()
def reclaim_channels(
    model: CCCRNet,
    channels: Sequence[Tuple[int, int]],
    strategy: str,
    seed: int = 42,
) -> None:
    """Reclaim selected (mode, rank_idx) channels in mode_U / mode_V:
      - 'doubly_zeroed': u = 0, v = 0, bV = 0 (Theorem 7.3a: doubly_zeroed_slot_deadlock)
      - 'asymmetric'   : u = 0, v = nonzero random orthogonal/xavier, bV = small nonzero
                         (Theorem 7.3b & P5b: asymmetric_zero_perturbation_reactivation)
      - 'random_both'  : u != 0, v != 0 (control: breaks step-0 preservation!)
    """
    gen = torch.Generator().manual_seed(seed)
    in_dim = model.mode_V.size(2)
    d_h = model.mode_U.size(1)

    for r, k in channels:
        if strategy == "doubly_zeroed":
            model.mode_U.data[r, :, k].zero_()
            model.mode_V.data[r, k, :].zero_()
            model.mode_bV.data[r, k].zero_()
        elif strategy == "asymmetric":
            # Outgoing weights u = 0 => exact ZERO step-0 perturbation (u * tanh(v^T x) = 0)!
            # Incoming weights v != 0 => nonzero activation => strictly nonzero grad_u!
            model.mode_U.data[r, :, k].zero_()
            v_init = torch.randn(in_dim, generator=gen) * (1.2 / math.sqrt(in_dim))
            model.mode_V.data[r, k, :].copy_(v_init)
            model.mode_bV.data[r, k].fill_(0.15)
        elif strategy == "random_both":
            u_init = torch.randn(d_h, generator=gen) * (0.8 / math.sqrt(d_h))
            v_init = torch.randn(in_dim, generator=gen) * (1.2 / math.sqrt(in_dim))
            model.mode_U.data[r, :, k].copy_(u_init)
            model.mode_V.data[r, k, :].copy_(v_init)
            model.mode_bV.data[r, k].fill_(0.15)
        else:
            raise ValueError(f"Unknown reclamation strategy: {strategy}")
