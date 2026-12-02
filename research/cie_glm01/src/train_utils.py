"""Training, batching, gradient-conflict measurement, and PCGrad utilities for CIE-GLM01."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .benchmarks import Example
from .model import CCCRNet
from .vocab import Vocabulary


@dataclass
class EncodedBatch:
    inp_ids: torch.Tensor       # [B, T]
    tgt_ids: torch.Tensor       # [B, T] (-100 where ignored)
    prefix_mask: torch.Tensor   # [B, T] bool: syntactic prefix positions
    value_mask: torch.Tensor    # [B, T] bool: semantic answer-value positions
    prompt_lens: List[int]
    examples: List[Example]


def collate_examples(examples: Sequence[Example], vocab: Vocabulary, device: torch.device) -> EncodedBatch:
    """Encode prompt + target pairs into teacher-forced next-token tensors with phase masks."""
    seqs_in: List[List[int]] = []
    seqs_tg: List[List[int]] = []
    p_masks: List[List[bool]] = []
    v_masks: List[List[bool]] = []
    prompt_lens: List[int] = []

    for ex in examples:
        p_ids = vocab.encode(ex.prompt)
        t_ids = vocab.encode(ex.target, add_eos=True)
        pref_ids = vocab.encode(ex.prefix_tokens) if ex.prefix_tokens else []
        val_ids = vocab.encode(ex.answer_value) if ex.answer_value else []

        full = p_ids + t_ids
        inp = full[:-1]
        tg = [-100] * (len(p_ids) - 1) + t_ids

        pm = [False] * len(tg)
        vm = [False] * len(tg)
        ans_start = len(p_ids) - 1
        pref_len = min(len(pref_ids), len(t_ids))
        for i in range(pref_len):
            pm[ans_start + i] = True
        val_start = ans_start + pref_len
        val_len = min(len(val_ids), max(0, len(t_ids) - pref_len))
        for i in range(val_len):
            vm[val_start + i] = True

        seqs_in.append(inp)
        seqs_tg.append(tg)
        p_masks.append(pm)
        v_masks.append(vm)
        prompt_lens.append(len(p_ids))

    max_len = max(len(s) for s in seqs_in)
    B = len(examples)
    inp_t = torch.full((B, max_len), vocab.pad_id, dtype=torch.long, device=device)
    tg_t = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    pm_t = torch.zeros((B, max_len), dtype=torch.bool, device=device)
    vm_t = torch.zeros((B, max_len), dtype=torch.bool, device=device)

    for i in range(B):
        L = len(seqs_in[i])
        inp_t[i, :L] = torch.tensor(seqs_in[i], dtype=torch.long, device=device)
        tg_t[i, :L] = torch.tensor(seqs_tg[i], dtype=torch.long, device=device)
        pm_t[i, :L] = torch.tensor(p_masks[i], dtype=torch.bool, device=device)
        vm_t[i, :L] = torch.tensor(v_masks[i], dtype=torch.bool, device=device)

    return EncodedBatch(
        inp_ids=inp_t,
        tgt_ids=tg_t,
        prefix_mask=pm_t,
        value_mask=vm_t,
        prompt_lens=prompt_lens,
        examples=list(examples),
    )


def compute_phased_losses(
    logits: torch.Tensor,
    batch: EncodedBatch,
    value_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total_loss, prefix_loss, value_loss)."""
    V = logits.size(-1)
    per_tok = F.cross_entropy(
        logits.reshape(-1, V),
        batch.tgt_ids.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(batch.tgt_ids.shape)

    valid = batch.tgt_ids != -100
    pm = batch.prefix_mask & valid
    vm = batch.value_mask & valid

    prefix_loss = per_tok[pm].mean() if pm.any() else torch.tensor(0.0, device=logits.device)
    value_loss = per_tok[vm].mean() if vm.any() else torch.tensor(0.0, device=logits.device)

    if value_weight == 1.0:
        total_loss = per_tok[valid].mean()
    else:
        weights = torch.where(vm, torch.full_like(per_tok, value_weight), torch.ones_like(per_tok))
        total_loss = (per_tok[valid] * weights[valid]).sum() / weights[valid].sum().clamp(min=1.0)

    return total_loss, prefix_loss, value_loss


def measure_gradient_conflict(
    model: CCCRNet,
    batch: EncodedBatch,
) -> Dict[str, float]:
    """Measure cosine similarity between prefix-generation gradients and value-retrieval gradients."""
    model.zero_grad(set_to_none=True)
    logits, _ = model.forward_sequence(batch.inp_ids)
    _, prefix_loss, value_loss = compute_phased_losses(logits, batch)

    params = [p for p in model.parameters() if p.requires_grad]
    g_pref = torch.autograd.grad(prefix_loss, params, retain_graph=True, allow_unused=True)
    g_val = torch.autograd.grad(value_loss, params, retain_graph=False, allow_unused=True)

    flat_p, flat_v = [], []
    for gp, gv in zip(g_pref, g_val):
        if gp is not None and gv is not None:
            flat_p.append(gp.detach().reshape(-1))
            flat_v.append(gv.detach().reshape(-1))
    if not flat_p:
        return {"prefix_value_grad_cos": 0.0, "prefix_grad_norm": 0.0, "value_grad_norm": 0.0}

    vp = torch.cat(flat_p)
    vv = torch.cat(flat_v)
    np_ = float(vp.norm().item())
    nv_ = float(vv.norm().item())
    cos = float(torch.dot(vp, vv).item() / (np_ * nv_ + 1e-8))
    model.zero_grad(set_to_none=True)
    return {
        "prefix_value_grad_cos": cos,
        "prefix_grad_norm": np_,
        "value_grad_norm": nv_,
        "prefix_loss": float(prefix_loss.item()),
        "value_loss": float(value_loss.item()),
    }


def train_step(
    model: CCCRNet,
    optimizer: torch.optim.Optimizer,
    batch: EncodedBatch,
    value_weight: float = 1.0,
    ortho_weight: float = 0.0,
    use_pcgrad: bool = False,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Single gradient update, optionally with PCGrad conflict projection & orthogonality reg."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits, _ = model.forward_sequence(batch.inp_ids)
    total_loss, prefix_loss, value_loss = compute_phased_losses(logits, batch, value_weight=value_weight)
    ortho = model.orthogonality_loss() if ortho_weight > 0 else torch.tensor(0.0, device=logits.device)

    if use_pcgrad and prefix_loss.requires_grad and value_loss.requires_grad:
        # Include remaining valid tokens ('.', '<eos>') with prefix loss so stop tokens never drop out!
        V = logits.size(-1)
        per_tok = F.cross_entropy(logits.reshape(-1, V), batch.tgt_ids.reshape(-1), ignore_index=-100, reduction="none").reshape(batch.tgt_ids.shape)
        valid = batch.tgt_ids != -100
        non_val = valid & (~batch.value_mask)
        struct_loss = per_tok[non_val].mean() if non_val.any() else prefix_loss
        params = [p for p in model.parameters() if p.requires_grad]
        g_pref = torch.autograd.grad(struct_loss, params, retain_graph=True, allow_unused=True)
        g_val_tot = torch.autograd.grad(
            value_weight * value_loss + ortho_weight * ortho, params, retain_graph=False, allow_unused=True
        )
        dot = 0.0
        vv = 0.0
        for gp, gv in zip(g_pref, g_val_tot):
            if gp is not None and gv is not None:
                dot += float(torch.sum(gp * gv).item())
                vv += float(torch.sum(gv * gv).item())
        for p, gp, gv in zip(params, g_pref, g_val_tot):
            if gp is None and gv is None:
                continue
            gp_eff = torch.zeros_like(p) if gp is None else gp
            gv_eff = torch.zeros_like(p) if gv is None else gv
            if dot < 0.0 and vv > 1e-12:
                gp_eff = gp_eff - (dot / (vv + 1e-12)) * gv_eff
            p.grad = (gp_eff + gv_eff).detach()
    else:
        loss = total_loss + ortho_weight * ortho
        loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {
        "total_loss": float(total_loss.item()),
        "prefix_loss": float(prefix_loss.item()),
        "value_loss": float(value_loss.item()),
        "ortho_loss": float(ortho.item()),
    }


def sample_minibatch(examples: Sequence[Example], batch_size: int, rng: random.Random) -> List[Example]:
    if len(examples) <= batch_size:
        return list(examples)
    return rng.sample(list(examples), batch_size)
