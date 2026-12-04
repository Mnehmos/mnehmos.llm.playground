"""Leak-free training and evaluation utilities for Experiment C & D (NeuralMathSubspace + CanonicalCCCRNet).

Training supervision for the recurrent linguistic perception head (`role_head`, `intent_head`)
is derived STRICTLY from `train`-split examples. At validation and sealed evaluation time,
the model receives ONLY raw `prompt_ids` — zero metadata, zero parser, zero external solver.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .benchmarks import Example
from .model import CanonicalCCCRNet, NeuralMathSubspace
from .vocab import DIGITS, Vocabulary


INTENT_MAP = {
    "math_known": 0,
    "math_infer": 0,
    "math_ambig": 0,
    "math_unsup": 0,
    "math_conv": 0,
    "comp_twice": 1,
    "comp_nested": 2,
    "comp_varbind": 3,
    "comp_recur": 4,
    "comp_cond": 5,
    "comp_explain": 6,
    "comp_revise": 7,
}


def build_train_perception_targets(
    ex: Example, vocab: Vocabulary
) -> Tuple[List[int], List[int], int]:
    """Build per-token role targets & intent label STRICTLY for train-split supervision.

    Role vocabulary:
      0: none
      1: obs_pred
      2: obs_x_end   (last digit of an observation input x)
      3: obs_y_end   (last digit of an observation output y)
      4: query_pred
      5: query_x_end (last digit of query operand)
      6: comp_new_pred
      7: comp_p1
      8: comp_p2
      9: recur_k_end (last digit of recurrence step count)
    """
    p_ids = vocab.encode(ex.prompt)
    toks = [vocab.tokens[i] for i in p_ids]
    roles = [0] * len(p_ids)
    intent = INTENT_MAP[ex.task_family]
    m = ex.meta

    # Find spans of numbers in token list: list of (start_idx, end_idx, int_val)
    num_spans: List[Tuple[int, int, int]] = []
    i = 0
    while i < len(toks):
        if toks[i] == "neg" and i + 1 < len(toks) and toks[i + 1] in DIGITS:
            s = i
            i += 1
            ds = ""
            while i < len(toks) and toks[i] in DIGITS:
                ds += toks[i]
                i += 1
            num_spans.append((s, i - 1, -int(ds)))
        elif toks[i] in DIGITS:
            s = i
            ds = ""
            while i < len(toks) and toks[i] in DIGITS:
                ds += toks[i]
                i += 1
            num_spans.append((s, i - 1, int(ds)))
        else:
            i += 1

    # Label according to task_family using train-split meta
    if ex.task_family in ("math_known", "math_infer", "math_ambig", "math_unsup", "math_conv"):
        pred = m["pred"]
        obs = m.get("obs", [])
        if not obs and "xs" in m:
            a, b = m["a"], m["b"]
            obs = [(x, a * x + b) for x in m["xs"]]
        # Mark predicate occurrences: last occurrence is query_pred, earlier are obs_pred
        pred_pos = [idx for idx, t in enumerate(toks) if t == pred]
        for pi in pred_pos[:-1]:
            roles[pi] = 1
        if pred_pos:
            roles[pred_pos[-1]] = 4
        # Mark observation (x, y) number spans and final query_x span
        n_obs = len(obs)
        for k in range(min(n_obs, len(num_spans) // 2)):
            roles[num_spans[2 * k][1]] = 2
            roles[num_spans[2 * k + 1][1]] = 3
        if num_spans:
            roles[num_spans[-1][1]] = 5

    elif ex.task_family == "comp_twice":
        base_p = m["base_pred"]
        new_p = m["new_pred"]
        new_pos = [idx for idx, t in enumerate(toks) if t == new_p]
        base_pos = [idx for idx, t in enumerate(toks) if t == base_p]
        if new_pos:
            roles[new_pos[0]] = 6
            roles[new_pos[-1]] = 4
        if base_pos:
            roles[base_pos[0]] = 7
        if num_spans:
            roles[num_spans[-1][1]] = 5

    elif ex.task_family == "comp_nested":
        p1, p2, new_p = m["p1"], m["p2"], m["new_pred"]
        new_pos = [idx for idx, t in enumerate(toks) if t == new_p]
        p1_pos = [idx for idx, t in enumerate(toks) if t == p1]
        p2_pos = [idx for idx, t in enumerate(toks) if t == p2]
        if new_pos:
            roles[new_pos[0]] = 6
            roles[new_pos[-1]] = 4
        if p1_pos:
            roles[p1_pos[0]] = 7
        if p2_pos:
            roles[p2_pos[0]] = 8
        if num_spans:
            roles[num_spans[-1][1]] = 5

    elif ex.task_family == "comp_varbind":
        p1, p2 = m["p1"], m["p2"]
        p1_pos = [idx for idx, t in enumerate(toks) if t == p1]
        p2_pos = [idx for idx, t in enumerate(toks) if t == p2]
        if p1_pos:
            roles[p1_pos[0]] = 7
        if p2_pos:
            roles[p2_pos[0]] = 8
        if num_spans:
            roles[num_spans[0][1]] = 5

    elif ex.task_family == "comp_recur":
        p1 = m["p1"]
        p1_pos = [idx for idx, t in enumerate(toks) if t == p1]
        if p1_pos:
            roles[p1_pos[0]] = 7
        if len(num_spans) >= 2:
            roles[num_spans[0][1]] = 9  # steps k
            roles[num_spans[1][1]] = 5  # starting x

    elif ex.task_family == "comp_cond":
        p1, p2 = m["p1"], m["p2"]
        p1_pos = [idx for idx, t in enumerate(toks) if t == p1]
        p2_pos = [idx for idx, t in enumerate(toks) if t == p2]
        if p1_pos:
            roles[p1_pos[0]] = 7
        if p2_pos:
            roles[p2_pos[0]] = 8
        if num_spans:
            roles[num_spans[-1][1]] = 5

    elif ex.task_family == "comp_explain":
        pred = m["pred"]
        pred_pos = [idx for idx, t in enumerate(toks) if t == pred]
        for pi in pred_pos[:-1]:
            roles[pi] = 1
        if pred_pos:
            roles[pred_pos[-1]] = 4
        for k in range(len(num_spans) // 2):
            roles[num_spans[2 * k][1]] = 2
            roles[num_spans[2 * k + 1][1]] = 3

    elif ex.task_family == "comp_revise":
        base_p = m["base_pred"]
        new_p = m["new_pred"]
        base_pos = [idx for idx, t in enumerate(toks) if t == base_p]
        new_pos = [idx for idx, t in enumerate(toks) if t == new_p]
        for pi in base_pos[:-1]:
            roles[pi] = 1
        if base_pos:
            roles[base_pos[-1]] = 7
        if new_pos:
            roles[new_pos[0]] = 6
            roles[new_pos[-1]] = 4
        # First 4 numbers are 2 observation pairs, last number is query_x
        if len(num_spans) >= 5:
            roles[num_spans[0][1]] = 2
            roles[num_spans[1][1]] = 3
            roles[num_spans[2][1]] = 2
            roles[num_spans[3][1]] = 3
            roles[num_spans[-1][1]] = 5

    return p_ids, roles, intent


def train_math_perception(
    math_sub: NeuralMathSubspace,
    train_examples: Sequence[Example],
    vocab: Vocabulary,
    updates: int = 350,
    batch_size: int = 32,
    lr: float = 4e-3,
    seed: int = 202,
) -> Dict[str, Any]:
    """Train ONLY the recurrent neural perception weights of NeuralMathSubspace on train_examples."""
    device = next(math_sub.parameters()).device
    # Freeze shared embed so canonical core conversational competence is 100% preserved!
    train_params = [
        p for n, p in math_sub.named_parameters() if p.requires_grad and not n.startswith("embed.")
    ]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-4)
    rng = random.Random(seed)
    prepped = [build_train_perception_targets(ex, vocab) for ex in train_examples]

    losses: List[float] = []
    for step in range(1, updates + 1):
        mb = rng.sample(prepped, min(batch_size, len(prepped)))
        max_len = max(len(x[0]) for x in mb)
        B = len(mb)
        tok_t = torch.full((B, max_len), vocab.pad_id, dtype=torch.long, device=device)
        role_t = torch.full((B, max_len), -100, dtype=torch.long, device=device)
        int_t = torch.zeros(B, dtype=torch.long, device=device)
        lens_t = torch.zeros(B, dtype=torch.long, device=device)

        for i, (pids, rls, it) in enumerate(mb):
            L = len(pids)
            tok_t[i, :L] = torch.tensor(pids, dtype=torch.long, device=device)
            role_t[i, :L] = torch.tensor(rls, dtype=torch.long, device=device)
            int_t[i] = it
            lens_t[i] = L

        math_sub.train()
        opt.zero_grad(set_to_none=True)
        r_logits, i_logits, _, _ = math_sub.forward_perception(tok_t, lengths=lens_t)
        # Weight non-zero roles higher so sparse predicate/number tags sharpen quickly
        w = torch.ones(math_sub.NUM_TOKEN_ROLES, device=device)
        w[1:] = 3.5
        loss_r = F.cross_entropy(
            r_logits.reshape(-1, math_sub.NUM_TOKEN_ROLES),
            role_t.reshape(-1),
            weight=w,
            ignore_index=-100,
        )
        loss_i = F.cross_entropy(i_logits, int_t)
        loss = loss_r + loss_i
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        if step % 50 == 0 or step == updates:
            losses.append(float(loss.item()))

    return {"updates": updates, "final_loss": losses[-1] if losses else 0.0, "loss_curve": losses}


def train_domain_router(
    canonical: CanonicalCCCRNet,
    conv_train: Sequence[Example],
    math_train: Sequence[Example],
    vocab: Vocabulary,
    updates: int = 180,
    batch_size: int = 32,
    lr: float = 4e-3,
    seed: int = 303,
) -> Dict[str, Any]:
    """Train `domain_router` jointly with `math_sub` (while keeping `core` 100% frozen -> 100% retention!)."""
    device = next(canonical.parameters()).device
    # Allow math_sub perception (not embed, not core!) + domain_router to cleanly separate conv vs math
    params = list(canonical.domain_router.parameters()) + [
        p for n, p in canonical.math_sub.named_parameters() if p.requires_grad and not n.startswith("embed.")
    ]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = random.Random(seed)

    conv_pool = [(vocab.encode(ex.prompt), 0) for ex in conv_train if ex.task_family != "math_conv"]
    math_pool = [build_train_perception_targets(ex, vocab) for ex in math_train]

    last_loss = 0.0
    for _step in range(1, updates + 1):
        half = batch_size // 2
        mb_c = rng.sample(conv_pool, min(half, len(conv_pool)))
        mb_m = rng.sample(math_pool, min(half, len(math_pool)))

        # Batch both domains cleanly with exact unpadded lengths
        all_seqs = [x[0] for x in mb_c] + [x[0] for x in mb_m]
        y_dom = [0] * len(mb_c) + [1] * len(mb_m)
        max_len = max(len(s) for s in all_seqs)
        B = len(all_seqs)
        tok_t = torch.full((B, max_len), vocab.pad_id, dtype=torch.long, device=device)
        lens_t = torch.zeros(B, dtype=torch.long, device=device)
        for i, s in enumerate(all_seqs):
            tok_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            lens_t[i] = len(s)
        y_dom_t = torch.tensor(y_dom, dtype=torch.long, device=device)

        # Keep math role/intent loss active on the math half so math perception stays razor-sharp!
        role_t = torch.full((len(mb_m), max_len), -100, dtype=torch.long, device=device)
        int_t = torch.zeros(len(mb_m), dtype=torch.long, device=device)
        for i, (pids, rls, it) in enumerate(mb_m):
            role_t[i, : len(pids)] = torch.tensor(rls, dtype=torch.long, device=device)
            int_t[i] = it

        opt.zero_grad(set_to_none=True)
        r_logits, i_logits, _, last_hz = canonical.math_sub.forward_perception(tok_t, lengths=lens_t)
        d_logits = canonical.domain_router(last_hz)
        loss_dom = F.cross_entropy(d_logits, y_dom_t)

        w = torch.ones(canonical.math_sub.NUM_TOKEN_ROLES, device=device)
        w[1:] = 3.5
        loss_r = F.cross_entropy(
            r_logits[len(mb_c) :].reshape(-1, canonical.math_sub.NUM_TOKEN_ROLES),
            role_t.reshape(-1),
            weight=w,
            ignore_index=-100,
        )
        loss_i = F.cross_entropy(i_logits[len(mb_c) :], int_t)
        loss = loss_dom + loss_r + loss_i
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = float(loss.item())

    return {"updates": updates, "final_loss": last_loss}


@torch.no_grad()
def evaluate_canonical_math(
    canonical: CanonicalCCCRNet,
    examples: Sequence[Example],
    vocab: Vocabulary,
    use_router: bool = True,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Evaluate CanonicalCCCRNet free-running on Experiment C or D (raw prompt_ids ONLY!)."""
    canonical.eval()
    total = len(examples)
    exact = 0
    routed_math = 0
    per_fam: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "exact": 0})
    preds: List[Dict[str, Any]] = []

    for ex in examples:
        p_ids = vocab.encode(ex.prompt)
        if use_router:
            gen_ids, tr = canonical.respond_free_running(p_ids, eos_id=vocab.eos_id, persist_inferred=False)
            if tr.get("routed_domain") == "math_subspace":
                routed_math += 1
        else:
            gen_ids, tr = canonical.math_sub.infer_and_generate(p_ids, persist_inferred=False)
            routed_math += 1

        pred_str = vocab.decode(gen_ids).strip()
        target_str = vocab.decode(vocab.encode(ex.target)).strip()
        ok = pred_str == target_str
        exact += int(ok)
        per_fam[ex.task_family]["n"] += 1
        per_fam[ex.task_family]["exact"] += int(ok)
        if return_predictions:
            preds.append({
                "uid": ex.uid,
                "family": ex.task_family,
                "prompt": ex.prompt,
                "target": target_str,
                "prediction": pred_str,
                "exact": ok,
                "trace_status": tr.get("status"),
                "routed_domain": tr.get("routed_domain", "direct"),
            })

    out: Dict[str, Any] = {
        "n": total,
        "exact_accuracy": exact / max(1, total),
        "routed_math_rate": routed_math / max(1, total),
        "per_family": {k: {"n": v["n"], "exact": v["exact"] / max(1, v["n"])} for k, v in per_fam.items()},
    }
    if return_predictions:
        out["predictions"] = preds
    return out
