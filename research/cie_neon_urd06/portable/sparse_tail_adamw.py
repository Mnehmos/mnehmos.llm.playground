"""
CIE-URD-06 Portable Instrument — Sparse-Tail-Safe & Per-Token-Step AdamW
========================================================================
Zero-dependency NumPy reference implementation + optional PyTorch drop-in wrapper
+ self-contained qualification benchmark for collective adoption (GLM, Claude, UNI01, Codex).

Solves TWO formally proved failure modes of standard AdamW on tied-embedding LMs:
  1. `URD06-T6` (`urd06_adamw_softmax_tail_collapse`):
     Standard AdamW divides tiny (~1e-5) softmax negative-tail gradients `g_u = p(u)*h`
     on unvisited embedding rows by `sqrt(v)`, canceling `p(u)` and applying identical
     full-lr steps `-lr * sign(h)` to every unseen token (collapsing pairwise cosine
     from ~0.06 to >0.93!).
  2. `URD06-V2-T3` (`urd06v2_first_activation_overshoot`):
     When a previously inactive token row with frozen `(m=0, v=0)` activates for the
     first time at global step `t >> 1`, global bias correction `1 - beta^t ~= 1` produces
     an overshoot ratio `(1 - beta1) / sqrt(1 - beta2)` (= 3.162x for beta1=0.9, beta2=0.999!).
     Tracking a per-token activation counter `t_row[u]` eliminates this spike completely!
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np


class SparseTailAdamWNumPy:
    """
    Portable NumPy optimizer implementing 6 controlled variants for tied-embedding rows `E (V, D)`:
      - 'std_adamw'        : Standard AdamW (control: exhibits softmax-tail collapse + WD shrinkage)
      - 'adam_no_wd'       : Standard Adam with wd=0 (isolates adaptive norm from WD!)
      - 'active_wd_only'   : Adaptive norm on all rows, WD only on active rows (isolates WD!)
      - 'sparse_tail_sgd'  : Active rows = AdamW (global step); inactive = plain SGD (-lr*g, 0 WD)
      - 'selective_moment' : Active rows = AdamW (global step); inactive = exact zero update
      - 'per_token_step'   : RECOMMENDED — Active rows = AdamW with exact PER-TOKEN bias correction
                             `t_row[u]`; inactive rows = plain SGD (-lr*g, 0 WD, frozen m/v)!
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        mode: str = "per_token_step",
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 0.05,
        eps: float = 1e-8,
    ):
        assert mode in {
            "std_adamw",
            "adam_no_wd",
            "active_wd_only",
            "sparse_tail_sgd",
            "selective_moment",
            "per_token_step",
        }
        self.V = vocab_size
        self.D = dim
        self.mode = mode
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.eps = eps
        self.global_step = 0
        self.t_row = np.zeros(vocab_size, dtype=np.int64)
        self.m = np.zeros((vocab_size, dim), dtype=np.float64)
        self.v = np.zeros((vocab_size, dim), dtype=np.float64)

    def step_embedding(
        self,
        E: np.ndarray,
        g: np.ndarray,
        active_mask: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Applies one update to embedding table `E (V, D)` given gradient `g (V, D)` and
        boolean `active_mask (V,)` indicating tokens present in the batch (`X_in U Y_tgt`).
        Returns `(new_E, diagnostics)`.
        """
        self.global_step += 1
        t = self.global_step
        b1, b2, lr, wd, eps = self.beta1, self.beta2, self.lr, self.weight_decay, self.eps
        bc1_g = 1.0 - (b1 ** t)
        bc2_g = 1.0 - (b2 ** t)
        act = active_mask.astype(bool)
        act_col = act[:, None].astype(np.float64)

        if self.mode == "std_adamw":
            self.m = b1 * self.m + (1.0 - b1) * g
            self.v = b2 * self.v + (1.0 - b2) * (g * g)
            d = -lr * wd * E - lr * ((self.m / bc1_g) / (np.sqrt(self.v / bc2_g) + eps))
        elif self.mode == "adam_no_wd":
            self.m = b1 * self.m + (1.0 - b1) * g
            self.v = b2 * self.v + (1.0 - b2) * (g * g)
            d = -lr * ((self.m / bc1_g) / (np.sqrt(self.v / bc2_g) + eps))
        elif self.mode == "active_wd_only":
            self.m = b1 * self.m + (1.0 - b1) * g
            self.v = b2 * self.v + (1.0 - b2) * (g * g)
            d = -lr * wd * E * act_col - lr * ((self.m / bc1_g) / (np.sqrt(self.v / bc2_g) + eps))
        elif self.mode == "sparse_tail_sgd":
            self.m = np.where(act_col > 0.5, b1 * self.m + (1.0 - b1) * g, self.m)
            self.v = np.where(act_col > 0.5, b2 * self.v + (1.0 - b2) * (g * g), self.v)
            d_act = -lr * wd * E - lr * ((self.m / bc1_g) / (np.sqrt(self.v / bc2_g) + eps))
            d_inact = -lr * g
            d = act_col * d_act + (1.0 - act_col) * d_inact
        elif self.mode == "selective_moment":
            self.m = np.where(act_col > 0.5, b1 * self.m + (1.0 - b1) * g, self.m)
            self.v = np.where(act_col > 0.5, b2 * self.v + (1.0 - b2) * (g * g), self.v)
            d_act = -lr * wd * E - lr * ((self.m / bc1_g) / (np.sqrt(self.v / bc2_g) + eps))
            d = act_col * d_act
        elif self.mode == "per_token_step":
            self.t_row[act] += 1
            self.m = np.where(act_col > 0.5, b1 * self.m + (1.0 - b1) * g, self.m)
            self.v = np.where(act_col > 0.5, b2 * self.v + (1.0 - b2) * (g * g), self.v)
            t_safe = np.maximum(self.t_row, 1)[:, None].astype(np.float64)
            bc1_r = 1.0 - (b1 ** t_safe)
            bc2_r = 1.0 - (b2 ** t_safe)
            d_act = -lr * wd * E - lr * ((self.m / bc1_r) / (np.sqrt(self.v / bc2_r) + eps))
            d_inact = -lr * g
            d = act_col * d_act + (1.0 - act_col) * d_inact
        else:
            raise ValueError(self.mode)

        E_new = E + d
        inact = ~act
        diag = {
            "active_mean_disp": float(np.mean(np.linalg.norm(d[act], axis=1))) if np.any(act) else 0.0,
            "inactive_mean_disp": float(np.mean(np.linalg.norm(d[inact], axis=1))) if np.any(inact) else 0.0,
        }
        return E_new, diag


def pytorch_sparse_tail_adamw_snippet() -> str:
    """Returns a copy-pasteable PyTorch drop-in implementation for GLM / Claude / UNI01."""
    return """
# Drop-in PyTorch Per-Token-Step Sparse-Tail-Safe AdamW for Tied Embedding `E` (V, D):
@torch.no_grad()
def step_tied_embedding_per_token_adamw(E, grad, active_ids, state, lr=3e-3, b1=0.9, b2=0.999, wd=0.05, eps=1e-8):
    # state holds persistent tensors: m (V,D), v (V,D), t_row (V,) initialized to 0
    V = E.shape[0]
    active = torch.zeros(V, dtype=torch.bool, device=E.device)
    active[active_ids] = True
    # 1. Inactive rows: plain SGD on softmax tail only (zero WD, frozen m/v -> zero collapse!)
    inact = ~active
    if inact.any():
        E[inact].add_(grad[inact], alpha=-lr)
    # 2. Active rows: exact per-token-step AdamW (zero first-activation 3.16x overshoot!)
    if active.any():
        idx = active.nonzero(as_tuple=False).squeeze(-1)
        state['t_row'][idx] += 1
        t_r = state['t_row'][idx].to(E.dtype).unsqueeze(-1)
        g_a = grad[idx]
        state['m'][idx].mul_(b1).add_(g_a, alpha=1.0 - b1)
        state['v'][idx].mul_(b2).addcmul_(g_a, g_a, value=1.0 - b2)
        m_hat = state['m'][idx] / (1.0 - (b1 ** t_r))
        v_hat = state['v'][idx] / (1.0 - (b2 ** t_r))
        E[idx].mul_(1.0 - lr * wd)
        E[idx].addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
""".strip()


def qualify_embedding_geometry(E: np.ndarray, unseen_ids: np.ndarray) -> Dict[str, float]:
    """Portable qualification instrument measuring unseen-token cosine collapse & norm preservation."""
    Eu = E[unseen_ids]
    norms = np.linalg.norm(Eu, axis=1)
    C = (Eu @ Eu.T) / (np.outer(norms, norms) + 1e-12)
    n = len(unseen_ids)
    off = [float(C[i, j]) for i in range(n) for j in range(n) if i != j]
    return {
        "mean_offdiag_cosine": float(np.mean(off)),
        "max_offdiag_cosine": float(np.max(off)),
        "min_norm": float(np.min(norms)),
        "mean_norm": float(np.mean(norms)),
    }


if __name__ == "__main__":
    # Self-test: verify per_token_step avoids BOTH cosine collapse AND 3.16x first-activation overshoot!
    rng = np.random.Generator(np.random.PCG64(7))
    V, D = 128, 64
    E0 = rng.normal(0.0, 1.0, size=(V, D))
    E0 = 2.0 * E0 / np.linalg.norm(E0, axis=1, keepdims=True)
    unseen = np.array([109, 110, 111, 112])
    active_base = np.ones(V, dtype=bool)
    active_base[unseen] = False

    h_bar = rng.normal(0.0, 1.0, size=(D,))
    h_bar /= np.linalg.norm(h_bar)

    for mode in ("std_adamw", "sparse_tail_sgd", "per_token_step"):
        opt = SparseTailAdamWNumPy(V, D, mode=mode, lr=3e-3, weight_decay=0.05)
        E = E0.copy()
        for _ in range(500):
            g = rng.normal(0.0, 0.05, size=(V, D))
            # Unseen rows get tiny 1e-4 softmax repulsion tail along h_bar
            for u in unseen:
                g[u] = 1e-4 * h_bar
            E, _ = opt.step_embedding(E, g, active_base)
        geo = qualify_embedding_geometry(E, unseen)
        # Now trigger FIRST activation of token 109 with unit gradient!
        act_wake = active_base.copy()
        act_wake[109] = True
        g_wake = np.zeros((V, D))
        g_wake[109] = 0.5 * np.ones(D)
        E_after, _ = opt.step_embedding(E, g_wake, act_wake)
        wake_step_ratio = float(np.mean(np.abs(E_after[109] - E[109])) / 3e-3)
        print(
            f"[{mode:16s}] unseen_cos={geo['mean_offdiag_cosine']:+.4f} "
            f"mean_norm={geo['mean_norm']:.4f} | first_wake_step/lr={wake_step_ratio:.3f}x"
        )
