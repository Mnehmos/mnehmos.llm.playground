"""CIE-M01 models: decoder-only pre-LN transformer (arm T), looped/shared-block
transformer (arm L), optional Abacus-style digit-index embeddings (+D).

All weights are randomly initialised (normal(0, 0.02), zero biases, unit LN);
no hand-set weights, no pretrained weights, no supplied feature bases.
RoPE positions are computed, not learned (no parameters).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import VOCAB_SIZE, DIGIT_IDS, BOS, SEP, EOS, PAD, MAX_A

DIGIT_MAX = 64  # digit-index table size (index 0 = not a digit)


@dataclass
class Config:
    arm: str = "T"          # "T" or "L"
    d_model: int = 96
    n_layer: int = 4        # distinct blocks (T); must be 1 for L
    n_loop: int = 1         # times the block stack is applied (L: K)
    n_head: int = 2
    ffn_mult: int = 4
    digit: bool = False     # +D arm
    digit_offset_max: int = 20  # Abacus random offset during training
    rope_base: float = 10000.0

    def to_dict(self):
        return asdict(self)


def rope_cache(T, hd, base, device):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)  # T, hd/2
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    # x: B,H,T,hd ; cos/sin: T,hd/2
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.nh = cfg.n_head
        self.hd = d // cfg.n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, cfg.ffn_mult * d)
        self.fc2 = nn.Linear(cfg.ffn_mult * d, d)

    def forward(self, x, cos, sin, cache=None):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        causal = q.shape[2] == k.shape[2] and q.shape[2] > 1
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        x = x + self.fc2(F.gelu(self.fc(self.ln2(x))))
        return x


class MathLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.arm == "L":
            assert cfg.n_layer == 1
        self.cfg = cfg
        self.tok = nn.Embedding(VOCAB_SIZE, cfg.d_model)
        self.dig = nn.Embedding(DIGIT_MAX, cfg.d_model) if cfg.digit else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.apply(self._init)
        # head is tied to self.tok (no extra parameters)
        self.register_buffer("digit_mask", torch.zeros(VOCAB_SIZE, dtype=torch.bool), persistent=False)
        self.digit_mask[list(DIGIT_IDS)] = True

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def digit_index(self, idx, offset=None):
        """Position of each digit inside its run of digits (1-based, from the
        most significant digit), 0 elsewhere; vectorised cumulative count."""
        isd = self.digit_mask[idx].long()
        cs = isd.cumsum(1)
        reset = torch.where(isd == 0, cs, torch.zeros_like(cs))
        reset = torch.cummax(reset, dim=1).values
        di = (cs - reset) * isd
        if offset is not None:
            di = torch.where(di > 0, di + offset[:, None], di)
        return di.clamp(max=DIGIT_MAX - 1)

    def embed(self, idx, digit_idx):
        x = self.tok(idx)
        if self.dig is not None:
            x = x + self.dig(digit_idx)
        return x

    def body(self, x, start, caches=None):
        T = x.shape[1]
        hd = self.cfg.d_model // self.cfg.n_head
        cos, sin = rope_cache(start + T, hd, self.cfg.rope_base, x.device)
        cos, sin = cos[start:], sin[start:]
        j = 0
        for _ in range(self.cfg.n_loop):
            for b in self.blocks:
                x = b(x, cos, sin, None if caches is None else caches[j])
                j += 1
        return self.ln_f(x)

    def forward(self, idx, train_offset=False):
        offset = None
        if self.dig is not None and train_offset and self.cfg.digit_offset_max > 0:
            offset = torch.randint(0, self.cfg.digit_offset_max + 1, (idx.shape[0],), device=idx.device)
        di = self.digit_index(idx, offset) if self.dig is not None else None
        h = self.body(self.embed(idx, di), 0)
        return h @ self.tok.weight.t()

    @torch.no_grad()
    def greedy(self, q_ids, max_new=MAX_A + 1):
        """q_ids: B x T LongTensor of equal-length prompts '<bos> q <sep>'.
        Returns list of generated id lists (without EOS)."""
        B, T = q_ids.shape
        n_app = self.cfg.n_loop * len(self.blocks)
        caches = [dict() for _ in range(n_app)]
        di = self.digit_index(q_ids) if self.dig is not None else None
        h = self.body(self.embed(q_ids, di), 0, caches)
        logits = h[:, -1] @ self.tok.weight.t()
        run = di[:, -1].clone() if di is not None else None
        out = torch.zeros(B, max_new, dtype=torch.long)
        done = torch.zeros(B, dtype=torch.bool)
        pos = T
        for t in range(max_new):
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
            out[:, t] = nxt
            done |= nxt == EOS
            if bool(done.all()):
                break
            x = self.tok(nxt)[:, None]
            if self.dig is not None:
                isd = self.digit_mask[nxt]
                run = torch.where(isd, run + 1, torch.zeros_like(run))
                x = x + self.dig(run.clamp(max=DIGIT_MAX - 1))[:, None]
            h = self.body(x, pos, caches)
            logits = h[:, -1] @ self.tok.weight.t()
            pos += 1
        res = []
        for r in range(B):
            row = out[r].tolist()
            res.append(row[:row.index(EOS)] if EOS in row else row)
        return res


# --------------------------------------------------------------------------
# Registered size ladder (see REGISTRATION.md).  Exact counts are computed.
# --------------------------------------------------------------------------
LADDER = {
    # size  : (T: d_model, n_layer, n_head)   (L: d_model, n_head)
    "0.1M": dict(T=(48, 4, 2), L=(96, 3)),
    "0.5M": dict(T=(96, 4, 3), L=(192, 6)),
    "2M":   dict(T=(192, 4, 6), L=(384, 12)),
    "8M":   dict(T=(384, 4, 12), L=(768, 24)),
}


def make_config(arm: str, size: str, K: int = 8, digit: bool = False) -> Config:
    base = arm[0]
    if base == "T":
        d, nl, nh = LADDER[size]["T"]
        return Config(arm="T", d_model=d, n_layer=nl, n_loop=1, n_head=nh, digit=digit)
    d, nh = LADDER[size]["L"]
    return Config(arm="L", d_model=d, n_layer=1, n_loop=K, n_head=nh, digit=digit)


def expected_params(cfg: Config) -> int:
    """Closed-form parameter count, used by the exact-count test."""
    d, f = cfg.d_model, cfg.ffn_mult * cfg.d_model
    block = (2 * d) + (3 * d * d + 3 * d) + (d * d + d) + (2 * d) + (d * f + f) + (f * d + d)
    n = VOCAB_SIZE * d + cfg.n_layer * block + 2 * d
    if cfg.digit:
        n += DIGIT_MAX * d
    return n
