"""CIE-NEON-UNI01 v0 — Unified Autoregressive Neural Computer & Matched ConventionalLM Control.

Pure-NumPy (float64) implementation with exact analytical backpropagation,
compiled exact ReLU/bilinear NativeNeuralALU, persistent associative workspace
with GLM01 asymmetric slot allocation, NEON directed transport bridge W_tr,
4-pathway adaptive routed compute block, ANLU auxiliary functional-type and
conceptual heads, and GLM01 norm-aligned autoregressive decoder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from .vocab import UnifiedVocab, WORD_TO_INT


SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_A = 0.044715
TWO_PI = 2.0 * math.pi

ALU_OP_NAMES: Tuple[str, ...] = (
    "ADD",
    "SUB",
    "SCALE2_ADD",
    "MUL",
    "CMP_GT",
    "CMP_EQ",
    "BOOL_AND",
    "BOOL_NAND",
    "SELECT",
    "MOD16",
)
ALU_OP_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(ALU_OP_NAMES)}


# ---------------------------------------------------------------------------
# Smooth Primitive Ops & Exact Analytical VJPs
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def softmax_backward(s: np.ndarray, ds: np.ndarray, axis: int = -1) -> np.ndarray:
    dot = np.sum(ds * s, axis=axis, keepdims=True)
    return s * (ds - dot)


def gelu_forward(x: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    u = SQRT_2_OVER_PI * (x + GELU_A * (x ** 3))
    th = np.tanh(u)
    y = 0.5 * x * (1.0 + th)
    return y, (x, th)


def gelu_backward(dy: np.ndarray, cache: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    x, th = cache
    du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_A * (x ** 2))
    grad = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * du
    return dy * grad


def rmsnorm_forward(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_hat = x * inv_rms
    y = x_hat * gamma
    return y, (x_hat, inv_rms, gamma)


def rmsnorm_backward(dy: np.ndarray, cache):
    x_hat, inv_rms, gamma = cache
    reduce_axes = tuple(range(dy.ndim - 1))
    dgamma = np.sum(dy * x_hat, axis=reduce_axes)
    dx_hat = dy * gamma
    dot_mean = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = inv_rms * (dx_hat - x_hat * dot_mean)
    return dx, dgamma


def rmsnorm_unit_forward(x: np.ndarray, eps: float = 1e-6):
    """Parameter-free RMSNorm (orthogonal-equivariant)."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    y = x * inv_rms
    return y, (y, inv_rms)


def rmsnorm_unit_backward(dy: np.ndarray, cache):
    y, inv_rms = cache
    dot_mean = np.mean(dy * y, axis=-1, keepdims=True)
    return inv_rms * (dy - y * dot_mean)


def l2norm_forward(x: np.ndarray, eps: float = 1e-6):
    ss = np.sum(x * x, axis=-1, keepdims=True)
    inv_n = 1.0 / np.sqrt(ss + eps)
    y = x * inv_n
    return y, (y, inv_n)


def l2norm_backward(dy: np.ndarray, cache):
    y, inv_n = cache
    dot = np.sum(dy * y, axis=-1, keepdims=True)
    return inv_n * (dy - y * dot)


# ---------------------------------------------------------------------------
# Exact Compiled Native Neural ALU (CPU01 / EDI / CIE Phase VIII)
# ---------------------------------------------------------------------------

class NativeNeuralALU:
    """Exact compiled neural ALU using strictly ReLU, affine, and bilinear primitives.

    Zero Python conditional branching; zero external symbolic dispatch.
    All 10 operations are exact on integer inputs a, b, c in [0, 64] and cond in {0, 1}.
    Protected compiled constants are never drifted by gradient updates.
    """

    M_SELECT = 64.0
    MOD_N = 16.0
    MOD_K_MAX = 4  # exact modulo-16 for a in [0, 64]

    @staticmethod
    def _relu_fwd(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mask = (z > 0.0).astype(np.float64)
        return z * mask, mask

    @classmethod
    def forward(cls, regs: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Compute all 10 native neural ALU primitives from regs = (a, b, c, cond), shape (B, 4)."""
        a = regs[:, 0]
        b = regs[:, 1]
        # c = regs[:, 2]  # reserved auxiliary register (e.g. multi-op carry)
        cond = regs[:, 3]

        # 0: ADD = ReLU(a+b) - ReLU(-(a+b))
        r0p, m0p = cls._relu_fwd(a + b)
        r0n, m0n = cls._relu_fwd(-(a + b))
        op0 = r0p - r0n

        # 1: SUB = ReLU(a-b) - ReLU(-(a-b))
        r1p, m1p = cls._relu_fwd(a - b)
        r1n, m1n = cls._relu_fwd(-(a - b))
        op1 = r1p - r1n

        # 2: SCALE2_ADD = ReLU(2a+b) - ReLU(-(2a+b))
        r2p, m2p = cls._relu_fwd(2.0 * a + b)
        r2n, m2n = cls._relu_fwd(-(2.0 * a + b))
        op2 = r2p - r2n

        # 3: MUL = a * b (exact 2nd-order neural bilinear gate)
        op3 = a * b

        # 4: CMP_GT = ReLU(a-b) - ReLU(a-b-1)
        r4a, m4a = cls._relu_fwd(a - b)
        r4b, m4b = cls._relu_fwd(a - b - 1.0)
        op4 = r4a - r4b

        # 5: CMP_EQ = ReLU(a-b+1) - 2*ReLU(a-b) + ReLU(a-b-1)
        r5a, m5a = cls._relu_fwd(a - b + 1.0)
        r5b, m5b = cls._relu_fwd(a - b)
        r5c, m5c = cls._relu_fwd(a - b - 1.0)
        op5 = r5a - 2.0 * r5b + r5c

        # 6: BOOL_AND = ReLU(a + b - 1)
        op6, m6 = cls._relu_fwd(a + b - 1.0)

        # 7: BOOL_NAND = ReLU(2 - a - b) - ReLU(1 - a - b)  (EDI O01 exact NAND)
        r7a, m7a = cls._relu_fwd(2.0 - a - b)
        r7b, m7b = cls._relu_fwd(1.0 - a - b)
        op7 = r7a - r7b

        # 8: SELECT = ReLU(a + M*cond - M) + ReLU(b - M*cond)  (CPU01 exact mask select)
        M = cls.M_SELECT
        r8a, m8a = cls._relu_fwd(a + M * cond - M)
        r8b, m8b = cls._relu_fwd(b - M * cond)
        op8 = r8a + r8b

        # 9: MOD16 = a - 16 * sum_{k=1..4}(ReLU(a - 16k + 1) - ReLU(a - 16k))
        mod_steps = np.zeros_like(a)
        mod_masks: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(1, cls.MOD_K_MAX + 1):
            t_hi, m_hi = cls._relu_fwd(a - cls.MOD_N * k + 1.0)
            t_lo, m_lo = cls._relu_fwd(a - cls.MOD_N * k)
            mod_steps = mod_steps + (t_hi - t_lo)
            mod_masks.append((m_hi, m_lo))
        op9 = a - cls.MOD_N * mod_steps

        out = np.stack([op0, op1, op2, op3, op4, op5, op6, op7, op8, op9], axis=-1)
        cache = {
            "a": a, "b": b, "cond": cond,
            "m0p": m0p, "m0n": m0n,
            "m1p": m1p, "m1n": m1n,
            "m2p": m2p, "m2n": m2n,
            "m4a": m4a, "m4b": m4b,
            "m5a": m5a, "m5b": m5b, "m5c": m5c,
            "m6": m6,
            "m7a": m7a, "m7b": m7b,
            "m8a": m8a, "m8b": m8b,
            "mod_masks": mod_masks,
        }
        return out, cache

    @classmethod
    def backward(cls, dout: np.ndarray, cache: dict) -> np.ndarray:
        """Exact piecewise-linear analytical VJP w.r.t. regs (B, 4)."""
        B = dout.shape[0]
        dregs = np.zeros((B, 4), dtype=np.float64)
        da = dregs[:, 0]
        db = dregs[:, 1]
        dcond = dregs[:, 3]

        # 0: ADD
        g0 = dout[:, 0] * (cache["m0p"] + cache["m0n"])
        da += g0
        db += g0

        # 1: SUB
        g1 = dout[:, 1] * (cache["m1p"] + cache["m1n"])
        da += g1
        db -= g1

        # 2: SCALE2_ADD
        g2 = dout[:, 2] * (cache["m2p"] + cache["m2n"])
        da += 2.0 * g2
        db += g2

        # 3: MUL
        da += dout[:, 3] * cache["b"]
        db += dout[:, 3] * cache["a"]

        # 4: CMP_GT
        g4 = dout[:, 4] * (cache["m4a"] - cache["m4b"])
        da += g4
        db -= g4

        # 5: CMP_EQ
        g5 = dout[:, 5] * (cache["m5a"] - 2.0 * cache["m5b"] + cache["m5c"])
        da += g5
        db -= g5

        # 6: BOOL_AND
        g6 = dout[:, 6] * cache["m6"]
        da += g6
        db += g6

        # 7: BOOL_NAND
        g7 = dout[:, 7] * (-cache["m7a"] + cache["m7b"])
        da += g7
        db += g7

        # 8: SELECT
        M = cls.M_SELECT
        da += dout[:, 8] * cache["m8a"]
        db += dout[:, 8] * cache["m8b"]
        dcond += dout[:, 8] * (M * cache["m8a"] - M * cache["m8b"])

        # 9: MOD16
        dmod = np.ones(B, dtype=np.float64)
        for m_hi, m_lo in cache["mod_masks"]:
            dmod -= cls.MOD_N * (m_hi - m_lo)
        da += dout[:, 9] * dmod

        return dregs


def alu_features_forward(alu_raw: np.ndarray, r_out: np.ndarray) -> Tuple[np.ndarray, dict]:
    """Encode 10 raw ALU outputs + phase-torus encoding of routed scalar r_out into R^15."""
    s_raw = alu_raw / 32.0
    th_raw = np.tanh(s_raw)
    r_lin = r_out / 32.0
    ang16 = TWO_PI * r_out / 16.0
    ang64 = TWO_PI * r_out / 64.0
    s16, c16 = np.sin(ang16), np.cos(ang16)
    s64, c64 = np.sin(ang64), np.cos(ang64)
    feat = np.concatenate(
        [th_raw, r_lin[:, None], s16[:, None], c16[:, None], s64[:, None], c64[:, None]],
        axis=-1,
    )
    return feat, {"th_raw": th_raw, "s16": s16, "c16": c16, "s64": s64, "c64": c64}


def alu_features_backward(dfeat: np.ndarray, cache: dict) -> Tuple[np.ndarray, np.ndarray]:
    th_raw = cache["th_raw"]
    dalu_raw = dfeat[:, :10] * (1.0 - th_raw * th_raw) / 32.0
    dr_out = (
        dfeat[:, 10] / 32.0
        + dfeat[:, 11] * cache["c16"] * (TWO_PI / 16.0)
        - dfeat[:, 12] * cache["s16"] * (TWO_PI / 16.0)
        + dfeat[:, 13] * cache["c64"] * (TWO_PI / 64.0)
        - dfeat[:, 14] * cache["s64"] * (TWO_PI / 64.0)
    )
    return dalu_raw, dr_out


# ---------------------------------------------------------------------------
# Multi-Head Causal Self-Attention (Pure NumPy + Exact Analytical VJP)
# ---------------------------------------------------------------------------

def causal_attn_forward(
    x: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    W_O: np.ndarray,
    n_heads: int,
):
    B, T, D = x.shape
    dh = D // n_heads
    scale = 1.0 / math.sqrt(dh)

    Q_lin = x @ W_Q
    K_lin = x @ W_K
    V_lin = x @ W_V

    Q = Q_lin.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)
    K = K_lin.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)
    V = V_lin.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)

    scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale
    mask = np.triu(np.ones((T, T), dtype=np.float64), k=1) * (-1e9)
    scores_masked = scores + mask[None, None, :, :]
    attn = softmax(scores_masked, axis=-1)

    ctx_h = np.matmul(attn, V)
    ctx = ctx_h.transpose(0, 2, 1, 3).reshape(B, T, D)
    out = ctx @ W_O
    cache = (x, Q, K, V, attn, ctx, W_Q, W_K, W_V, W_O, n_heads, scale)
    return out, attn, cache


def causal_attn_backward(dout: np.ndarray, cache):
    x, Q, K, V, attn, ctx, W_Q, W_K, W_V, W_O, n_heads, scale = cache
    B, T, D = x.shape
    dh = D // n_heads

    ctx_2d = ctx.reshape(B * T, D)
    dout_2d = dout.reshape(B * T, D)
    dW_O = ctx_2d.T @ dout_2d
    dctx = (dout_2d @ W_O.T).reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)

    dattn = np.matmul(dctx, V.transpose(0, 1, 3, 2))
    dV = np.matmul(attn.transpose(0, 1, 3, 2), dctx)

    dscores = softmax_backward(attn, dattn, axis=-1) * scale
    dQ = np.matmul(dscores, K)
    dK = np.matmul(dscores.transpose(0, 1, 3, 2), Q)

    dQ_2d = dQ.transpose(0, 2, 1, 3).reshape(B * T, D)
    dK_2d = dK.transpose(0, 2, 1, 3).reshape(B * T, D)
    dV_2d = dV.transpose(0, 2, 1, 3).reshape(B * T, D)
    x_2d = x.reshape(B * T, D)

    dW_Q = x_2d.T @ dQ_2d
    dW_K = x_2d.T @ dK_2d
    dW_V = x_2d.T @ dV_2d
    dx = (dQ_2d @ W_Q.T + dK_2d @ W_K.T + dV_2d @ W_V.T).reshape(B, T, D)
    return dx, dW_Q, dW_K, dW_V, dW_O


# ---------------------------------------------------------------------------
# Workspace State Container
# ---------------------------------------------------------------------------

@dataclass
class WorkspaceState:
    """Persistent associative workspace state (K, V, u) carried across tokens and dialogue turns."""
    K: np.ndarray  # (B, M, d_k)
    V: np.ndarray  # (B, M, d_v)
    u: np.ndarray  # (B, M) in [0, 1]

    def copy(self) -> "WorkspaceState":
        return WorkspaceState(self.K.copy(), self.V.copy(), self.u.copy())


@dataclass
class FlopMeter:
    """Explicit developmental expenditure accounting (forward, backward, eval, intervention, rollback)."""
    forward_flops: float = 0.0
    backward_flops: float = 0.0
    generation_flops: float = 0.0
    observation_flops: float = 0.0
    verification_flops: float = 0.0
    rollback_count: int = 0
    forward_tokens: int = 0
    backward_tokens: int = 0

    def total_flops(self) -> float:
        return (
            self.forward_flops
            + self.backward_flops
            + self.generation_flops
            + self.observation_flops
            + self.verification_flops
        )

    def to_dict(self) -> dict:
        return {
            "forward_flops": self.forward_flops,
            "backward_flops": self.backward_flops,
            "generation_flops": self.generation_flops,
            "observation_flops": self.observation_flops,
            "verification_flops": self.verification_flops,
            "total_flops": self.total_flops(),
            "rollback_count": self.rollback_count,
            "forward_tokens": self.forward_tokens,
            "backward_tokens": self.backward_tokens,
        }


# ---------------------------------------------------------------------------
# NEON-UNI01 v0 Unified Autoregressive Neural Computer
# ---------------------------------------------------------------------------

@dataclass
class UNI01Config:
    vocab_size: int = 256
    d_model: int = 64
    max_seq_len: int = 64
    n_heads: int = 4
    ws_slots: int = 8
    ws_dk: int = 16
    ws_dv: int = 32
    n_routes: int = 4
    route_width: int = 24
    n_alu_ops: int = 10
    alu_feat_dim: int = 15
    d_ffn: int = 64
    n_types: int = 12
    d_concept: int = 32
    rel_rank: int = 8
    seed: int = 20261203
    # Runtime ablation flags
    alu_open: bool = True
    transport_open: bool = True
    workspace_open: bool = True
    routed_open: bool = True
    # Checkpoint 2 (v0.1) function-preserving modular insertions
    use_scalar_bridge: bool = False
    use_pointer_copy: bool = False
    bridge_open: bool = True
    copy_open: bool = True


class NEONUNI01Model:
    """Unified Autoregressive Generative Language Model & Native Neural Computer (~99.4K params)."""

    def __init__(self, config: Optional[UNI01Config] = None):
        self.cfg = UNI01Config() if config is None else config
        self.params: Dict[str, np.ndarray] = {}
        self.pathway_mask: np.ndarray = np.ones(self.cfg.n_routes, dtype=np.float64)
        self.meter = FlopMeter()
        self._num_val_table, self._is_num_table = self._build_num_val_table(UnifiedVocab())
        self._init_parameters()
        self._flops_per_token_fwd = self._estimate_flops_per_token_fwd()

    @staticmethod
    def _build_num_val_table(vocab: UnifiedVocab) -> Tuple[np.ndarray, np.ndarray]:
        tbl = np.zeros(vocab.size, dtype=np.float64)
        is_n = np.zeros(vocab.size, dtype=np.float64)
        for tok, val in WORD_TO_INT.items():
            if tok in vocab.tok2id:
                tid = vocab.tok2id[tok]
                tbl[tid] = float(val)
                is_n[tid] = 1.0
        return tbl, is_n

    def insert_v01_modules(
        self,
        vocab: UnifiedVocab,
        rng: np.random.Generator,
        enable_scalar_bridge: bool = True,
        enable_pointer_copy: bool = True,
    ) -> dict:
        """Exact function-preserving modular insertion (v0 -> v0.1, Q16).

        Inserts PreNormScalarAttentionBridge (+2,072 params) and/or PointerCopyGate (+2,114 params)
        with zero-initialized output scales (bridge_scale=0, copy_scale=0) and nonzero inner
        projections, guaranteeing exact 0.000e+00 step-0 logit perturbation and nonzero gradients.
        """
        d = self.cfg.d_model
        self._num_val_table, self._is_num_table = self._build_num_val_table(vocab)
        added = 0
        if enable_scalar_bridge and not self.cfg.use_scalar_bridge:
            self.cfg.use_scalar_bridge = True
            self.cfg.bridge_open = True
            self.params["W_rq"] = rng.normal(0.0, 0.10, size=(d, 16)).astype(np.float64)
            self.params["W_rk"] = rng.normal(0.0, 0.10, size=(d, 16)).astype(np.float64)
            self.params["W_reg_bridge"] = np.array(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64
            )
            self.params["W_blend"] = rng.normal(0.0, 0.08, size=(d, 4)).astype(np.float64)
            self.params["b_blend"] = np.zeros(4, dtype=np.float64)
            self.params["bridge_scale"] = np.zeros(4, dtype=np.float64)
            added += 2 * d * 16 + 8 + d * 4 + 4 + 4
        if enable_pointer_copy and not self.cfg.use_pointer_copy:
            self.cfg.use_pointer_copy = True
            self.cfg.copy_open = True
            self.params["W_qc"] = rng.normal(0.0, 0.10, size=(d, 16)).astype(np.float64)
            self.params["W_kc"] = rng.normal(0.0, 0.10, size=(d, 16)).astype(np.float64)
            self.params["w_copy_g"] = rng.normal(0.0, 0.08, size=(d,)).astype(np.float64)
            self.params["b_copy_g"] = np.zeros(1, dtype=np.float64)
            self.params["copy_scale"] = np.zeros(1, dtype=np.float64)
            added += 2 * d * 16 + d + 2
        self._flops_per_token_fwd = self._estimate_flops_per_token_fwd()
        return {
            "added_params": added,
            "total_trainable": self.count_parameters()["total_trainable"],
            "use_scalar_bridge": self.cfg.use_scalar_bridge,
            "use_pointer_copy": self.cfg.use_pointer_copy,
        }

    def _init_parameters(self) -> None:
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        d = c.d_model

        def randn(shape, scale=None):
            if scale is None:
                fan_in = shape[-2] if len(shape) >= 2 else shape[0]
                scale = 1.0 / math.sqrt(max(1, fan_in))
            return rng.normal(0.0, scale, size=shape).astype(np.float64)

        # Layer 0: Embeddings (E tied with norm-aligned decoder)
        self.params["E"] = randn((c.vocab_size, d), 0.12)
        self.params["P"] = randn((c.max_seq_len, d), 0.05)

        # Layer 1: Causal Self-Attention + RMSNorm
        for name in ("W_Q1", "W_K1", "W_V1", "W_O1"):
            self.params[name] = randn((d, d), 0.10)
        self.params["gamma_1"] = np.ones(d, dtype=np.float64)

        # Layer 2a: Shared Associative Workspace
        self.params["W_q_ws"] = randn((d, c.ws_dk), 0.12)
        self.params["W_k_ws"] = randn((d, c.ws_dk), 0.12)
        self.params["W_v_ws"] = randn((d, c.ws_dv), 0.12)
        self.params["w_gw"] = randn((d,), 0.10)
        self.params["b_gw"] = np.array([-0.5], dtype=np.float64)
        self.params["w_gov"] = randn((d,), 0.10)
        self.params["b_gov"] = np.array([-0.5], dtype=np.float64)
        self.params["W_tr_ws"] = randn((c.ws_dv, d), 0.10)
        self.params["log_beta_r"] = np.array([math.log(4.0)], dtype=np.float64)
        self.params["log_beta_m"] = np.array([math.log(4.0)], dtype=np.float64)

        # Layer 2b: Directed Computational Transport Bridge (NEON08-E1)
        self.params["W_tr"] = np.eye(d, dtype=np.float64) + randn((d, d), 0.05)

        # Layer 2c: Native Neural ALU Trainable Interface (compiled ALU core is exact & protected)
        self.params["W_reg_read"] = randn((d, 4), 0.08)
        self.params["b_reg_read"] = np.zeros(4, dtype=np.float64)
        self.params["W_op_gate"] = randn((2 * d, c.n_alu_ops), 0.08)
        self.params["b_op_gate"] = np.zeros(c.n_alu_ops, dtype=np.float64)
        self.params["W_alu_out"] = randn((c.alu_feat_dim, d), 0.10)
        self.params["b_alu_out"] = np.zeros(d, dtype=np.float64)
        self.params["w_alu_gate"] = randn((d,), 0.08)
        self.params["b_alu_gate"] = np.array([0.0], dtype=np.float64)

        # Layer 2d: Adaptive 4-Pathway Routed Compute Block (NEON11 / CIE-FV02)
        self.params["W_g"] = randn((d, c.n_routes), 0.08)
        self.params["b_g"] = np.zeros(c.n_routes, dtype=np.float64)
        self.params["W_in"] = randn((c.n_routes, 2 * d, c.route_width), 0.08)
        self.params["b_in"] = np.zeros((c.n_routes, c.route_width), dtype=np.float64)
        self.params["W_out"] = randn((c.n_routes, c.route_width, d), 0.08)
        self.params["b_out"] = np.zeros(d, dtype=np.float64)
        self.params["gamma_2"] = np.ones(d, dtype=np.float64)

        # Layer 3: Layer 2 Compositional Causal Self-Attention + RMSNorm
        for name in ("W_Q2", "W_K2", "W_V2", "W_O2"):
            self.params[name] = randn((d, d), 0.10)
        self.params["gamma_3"] = np.ones(d, dtype=np.float64)

        # Layer 4: Compact Residual FFN + RMSNorm
        self.params["W_f1"] = randn((d, c.d_ffn), 0.10)
        self.params["b_f1"] = np.zeros(c.d_ffn, dtype=np.float64)
        self.params["W_f2"] = randn((c.d_ffn, d), 0.10)
        self.params["b_f2"] = np.zeros(d, dtype=np.float64)
        self.params["gamma_4"] = np.ones(d, dtype=np.float64)

        # Output Decoder: GLM01 Norm-Aligned Readout (tied E)
        self.params["W_ws_dec"] = randn((c.ws_dv, d), 0.10)
        self.params["w_dec_gate"] = randn((d,), 0.08)
        self.params["b_dec_gate"] = np.array([-1.0], dtype=np.float64)
        self.params["log_temp"] = np.array([math.log(8.0)], dtype=np.float64)
        self.params["b_vocab"] = np.zeros(c.vocab_size, dtype=np.float64)

        # ANLU Auxiliary Heads (training-time structural prior; zero inference overhead)
        self.params["W_type"] = randn((d, c.n_types), 0.10)
        self.params["b_type"] = np.zeros(c.n_types, dtype=np.float64)
        self.params["W_concept"] = randn((d, c.d_concept), 0.10)
        self.params["b_concept"] = np.zeros(c.d_concept, dtype=np.float64)
        self.params["U_rel"] = randn((c.d_concept, c.rel_rank), 0.10)
        self.params["V_rel"] = randn((c.d_concept, c.rel_rank), 0.10)

        # Optional v0.1 modular insertions when initialized directly
        if c.use_scalar_bridge:
            self.params["W_rq"] = randn((d, 16), 0.10)
            self.params["W_rk"] = randn((d, 16), 0.10)
            self.params["W_reg_bridge"] = np.array(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64
            )
            self.params["W_blend"] = randn((d, 4), 0.08)
            self.params["b_blend"] = np.zeros(4, dtype=np.float64)
            self.params["bridge_scale"] = np.zeros(4, dtype=np.float64)
        if c.use_pointer_copy:
            self.params["W_qc"] = randn((d, 16), 0.10)
            self.params["W_kc"] = randn((d, 16), 0.10)
            self.params["w_copy_g"] = randn((d,), 0.08)
            self.params["b_copy_g"] = np.zeros(1, dtype=np.float64)
            self.params["copy_scale"] = np.zeros(1, dtype=np.float64)

    def count_parameters(self) -> Dict[str, int]:
        per_tensor = {k: int(v.size) for k, v in self.params.items()}
        total = sum(per_tensor.values())
        return {
            "total_trainable": total,
            "compiled_protected_alu_ops": self.cfg.n_alu_ops,
            "workspace_state_floats": self.cfg.ws_slots * (self.cfg.ws_dk + self.cfg.ws_dv + 1),
            "n_tensors": len(self.params),
            "per_tensor": per_tensor,
        }

    def _estimate_flops_per_token_fwd(self) -> float:
        c = self.cfg
        d = c.d_model
        # 2x attention projections + workspace + W_tr + routed + ALU interface + FFN + vocab readout
        macs = (
            2 * (4 * d * d)
            + (2 * d * c.ws_dk + d * c.ws_dv + c.ws_dv * d + c.ws_slots * (c.ws_dk + c.ws_dv) * 2)
            + (d * d)
            + (c.n_routes * (2 * d * c.route_width + c.route_width * d) + d * c.n_routes)
            + (d * 4 + 2 * d * c.n_alu_ops + c.alu_feat_dim * d + 64)
            + (2 * d * c.d_ffn)
            + (c.ws_dv * d + d * c.vocab_size)
        )
        if c.use_scalar_bridge:
            macs += 2 * d * 16 + 32
        if c.use_pointer_copy:
            macs += 2 * d * 16 + d + 32
        return 2.0 * float(macs)

    def init_workspace(self, batch_size: int) -> WorkspaceState:
        c = self.cfg
        return WorkspaceState(
            K=np.zeros((batch_size, c.ws_slots, c.ws_dk), dtype=np.float64),
            V=np.zeros((batch_size, c.ws_slots, c.ws_dv), dtype=np.float64),
            u=np.zeros((batch_size, c.ws_slots), dtype=np.float64),
        )

    def forward(
        self,
        token_ids: np.ndarray,
        ws_init: Optional[WorkspaceState] = None,
        oov_embeds: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
        interventions: Optional[dict] = None,
        return_cache: bool = False,
        meter_kind: str = "forward",
    ) -> dict:
        """Strictly causal forward pass over token_ids of shape (B, T).

        Supported causal interventions (dict):
          - patch_alu_regs: callable(t, regs) -> regs  OR  dict {t: (reg_idx, val_or_vec)}
          - patch_workspace_read: callable(t, m_read) -> m_read
          - patch_z1_tr: callable(t, z1_tr) -> z1_tr
          - patch_h1: np.ndarray (B, T, D) replacement for h1
        """
        c = self.cfg
        p = self.params
        B, T = token_ids.shape
        assert T <= c.max_seq_len, f"Seq len {T} exceeds max_seq_len {c.max_seq_len}"
        interventions = {} if interventions is None else interventions

        # Metering
        flops = self._flops_per_token_fwd * (B * T)
        if meter_kind == "forward":
            self.meter.forward_flops += flops
            self.meter.forward_tokens += int(B * T)
        elif meter_kind == "generation":
            self.meter.generation_flops += flops
        elif meter_kind == "observation":
            self.meter.observation_flops += flops
        elif meter_kind == "verification":
            self.meter.verification_flops += flops

        # Layer 0: Embeddings
        emb = p["E"][token_ids] + p["P"][None, :T, :]  # (B, T, D)
        if oov_embeds:
            emb = emb.copy()
            for (bi, ti), vec in oov_embeds.items():
                if bi < B and ti < T:
                    emb[bi, ti] = vec + p["P"][ti]

        # Layer 1: Causal Self-Attention + RMSNorm
        x1_norm, c_ln0 = rmsnorm_unit_forward(emb)
        attn1_out, attn1_w, c_attn1 = causal_attn_forward(
            x1_norm, p["W_Q1"], p["W_K1"], p["W_V1"], p["W_O1"], c.n_heads
        )
        h1_pre = emb + attn1_out
        h1, c_rn1 = rmsnorm_forward(h1_pre, p["gamma_1"])
        if "patch_h1" in interventions:
            h1 = interventions["patch_h1"].copy()

        # ANLU Auxiliary Heads (computed on h1)
        type_logits = h1 @ p["W_type"] + p["b_type"]  # (B, T, C_type)
        concept_raw = h1 @ p["W_concept"] + p["b_concept"]  # (B, T, d_concept)
        concept_vec, c_cnorm = l2norm_forward(concept_raw)

        # Optional Module A (v0.1): Pre-Norm Scale-Exact Scalar Attention Bridge (Contextual Convex Blend!)
        c_bridge = None
        if c.use_scalar_bridge and c.bridge_open:
            tbl = self._num_val_table
            is_nt = self._is_num_table
            if token_ids.max() >= len(tbl):
                pad_ext = np.zeros(int(token_ids.max()) + 1 - len(tbl), dtype=np.float64)
                tbl = np.concatenate([tbl, pad_ext])
                is_nt = np.concatenate([is_nt, pad_ext])
            v_num = tbl[token_ids]    # (B, T) exact un-normed numerical scalar carrier
            is_num = is_nt[token_ids]  # (B, T) 1.0 on number tokens (0..63, zero..twenty), 0.0 else
            Q_r = (h1 @ p["W_rq"]).reshape(B, T, 2, 8).transpose(0, 2, 1, 3)  # (B, 2, T, 8)
            K_r = (h1 @ p["W_rk"]).reshape(B, T, 2, 8).transpose(0, 2, 1, 3)  # (B, 2, T, 8)
            mask_b = np.triu(np.ones((T, T), dtype=np.float64), k=1) * (-1e9)
            # Restrict scalar attention keys strictly to number tokens (prevents dilution by non-numbers)
            num_key_bias = (1.0 - is_num)[:, None, None, :] * (-1e4)  # (B, 1, 1, T)
            scores_b = np.matmul(Q_r, K_r.transpose(0, 1, 3, 2)) / math.sqrt(8.0) + mask_b[None, None, :, :] + num_key_bias
            alpha_r = softmax(scores_b, axis=-1)  # (B, 2, T, T)
            s_r = np.einsum("bhij,bj->bih", alpha_r, v_num)  # (B, T, 2) exact convex scalar extraction!
            sw_r = s_r @ p["W_reg_bridge"]  # (B, T, 4)
            th_bs = np.tanh(2.0 * p["bridge_scale"])  # (4,) exact 0 at bridge_scale=0, saturates at 1!
            g_blend = sigmoid(h1 @ p["W_blend"] + p["b_blend"])  # (B, T, 4) contextual workspace-vs-prompt blend!
            alpha_blend = th_bs[None, None, :] * g_blend  # (B, T, 4) in (-1, 1), exact 0 at step 0!
            c_bridge = (v_num, Q_r, K_r, alpha_r, s_r, sw_r, th_bs, g_blend, alpha_blend)
        else:
            sw_r = None
            alpha_blend = None

        # Layer 2: Causal Workspace + Directed Transport + Hybrid Native ALU + 4-Pathway Routed Compute
        ws = self.init_workspace(B) if ws_init is None else ws_init.copy()
        K_t, V_t, u_t = ws.K, ws.V, ws.u
        beta_r = float(np.exp(np.clip(p["log_beta_r"][0], -4.0, 4.0)))
        beta_m = float(np.exp(np.clip(p["log_beta_m"][0], -4.0, 4.0)))
        slot_idx = np.arange(c.ws_slots, dtype=np.float64)[None, :]  # (1, M)
        W_in_2d = p["W_in"].transpose(1, 0, 2).reshape(2 * c.d_model, c.n_routes * c.route_width)

        h2_list = []
        m_read_list = []
        regs_list = []
        alu_raw_list = []
        g_op_list = []
        r_out_list = []
        g_route_list = []
        u_hist = []
        step_caches = []

        for t in range(T):
            h1_t = h1[:, t, :]  # (B, D)

            # 2.1 Workspace Read
            q_raw = h1_t @ p["W_q_ws"]  # (B, dk)
            q_t, c_qnorm = l2norm_forward(q_raw)
            if c.workspace_open:
                sim_r = np.einsum("bmk,bk->bm", K_t, q_t)  # (B, M)
                scores_r = beta_r * sim_r + 8.0 * (u_t - 1.0)
                attn_r = softmax(scores_r, axis=-1)  # (B, M)
                read_w = attn_r * u_t  # (B, M), exact 0 when u_t == 0
                m_read_t = np.einsum("bm,bmv->bv", read_w, V_t)  # (B, dv)
            else:
                sim_r = np.zeros((B, c.ws_slots), dtype=np.float64)
                attn_r = np.zeros((B, c.ws_slots), dtype=np.float64)
                read_w = np.zeros((B, c.ws_slots), dtype=np.float64)
                m_read_t = np.zeros((B, c.ws_dv), dtype=np.float64)

            if "patch_workspace_read" in interventions:
                m_read_t = interventions["patch_workspace_read"](t, m_read_t)

            # 2.2 Directed Transport Bridge (NEON08-E1)
            z1_tr_t = (h1_t @ p["W_tr"]) if c.transport_open else np.zeros_like(h1_t)
            if "patch_z1_tr" in interventions:
                z1_tr_t = interventions["patch_z1_tr"](t, z1_tr_t)
            m_tr_t = (m_read_t @ p["W_tr_ws"]) if c.workspace_open else np.zeros_like(h1_t)

            u_in_t = np.concatenate([z1_tr_t, m_tr_t], axis=-1)  # (B, 2D)
            h_comb_t = z1_tr_t + m_tr_t  # (B, D)

            # 2.3 Native Compiled Neural ALU
            regs_trunk_t = 16.0 * (h_comb_t @ p["W_reg_read"] + p["b_reg_read"])  # (B, 4)
            if alpha_blend is not None:
                ab_t = alpha_blend[:, t, :]
                regs_t = (1.0 - ab_t) * regs_trunk_t + ab_t * sw_r[:, t, :]
            else:
                regs_t = regs_trunk_t
            if "patch_alu_regs" in interventions:
                patcher = interventions["patch_alu_regs"]
                if callable(patcher):
                    regs_t = patcher(t, regs_t)
                elif isinstance(patcher, dict) and t in patcher:
                    regs_t = regs_t.copy()
                    for r_idx, r_val in patcher[t].items():
                        regs_t[:, int(r_idx)] = r_val

            alu_raw_t, c_alu = NativeNeuralALU.forward(regs_t)  # (B, 10)
            op_logits_t = u_in_t @ p["W_op_gate"] + p["b_op_gate"]  # (B, 10)
            g_op_t = softmax(op_logits_t, axis=-1)  # (B, 10)
            r_out_t = np.sum(g_op_t * alu_raw_t, axis=-1)  # (B,)
            alu_feat_t, c_alufeat = alu_features_forward(alu_raw_t, r_out_t)  # (B, 15)
            alu_proj_t = alu_feat_t @ p["W_alu_out"] + p["b_alu_out"]  # (B, D)
            alu_gate_pre_t = h_comb_t @ p["w_alu_gate"] + p["b_alu_gate"][0]  # (B,)
            g_alu_t = sigmoid(alu_gate_pre_t)  # (B,)
            if c.alu_open:
                alu_delta_t = g_alu_t[:, None] * alu_proj_t
            else:
                alu_delta_t = np.zeros_like(h1_t)

            # 2.4 Adaptive 4-Pathway Routed Learnable Compute Block
            g_route_t = softmax(h1_t @ p["W_g"] + p["b_g"], axis=-1)  # (B, K)
            g_eff_t = g_route_t * self.pathway_mask[None, :]  # (B, K)
            pre_act_t = (u_in_t @ W_in_2d).reshape(B, c.n_routes, c.route_width) + p["b_in"][None, :, :]
            act_t, c_gelu_r = gelu_forward(pre_act_t)  # (B, K, R)
            # p_out[b, k, d] = sum_r act[b, k, r] * W_out[k, r, d]
            p_out_t = np.einsum("bkr,krd->bkd", act_t, p["W_out"])  # (B, K, D)
            if c.routed_open:
                routed_delta_t = np.einsum("bk,bkd->bd", g_eff_t, p_out_t) + p["b_out"][None, :]
            else:
                routed_delta_t = np.zeros_like(h1_t)

            # 2.5 Compute-Enriched Residual State
            h2_pre_t = h1_t + routed_delta_t + alu_delta_t
            h2_t, c_rn2_t = rmsnorm_forward(h2_pre_t, p["gamma_2"])

            # 2.6 Persistent Workspace Writeback (GLM01 Asymmetric Slot Allocation)
            k_w_raw = h2_t @ p["W_k_ws"]
            k_w, c_knorm = l2norm_forward(k_w_raw)
            v_w_pre = h2_t @ p["W_v_ws"]
            v_w = np.tanh(v_w_pre)
            g_w = sigmoid(h2_t @ p["w_gw"] + p["b_gw"][0])      # (B,)
            g_ov = sigmoid(h2_t @ p["w_gov"] + p["b_gov"][0])   # (B,)

            if c.workspace_open:
                free_logits = -12.0 * u_t - 2.0 * slot_idx
                a_free = softmax(free_logits, axis=-1)  # (B, M)
                sim_m = np.einsum("bmk,bk->bm", K_t, k_w)
                a_match = softmax(beta_m * sim_m, axis=-1)  # (B, M)
                a_w = g_ov[:, None] * a_match + (1.0 - g_ov[:, None]) * a_free
                w_eff = g_w[:, None] * a_w  # (B, M) in [0, 1]
                K_next = (1.0 - w_eff[:, :, None]) * K_t + w_eff[:, :, None] * k_w[:, None, :]
                V_next = (1.0 - w_eff[:, :, None]) * V_t + w_eff[:, :, None] * v_w[:, None, :]
                u_next = u_t + w_eff * (1.0 - u_t)
            else:
                a_free = np.zeros((B, c.ws_slots), dtype=np.float64)
                sim_m = np.zeros((B, c.ws_slots), dtype=np.float64)
                a_match = np.zeros((B, c.ws_slots), dtype=np.float64)
                a_w = np.zeros((B, c.ws_slots), dtype=np.float64)
                w_eff = np.zeros((B, c.ws_slots), dtype=np.float64)
                K_next, V_next, u_next = K_t, V_t, u_t

            if return_cache:
                step_caches.append({
                    "h1_t": h1_t, "K_t": K_t, "V_t": V_t, "u_t": u_t,
                    "q_t": q_t, "c_qnorm": c_qnorm, "sim_r": sim_r,
                    "attn_r": attn_r, "read_w": read_w, "m_read_t": m_read_t,
                    "z1_tr_t": z1_tr_t, "m_tr_t": m_tr_t, "u_in_t": u_in_t, "h_comb_t": h_comb_t,
                    "regs_trunk_t": regs_trunk_t, "regs_t": regs_t, "alu_raw_t": alu_raw_t, "c_alu": c_alu,
                    "g_op_t": g_op_t, "r_out_t": r_out_t, "alu_feat_t": alu_feat_t,
                    "c_alufeat": c_alufeat, "alu_proj_t": alu_proj_t, "g_alu_t": g_alu_t,
                    "g_route_t": g_route_t, "g_eff_t": g_eff_t,
                    "act_t": act_t, "c_gelu_r": c_gelu_r, "p_out_t": p_out_t,
                    "c_rn2_t": c_rn2_t, "h2_t": h2_t,
                    "k_w": k_w, "c_knorm": c_knorm, "v_w": v_w,
                    "g_w": g_w, "g_ov": g_ov,
                    "a_free": a_free, "sim_m": sim_m, "a_match": a_match,
                    "a_w": a_w, "w_eff": w_eff,
                })

            K_t, V_t, u_t = K_next, V_next, u_next
            h2_list.append(h2_t)
            m_read_list.append(m_read_t)
            regs_list.append(regs_t)
            alu_raw_list.append(alu_raw_t)
            g_op_list.append(g_op_t)
            r_out_list.append(r_out_t)
            g_route_list.append(g_route_t)
            u_hist.append(u_t)

        h2 = np.stack(h2_list, axis=1)          # (B, T, D)
        m_read = np.stack(m_read_list, axis=1)  # (B, T, dv)
        regs = np.stack(regs_list, axis=1)      # (B, T, 4)
        alu_raw = np.stack(alu_raw_list, axis=1)  # (B, T, 10)
        g_op = np.stack(g_op_list, axis=1)      # (B, T, 10)
        r_out = np.stack(r_out_list, axis=1)    # (B, T)
        g_route = np.stack(g_route_list, axis=1)  # (B, T, K)

        # Layer 3: Layer 2 Compositional Causal Self-Attention + RMSNorm
        attn2_out, attn2_w, c_attn2 = causal_attn_forward(
            h2, p["W_Q2"], p["W_K2"], p["W_V2"], p["W_O2"], c.n_heads
        )
        h3, c_rn3 = rmsnorm_forward(h2 + attn2_out, p["gamma_3"])

        # Layer 4: Compact Residual FFN + RMSNorm
        f1_pre = h3 @ p["W_f1"] + p["b_f1"]
        f1_act, c_gelu_f = gelu_forward(f1_pre)
        f2_out = f1_act @ p["W_f2"] + p["b_f2"]
        h_final, c_rn4 = rmsnorm_forward(h3 + f2_out, p["gamma_4"])

        # Output Decoder: GLM01 Norm-Aligned Readout (Tied E, unit-L2 cosine geometry)
        h_final_norm, c_hfn = l2norm_forward(h_final)
        if c.workspace_open:
            ws_dec_proj = m_read @ p["W_ws_dec"]  # (B, T, D)
            ws_dec_norm, c_wsdn = l2norm_forward(ws_dec_proj)
            g_mem_out = sigmoid(h_final @ p["w_dec_gate"] + p["b_dec_gate"][0])  # (B, T)
            o_t = g_mem_out[:, :, None] * ws_dec_norm + (1.0 - g_mem_out[:, :, None]) * h_final_norm
        else:
            ws_dec_norm = np.zeros_like(h_final_norm)
            c_wsdn = None
            g_mem_out = np.zeros((B, T), dtype=np.float64)
            o_t = h_final_norm

        E_norm, c_enorm = l2norm_forward(p["E"])  # (V, D)
        temp = float(np.exp(np.clip(p["log_temp"][0], -2.0, 4.0)))
        logits = temp * (o_t @ E_norm.T) + p["b_vocab"][None, None, :]  # (B, T, V)

        # Optional Module B (v0.1): Causal Pointer-Copy Gate (Q05/Q12 unseen-identifier copying!)
        c_copy = None
        if c.use_pointer_copy and c.copy_open:
            Q_c = h_final @ p["W_qc"]  # (B, T, 16)
            K_c = h1 @ p["W_kc"]       # (B, T, 16)
            mask_c = np.triu(np.ones((T, T), dtype=np.float64), k=1) * (-1e9)
            scores_c = np.matmul(Q_c, K_c.transpose(0, 2, 1)) / 4.0 + mask_c[None, :, :]
            p_copy = softmax(scores_c, axis=-1)  # (B, T, T)
            copy_dist = np.zeros((B, T, c.vocab_size), dtype=np.float64)
            for b_i in range(B):
                for j_i in range(T):
                    copy_dist[b_i, :, token_ids[b_i, j_i]] += p_copy[b_i, :, j_i]
            g_copy = sigmoid(h_final @ p["w_copy_g"] + p["b_copy_g"][0])  # (B, T)
            logits = logits + (16.0 * p["copy_scale"][0]) * g_copy[:, :, None] * copy_dist
            c_copy = (Q_c, K_c, p_copy, copy_dist, g_copy)

        ws_final = WorkspaceState(K=K_t, V=V_t, u=u_t)

        result = {
            "logits": logits,
            "type_logits": type_logits,
            "concept_vec": concept_vec,
            "ws_final": ws_final,
            "regs": regs,
            "alu_raw": alu_raw,
            "g_op": g_op,
            "r_out": r_out,
            "g_route": g_route,
            "g_mem_out": g_mem_out,
            "h1": h1,
            "h2": h2,
            "h_final": h_final,
            "attn1_w": attn1_w,
            "attn2_w": attn2_w,
            "ws_usage_hist": np.stack(u_hist, axis=1),
            "bridge_s_r": None if c_bridge is None else c_bridge[4],
            "copy_dist": None if c_copy is None else c_copy[3],
        }

        if return_cache:
            result["cache"] = {
                "token_ids": token_ids,
                "oov_embeds": oov_embeds,
                "c_ln0": c_ln0, "c_attn1": c_attn1, "c_rn1": c_rn1,
                "h1": h1, "c_cnorm": c_cnorm,
                "beta_r": beta_r, "beta_m": beta_m,
                "step_caches": step_caches,
                "m_read": m_read, "h2": h2,
                "c_attn2": c_attn2, "c_rn3": c_rn3, "h3": h3,
                "f1_act": f1_act, "c_gelu_f": c_gelu_f, "c_rn4": c_rn4, "h_final": h_final,
                "h_final_norm": h_final_norm, "c_hfn": c_hfn,
                "ws_dec_norm": ws_dec_norm, "c_wsdn": c_wsdn,
                "g_mem_out": g_mem_out, "o_t": o_t,
                "E_norm": E_norm, "c_enorm": c_enorm, "temp": temp,
                "c_bridge": c_bridge, "c_copy": c_copy,
            }
        return result

    def backward(
        self,
        cache: dict,
        dlogits: Optional[np.ndarray],
        dtype_logits: Optional[np.ndarray] = None,
        dconcept_vec: Optional[np.ndarray] = None,
        dregs_ext: Optional[np.ndarray] = None,
        dg_op_ext: Optional[np.ndarray] = None,
        dr_out_ext: Optional[np.ndarray] = None,
        ds_r_ext: Optional[np.ndarray] = None,
        dcopy_dist_ext: Optional[np.ndarray] = None,
        dws_final: Optional[WorkspaceState] = None,
        return_dws_init: bool = False,
    ):
        """Exact analytical backward pass over all 47 parameter tensors (with optional multi-turn dws)."""
        c = self.cfg
        p = self.params
        token_ids = cache["token_ids"]
        B, T = token_ids.shape
        D = c.d_model

        self.meter.backward_flops += 2.0 * self._flops_per_token_fwd * (B * T)
        self.meter.backward_tokens += int(B * T)

        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in p.items()}
        dh1_from_copy = np.zeros((B, T, D), dtype=np.float64)

        # --- Output Decoder Backward ---
        if dlogits is not None:
            o_t = cache["o_t"]
            E_norm = cache["E_norm"]
            temp = cache["temp"]

            grads["b_vocab"] += np.sum(dlogits, axis=(0, 1))
            dlogits_2d = dlogits.reshape(B * T, c.vocab_size)
            o_2d = o_t.reshape(B * T, D)

            # logits = temp * (o @ E_norm^T) + b_vocab + (optional copy term)
            sim_mat = o_2d @ E_norm.T
            grads["log_temp"][0] += temp * float(np.sum(dlogits_2d * sim_mat))
            do_t = (temp * (dlogits_2d @ E_norm)).reshape(B, T, D)
            dE_norm = temp * (dlogits_2d.T @ o_2d)  # (V, D)
            grads["E"] += l2norm_backward(dE_norm, cache["c_enorm"])

            h_final = cache["h_final"]
            h_final_norm = cache["h_final_norm"]
            ws_dec_norm = cache["ws_dec_norm"]
            g_mem_out = cache["g_mem_out"]

            if c.workspace_open:
                dg_mem = np.sum(do_t * (ws_dec_norm - h_final_norm), axis=-1)  # (B, T)
                dg_mem_pre = dg_mem * g_mem_out * (1.0 - g_mem_out)  # (B, T)
                grads["b_dec_gate"][0] += float(np.sum(dg_mem_pre))
                grads["w_dec_gate"] += np.einsum("btd,bt->d", h_final, dg_mem_pre)
                dh_final = dg_mem_pre[:, :, None] * p["w_dec_gate"][None, None, :]

                dws_dec_norm = do_t * g_mem_out[:, :, None]
                dws_dec_proj = l2norm_backward(dws_dec_norm, cache["c_wsdn"])
                m_read = cache["m_read"]
                grads["W_ws_dec"] += m_read.reshape(B * T, c.ws_dv).T @ dws_dec_proj.reshape(B * T, D)
                dm_read_dec = (dws_dec_proj.reshape(B * T, D) @ p["W_ws_dec"].T).reshape(B, T, c.ws_dv)

                dh_final_norm = do_t * (1.0 - g_mem_out[:, :, None])
                dh_final += l2norm_backward(dh_final_norm, cache["c_hfn"])
            else:
                dm_read_dec = np.zeros((B, T, c.ws_dv), dtype=np.float64)
                dh_final = l2norm_backward(do_t, cache["c_hfn"])

            # Optional Module B (v0.1): PointerCopyGate Backward
            if c.use_pointer_copy and c.copy_open and cache["c_copy"] is not None:
                Q_c, K_c, p_copy, copy_dist, g_copy = cache["c_copy"]
                c_scale = 16.0 * float(p["copy_scale"][0])
                grads["copy_scale"][0] += 16.0 * float(np.sum(dlogits * g_copy[:, :, None] * copy_dist))
                dg_copy = np.sum(dlogits * (c_scale * copy_dist), axis=-1)  # (B, T)
                dg_copy_pre = dg_copy * g_copy * (1.0 - g_copy)
                grads["b_copy_g"][0] += float(np.sum(dg_copy_pre))
                grads["w_copy_g"] += np.einsum("btd,bt->d", h_final, dg_copy_pre)
                dh_final += dg_copy_pre[:, :, None] * p["w_copy_g"][None, None, :]

                dcopy_dist = dlogits * (c_scale * g_copy[:, :, None])  # (B, T, V)
                if dcopy_dist_ext is not None:
                    dcopy_dist = dcopy_dist + dcopy_dist_ext
                idx_gather = np.broadcast_to(token_ids[:, None, :], (B, T, T))
                dp_copy = np.take_along_axis(dcopy_dist, idx_gather, axis=-1)  # (B, T, T)
                dscores_c = softmax_backward(p_copy, dp_copy, axis=-1) / 4.0
                dQ_c = np.matmul(dscores_c, K_c)  # (B, T, 16)
                dK_c = np.matmul(dscores_c.transpose(0, 2, 1), Q_c)  # (B, T, 16)
                grads["W_qc"] += h_final.reshape(B * T, D).T @ dQ_c.reshape(B * T, 16)
                dh_final += (dQ_c.reshape(B * T, 16) @ p["W_qc"].T).reshape(B, T, D)
                grads["W_kc"] += cache["h1"].reshape(B * T, D).T @ dK_c.reshape(B * T, 16)
                dh1_from_copy += (dK_c.reshape(B * T, 16) @ p["W_kc"].T).reshape(B, T, D)

            # --- Layer 4: Compact Residual FFN Backward ---
            dh4_pre, dgamma_4 = rmsnorm_backward(dh_final, cache["c_rn4"])
            grads["gamma_4"] += dgamma_4
            dh3 = dh4_pre.copy()
            df2_2d = dh4_pre.reshape(B * T, D)
            f1_act_2d = cache["f1_act"].reshape(B * T, c.d_ffn)
            grads["W_f2"] += f1_act_2d.T @ df2_2d
            grads["b_f2"] += np.sum(df2_2d, axis=0)
            df1_act = (df2_2d @ p["W_f2"].T).reshape(B, T, c.d_ffn)
            df1_pre = gelu_backward(df1_act, cache["c_gelu_f"])
            df1_2d = df1_pre.reshape(B * T, c.d_ffn)
            h3_2d = cache["h3"].reshape(B * T, D)
            grads["W_f1"] += h3_2d.T @ df1_2d
            grads["b_f1"] += np.sum(df1_2d, axis=0)
            dh3 += (df1_2d @ p["W_f1"].T).reshape(B, T, D)

            # --- Layer 3: Layer 2 Compositional Causal Attention Backward ---
            dh3_pre, dgamma_3 = rmsnorm_backward(dh3, cache["c_rn3"])
            grads["gamma_3"] += dgamma_3
            dh2_attn, dW_Q2, dW_K2, dW_V2, dW_O2 = causal_attn_backward(dh3_pre, cache["c_attn2"])
            grads["W_Q2"] += dW_Q2
            grads["W_K2"] += dW_K2
            grads["W_V2"] += dW_V2
            grads["W_O2"] += dW_O2
            dh2_total = dh3_pre + dh2_attn  # (B, T, D)
        else:
            dm_read_dec = np.zeros((B, T, c.ws_dv), dtype=np.float64)
            dh2_total = np.zeros((B, T, D), dtype=np.float64)

        # --- Layer 2: Causal Workspace + Transport + ALU + Routed BPTT ---
        step_caches = cache["step_caches"]
        beta_r = cache["beta_r"]
        beta_m = cache["beta_m"]
        W_in_2d = p["W_in"].transpose(1, 0, 2).reshape(2 * D, c.n_routes * c.route_width)
        dW_in_2d = np.zeros_like(W_in_2d)

        if dws_final is not None:
            dK_next = dws_final.K.copy()
            dV_next = dws_final.V.copy()
            du_next = dws_final.u.copy()
        else:
            dK_next = np.zeros((B, c.ws_slots, c.ws_dk), dtype=np.float64)
            dV_next = np.zeros((B, c.ws_slots, c.ws_dv), dtype=np.float64)
            du_next = np.zeros((B, c.ws_slots), dtype=np.float64)
        dh1 = np.zeros((B, T, D), dtype=np.float64)
        dsw_bridge = np.zeros((B, T, 4), dtype=np.float64)
        dalpha_blend = np.zeros((B, T, 4), dtype=np.float64)

        for t in range(T - 1, -1, -1):
            sc = step_caches[t]
            h1_t = sc["h1_t"]
            K_t, V_t, u_t = sc["K_t"], sc["V_t"], sc["u_t"]
            h2_t = sc["h2_t"]

            dh2_t = dh2_total[:, t, :].copy()

            # 2.6 Workspace Writeback Backward
            if c.workspace_open:
                k_w, v_w = sc["k_w"], sc["v_w"]
                g_w, g_ov = sc["g_w"], sc["g_ov"]
                a_free, sim_m, a_match = sc["a_free"], sc["sim_m"], sc["a_match"]
                a_w, w_eff = sc["a_w"], sc["w_eff"]

                # K_next = (1 - w_eff)*K_t + w_eff*k_w
                # V_next = (1 - w_eff)*V_t + w_eff*v_w
                # u_next = u_t + w_eff*(1 - u_t)
                dK_t = dK_next * (1.0 - w_eff[:, :, None])
                dV_t = dV_next * (1.0 - w_eff[:, :, None])
                du_t = du_next * (1.0 - w_eff)

                dw_eff = (
                    np.sum(dK_next * (k_w[:, None, :] - K_t), axis=-1)
                    + np.sum(dV_next * (v_w[:, None, :] - V_t), axis=-1)
                    + du_next * (1.0 - u_t)
                )  # (B, M)

                dk_w = np.sum(dK_next * w_eff[:, :, None], axis=1)  # (B, dk)
                dv_w = np.sum(dV_next * w_eff[:, :, None], axis=1)  # (B, dv)

                # w_eff = g_w * a_w
                dg_w = np.sum(dw_eff * a_w, axis=-1)  # (B,)
                da_w = dw_eff * g_w[:, None]  # (B, M)

                # a_w = g_ov * a_match + (1 - g_ov) * a_free
                dg_ov = np.sum(da_w * (a_match - a_free), axis=-1)
                da_match = da_w * g_ov[:, None]
                da_free = da_w * (1.0 - g_ov[:, None])

                # a_free = softmax(-12*u_t - 2*slot_idx)
                dfree_logits = softmax_backward(a_free, da_free, axis=-1)
                du_t += -12.0 * dfree_logits

                # a_match = softmax(beta_m * sim_m)
                dmatch_logits = softmax_backward(a_match, da_match, axis=-1)
                grads["log_beta_m"][0] += beta_m * float(np.sum(dmatch_logits * sim_m))
                dsim_m = beta_m * dmatch_logits  # (B, M)
                dK_t += dsim_m[:, :, None] * k_w[:, None, :]
                dk_w += np.einsum("bm,bmk->bk", dsim_m, K_t)

                # Gate & key/value projections from h2_t
                dg_w_pre = dg_w * g_w * (1.0 - g_w)
                grads["b_gw"][0] += float(np.sum(dg_w_pre))
                grads["w_gw"] += h2_t.T @ dg_w_pre
                dh2_t += dg_w_pre[:, None] * p["w_gw"][None, :]

                dg_ov_pre = dg_ov * g_ov * (1.0 - g_ov)
                grads["b_gov"][0] += float(np.sum(dg_ov_pre))
                grads["w_gov"] += h2_t.T @ dg_ov_pre
                dh2_t += dg_ov_pre[:, None] * p["w_gov"][None, :]

                dv_w_pre = dv_w * (1.0 - v_w * v_w)
                grads["W_v_ws"] += h2_t.T @ dv_w_pre
                dh2_t += dv_w_pre @ p["W_v_ws"].T

                dk_w_raw = l2norm_backward(dk_w, sc["c_knorm"])
                grads["W_k_ws"] += h2_t.T @ dk_w_raw
                dh2_t += dk_w_raw @ p["W_k_ws"].T
            else:
                dK_t, dV_t, du_t = dK_next, dV_next, du_next

            # 2.5 Compute-Enriched Residual RMSNorm Backward
            dh2_pre, dgamma_2 = rmsnorm_backward(dh2_t, sc["c_rn2_t"])
            grads["gamma_2"] += dgamma_2
            dh1_t = dh2_pre.copy()
            du_in_t = np.zeros((B, 2 * D), dtype=np.float64)
            dh_comb_t = np.zeros((B, D), dtype=np.float64)

            # 2.4 Adaptive 4-Pathway Routed Compute Backward
            if c.routed_open:
                drouted = dh2_pre
                grads["b_out"] += np.sum(drouted, axis=0)
                g_route_t, g_eff_t = sc["g_route_t"], sc["g_eff_t"]
                act_t, p_out_t = sc["act_t"], sc["p_out_t"]

                dg_eff = np.einsum("bd,bkd->bk", drouted, p_out_t)
                dg_route = dg_eff * self.pathway_mask[None, :]
                dg_logits = softmax_backward(g_route_t, dg_route, axis=-1)
                grads["W_g"] += h1_t.T @ dg_logits
                grads["b_g"] += np.sum(dg_logits, axis=0)
                dh1_t += dg_logits @ p["W_g"].T

                dp_out = drouted[:, None, :] * g_eff_t[:, :, None]  # (B, K, D)
                grads["W_out"] += np.einsum("bkr,bkd->krd", act_t, dp_out)
                dact = np.einsum("bkd,krd->bkr", dp_out, p["W_out"])
                dpre_act = gelu_backward(dact, sc["c_gelu_r"])  # (B, K, R)
                grads["b_in"] += np.sum(dpre_act, axis=0)
                dpre_2d = dpre_act.reshape(B, c.n_routes * c.route_width)
                dW_in_2d += sc["u_in_t"].T @ dpre_2d
                du_in_t += dpre_2d @ W_in_2d.T

            # 2.3 Native Compiled Neural ALU Backward
            dregs_t = np.zeros((B, 4), dtype=np.float64)
            dg_op_t = np.zeros((B, c.n_alu_ops), dtype=np.float64)
            dr_out_t = np.zeros((B,), dtype=np.float64)
            if dregs_ext is not None:
                dregs_t += dregs_ext[:, t, :]
            if dg_op_ext is not None:
                dg_op_t += dg_op_ext[:, t, :]
            if dr_out_ext is not None:
                dr_out_t += dr_out_ext[:, t]

            dalu_raw_t = np.zeros((B, c.n_alu_ops), dtype=np.float64)
            if c.alu_open:
                dalu_delta = dh2_pre
                g_alu_t = sc["g_alu_t"]
                alu_proj_t = sc["alu_proj_t"]
                dg_alu = np.sum(dalu_delta * alu_proj_t, axis=-1)
                dg_alu_pre = dg_alu * g_alu_t * (1.0 - g_alu_t)
                grads["b_alu_gate"][0] += float(np.sum(dg_alu_pre))
                grads["w_alu_gate"] += sc["h_comb_t"].T @ dg_alu_pre
                dh_comb_t += dg_alu_pre[:, None] * p["w_alu_gate"][None, :]

                dalu_proj = dalu_delta * g_alu_t[:, None]
                grads["W_alu_out"] += sc["alu_feat_t"].T @ dalu_proj
                grads["b_alu_out"] += np.sum(dalu_proj, axis=0)
                dalu_feat = dalu_proj @ p["W_alu_out"].T
                dalu_raw_from_feat, dr_out_from_feat = alu_features_backward(dalu_feat, sc["c_alufeat"])
                dalu_raw_t += dalu_raw_from_feat
                dr_out_t += dr_out_from_feat

            # r_out = sum(g_op * alu_raw)
            dg_op_t += dr_out_t[:, None] * sc["alu_raw_t"]
            dalu_raw_t += dr_out_t[:, None] * sc["g_op_t"]

            dop_logits = softmax_backward(sc["g_op_t"], dg_op_t, axis=-1)
            grads["W_op_gate"] += sc["u_in_t"].T @ dop_logits
            grads["b_op_gate"] += np.sum(dop_logits, axis=0)
            du_in_t += dop_logits @ p["W_op_gate"].T

            dregs_t += NativeNeuralALU.backward(dalu_raw_t, sc["c_alu"])
            if c.use_scalar_bridge and c.bridge_open and cache["c_bridge"] is not None:
                sw_r_all = cache["c_bridge"][5]
                ab_all = cache["c_bridge"][8]
                ab_t = ab_all[:, t, :]
                dsw_bridge[:, t, :] = dregs_t * ab_t
                dalpha_blend[:, t, :] = dregs_t * (sw_r_all[:, t, :] - sc["regs_trunk_t"])
                dregs_trunk_t = dregs_t * (1.0 - ab_t)
            else:
                dregs_trunk_t = dregs_t
            # regs_trunk_t = 16.0 * (h_comb_t @ W_reg_read + b_reg_read)
            dregs_scaled = 16.0 * dregs_trunk_t
            grads["W_reg_read"] += sc["h_comb_t"].T @ dregs_scaled
            grads["b_reg_read"] += np.sum(dregs_scaled, axis=0)
            dh_comb_t += dregs_scaled @ p["W_reg_read"].T

            # 2.2 Directed Transport Bridge Backward
            dz1_tr_t = du_in_t[:, :D] + dh_comb_t
            dm_tr_t = du_in_t[:, D:] + dh_comb_t

            if c.transport_open:
                grads["W_tr"] += h1_t.T @ dz1_tr_t
                dh1_t += dz1_tr_t @ p["W_tr"].T

            dm_read_t = dm_read_dec[:, t, :].copy()
            if c.workspace_open:
                grads["W_tr_ws"] += sc["m_read_t"].T @ dm_tr_t
                dm_read_t += dm_tr_t @ p["W_tr_ws"].T

                # 2.1 Workspace Read Backward
                attn_r, read_w, sim_r = sc["attn_r"], sc["read_w"], sc["sim_r"]
                q_t = sc["q_t"]
                dread_w = np.einsum("bv,bmv->bm", dm_read_t, V_t)
                dV_t += read_w[:, :, None] * dm_read_t[:, None, :]

                dattn_r = dread_w * u_t
                du_t += dread_w * attn_r

                dscores_r = softmax_backward(attn_r, dattn_r, axis=-1)
                grads["log_beta_r"][0] += beta_r * float(np.sum(dscores_r * sim_r))
                du_t += 8.0 * dscores_r
                dsim_r = beta_r * dscores_r
                dK_t += dsim_r[:, :, None] * q_t[:, None, :]
                dq_t = np.einsum("bm,bmk->bk", dsim_r, K_t)

                dq_raw = l2norm_backward(dq_t, sc["c_qnorm"])
                grads["W_q_ws"] += h1_t.T @ dq_raw
                dh1_t += dq_raw @ p["W_q_ws"].T

            dh1[:, t, :] = dh1_t
            dK_next, dV_next, du_next = dK_t, dV_t, du_t

        grads["W_in"] += dW_in_2d.reshape(2 * D, c.n_routes, c.route_width).transpose(1, 0, 2)
        dh1 += dh1_from_copy

        # Optional Module A (v0.1): PreNormScalarAttentionBridge Contextual Convex Blend Backward
        h1_2d = cache["h1"].reshape(B * T, D)
        if c.use_scalar_bridge and c.bridge_open and cache["c_bridge"] is not None:
            v_num, Q_r, K_r, alpha_r, s_r, sw_r, th_bs, g_blend, _ = cache["c_bridge"]
            # alpha_blend = th_bs * g_blend, th_bs = tanh(2 * bridge_scale)
            dth_bs = np.sum(dalpha_blend * g_blend, axis=(0, 1))  # (4,)
            grads["bridge_scale"] += dth_bs * 2.0 * (1.0 - th_bs * th_bs)
            dg_blend = dalpha_blend * th_bs[None, None, :]
            dg_blend_pre = dg_blend * g_blend * (1.0 - g_blend)  # (B, T, 4)
            grads["b_blend"] += np.sum(dg_blend_pre, axis=(0, 1))
            grads["W_blend"] += h1_2d.T @ dg_blend_pre.reshape(B * T, 4)
            dh1 += (dg_blend_pre.reshape(B * T, 4) @ p["W_blend"].T).reshape(B, T, D)

            grads["W_reg_bridge"] += s_r.reshape(B * T, 2).T @ dsw_bridge.reshape(B * T, 4)
            ds_r = dsw_bridge @ p["W_reg_bridge"].T  # (B, T, 2)
            if ds_r_ext is not None:
                ds_r = ds_r + ds_r_ext
            dalpha_r = np.einsum("bih,bj->bhij", ds_r, v_num)  # (B, 2, T, T)
            dscores_b = softmax_backward(alpha_r, dalpha_r, axis=-1) / math.sqrt(8.0)
            dQ_r = np.matmul(dscores_b, K_r)  # (B, 2, T, 8)
            dK_r = np.matmul(dscores_b.transpose(0, 1, 3, 2), Q_r)  # (B, 2, T, 8)
            dQ_r_2d = dQ_r.transpose(0, 2, 1, 3).reshape(B * T, 16)
            dK_r_2d = dK_r.transpose(0, 2, 1, 3).reshape(B * T, 16)
            grads["W_rq"] += h1_2d.T @ dQ_r_2d
            grads["W_rk"] += h1_2d.T @ dK_r_2d
            dh1 += (dQ_r_2d @ p["W_rq"].T + dK_r_2d @ p["W_rk"].T).reshape(B, T, D)

        # --- ANLU Auxiliary Heads Backward ---
        if dtype_logits is not None:
            dt_2d = dtype_logits.reshape(B * T, c.n_types)
            grads["W_type"] += h1_2d.T @ dt_2d
            grads["b_type"] += np.sum(dt_2d, axis=0)
            dh1 += (dt_2d @ p["W_type"].T).reshape(B, T, D)

        if dconcept_vec is not None:
            dconcept_raw = l2norm_backward(dconcept_vec, cache["c_cnorm"])
            dc_2d = dconcept_raw.reshape(B * T, c.d_concept)
            grads["W_concept"] += h1_2d.T @ dc_2d
            grads["b_concept"] += np.sum(dc_2d, axis=0)
            dh1 += (dc_2d @ p["W_concept"].T).reshape(B, T, D)

        # --- Layer 1: Causal Self-Attention Backward ---
        dh1_pre, dgamma_1 = rmsnorm_backward(dh1, cache["c_rn1"])
        grads["gamma_1"] += dgamma_1
        demb = dh1_pre.copy()
        dx1_norm, dW_Q1, dW_K1, dW_V1, dW_O1 = causal_attn_backward(dh1_pre, cache["c_attn1"])
        grads["W_Q1"] += dW_Q1
        grads["W_K1"] += dW_K1
        grads["W_V1"] += dW_V1
        grads["W_O1"] += dW_O1
        demb += rmsnorm_unit_backward(dx1_norm, cache["c_ln0"])

        # --- Layer 0: Embeddings Backward ---
        grads["P"][:T, :] += np.sum(demb, axis=0)
        oov_embeds = cache["oov_embeds"] or {}
        for b in range(B):
            for t in range(T):
                if (b, t) not in oov_embeds:
                    grads["E"][token_ids[b, t]] += demb[b, t]

        if return_dws_init:
            return grads, WorkspaceState(K=dK_next, V=dV_next, u=du_next)
        return grads

    # ------------------------------------------------------------------
    # Free-Running Autoregressive Generation (No Teacher Forcing!)
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt_ids: List[int],
        vocab: UnifiedVocab,
        max_new_tokens: int = 20,
        ws_init: Optional[WorkspaceState] = None,
        oov_map: Optional[Dict[int, np.ndarray]] = None,
        interventions: Optional[dict] = None,
    ) -> dict:
        """Greedy free-running autoregressive generation until <EOS> or max_new_tokens."""
        seq = list(prompt_ids)
        generated_ids: List[int] = []
        oov_embeds = None
        if oov_map:
            oov_embeds = {(0, pos): vec for pos, vec in oov_map.items()}

        last_out = None
        for _ in range(max_new_tokens):
            if len(seq) >= self.cfg.max_seq_len:
                break
            x = np.array([seq], dtype=np.int64)
            out = self.forward(
                x,
                ws_init=ws_init,
                oov_embeds=oov_embeds,
                interventions=interventions,
                return_cache=False,
                meter_kind="generation",
            )
            last_out = out
            next_id = int(np.argmax(out["logits"][0, -1]))
            seq.append(next_id)
            generated_ids.append(next_id)
            if next_id == vocab.eos_id:
                break

        # Final forward pass on complete turn to capture post-EOS persistent workspace state
        if last_out is None:
            x = np.array([seq], dtype=np.int64)
            last_out = self.forward(x, ws_init=ws_init, oov_embeds=oov_embeds, meter_kind="generation")

        clean_ids = [i for i in generated_ids if i != vocab.eos_id]
        prompt_last = len(prompt_ids) - 1
        return {
            "prompt_ids": list(prompt_ids),
            "generated_ids": generated_ids,
            "generated_text": vocab.decode(clean_ids, skip_special=True),
            "full_text": vocab.decode(seq, skip_special=False),
            "eos_reached": (len(generated_ids) > 0 and generated_ids[-1] == vocab.eos_id),
            "ws_final": last_out["ws_final"],
            "alu_regs_at_prompt_end": last_out["regs"][0, prompt_last].copy(),
            "alu_op_probs_at_prompt_end": last_out["g_op"][0, prompt_last].copy(),
            "alu_r_out_at_prompt_end": float(last_out["r_out"][0, prompt_last]),
            "route_probs_at_prompt_end": last_out["g_route"][0, prompt_last].copy(),
            "g_mem_out_at_prompt_end": float(last_out["g_mem_out"][0, prompt_last]),
            "ws_usage_final": last_out["ws_final"].u[0].copy(),
        }

    # ------------------------------------------------------------------
    # Function-Preserving Developmental Transformations
    # ------------------------------------------------------------------

    def reclaim_pathway_asymmetric(self, k_idx: int, rng: np.random.Generator) -> dict:
        """CIE-FV02 / GLM02 Exp 3: Asymmetric zero-perturbation slot reactivation (W_out=0, W_in!=0).

        Produces exact 0.0 step-0 logit perturbation while preserving strictly nonzero
        gradient on W_out[k_idx] for new-task acquisition.
        """
        c = self.cfg
        assert 0 <= k_idx < c.n_routes
        self.params["W_in"][k_idx] = rng.normal(0.0, 0.08, size=(2 * c.d_model, c.route_width))
        self.params["b_in"][k_idx] = np.zeros(c.route_width, dtype=np.float64)
        self.params["W_out"][k_idx] = np.zeros((c.route_width, c.d_model), dtype=np.float64)
        return {"reclaimed_pathway": k_idx, "mode": "asymmetric_zero_output"}

    def expand_vocab_preserving(self, vocab: UnifiedVocab, word: str) -> int:
        """Function-preserving vocabulary expansion: appends row without altering existing logits."""
        idx = vocab.add_token(word)
        if idx < self.cfg.vocab_size:
            return idx
        new_e = vocab.char_hash_embed(word)[None, :]
        self.params["E"] = np.concatenate([self.params["E"], new_e], axis=0)
        # Initialize bias to -10.0 so existing prompts have negligible probability shift
        self.params["b_vocab"] = np.concatenate([self.params["b_vocab"], np.array([-10.0])], axis=0)
        self.cfg.vocab_size = self.params["E"].shape[0]
        return idx

    def copy_params(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_params(self, state: Dict[str, np.ndarray]) -> None:
        for k, v in state.items():
            self.params[k] = v.copy()


# ---------------------------------------------------------------------------
# Matched Parameter-Count Conventional Autoregressive LM Control (CTRL-CONV-LM)
# ---------------------------------------------------------------------------

class ConventionalLM:
    """Conventional 2-layer causal Transformer LM matched to ~99K trainable parameters.

    No NativeNeuralALU, no persistent associative workspace, no directed transport bridge W_tr,
    no adaptive routed compute slots, no ANLU auxiliary heads.
    """

    def __init__(self, vocab_size: int = 256, d_model: int = 64, max_seq_len: int = 64,
                 n_heads: int = 4, d_ffn: int = 178, seed: int = 20261203):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.n_heads = n_heads
        self.d_ffn = d_ffn
        self.meter = FlopMeter()
        rng = np.random.default_rng(seed)

        def randn(shape, scale=0.10):
            return rng.normal(0.0, scale, size=shape).astype(np.float64)

        self.params: Dict[str, np.ndarray] = {
            "E": randn((vocab_size, d_model), 0.12),
            "P": randn((max_seq_len, d_model), 0.05),
            "W_Q1": randn((d_model, d_model)), "W_K1": randn((d_model, d_model)),
            "W_V1": randn((d_model, d_model)), "W_O1": randn((d_model, d_model)),
            "gamma_1": np.ones(d_model, dtype=np.float64),
            "W_f1a": randn((d_model, d_ffn)), "b_f1a": np.zeros(d_ffn, dtype=np.float64),
            "W_f1b": randn((d_ffn, d_model)), "b_f1b": np.zeros(d_model, dtype=np.float64),
            "gamma_2": np.ones(d_model, dtype=np.float64),
            "W_Q2": randn((d_model, d_model)), "W_K2": randn((d_model, d_model)),
            "W_V2": randn((d_model, d_model)), "W_O2": randn((d_model, d_model)),
            "gamma_3": np.ones(d_model, dtype=np.float64),
            "W_f2a": randn((d_model, d_ffn)), "b_f2a": np.zeros(d_ffn, dtype=np.float64),
            "W_f2b": randn((d_ffn, d_model)), "b_f2b": np.zeros(d_model, dtype=np.float64),
            "gamma_4": np.ones(d_model, dtype=np.float64),
            "log_temp": np.array([math.log(8.0)], dtype=np.float64),
            "b_vocab": np.zeros(vocab_size, dtype=np.float64),
        }
        self._flops_per_token_fwd = 2.0 * float(
            2 * (4 * d_model * d_model + 2 * d_model * d_ffn) + d_model * vocab_size
        )

    def count_parameters(self) -> Dict[str, int]:
        return {"total_trainable": sum(int(v.size) for v in self.params.values())}

    def forward(self, token_ids: np.ndarray, return_cache: bool = False, meter_kind: str = "forward") -> dict:
        p = self.params
        B, T = token_ids.shape
        flops = self._flops_per_token_fwd * (B * T)
        if meter_kind == "forward":
            self.meter.forward_flops += flops
            self.meter.forward_tokens += int(B * T)
        elif meter_kind == "generation":
            self.meter.generation_flops += flops

        emb = p["E"][token_ids] + p["P"][None, :T, :]
        x0, c_ln0 = rmsnorm_unit_forward(emb)
        a1, _, c_a1 = causal_attn_forward(x0, p["W_Q1"], p["W_K1"], p["W_V1"], p["W_O1"], self.n_heads)
        h1, c_rn1 = rmsnorm_forward(emb + a1, p["gamma_1"])

        f1a, c_g1 = gelu_forward(h1 @ p["W_f1a"] + p["b_f1a"])
        h2, c_rn2 = rmsnorm_forward(h1 + f1a @ p["W_f1b"] + p["b_f1b"], p["gamma_2"])

        a2, _, c_a2 = causal_attn_forward(h2, p["W_Q2"], p["W_K2"], p["W_V2"], p["W_O2"], self.n_heads)
        h3, c_rn3 = rmsnorm_forward(h2 + a2, p["gamma_3"])

        f2a, c_g2 = gelu_forward(h3 @ p["W_f2a"] + p["b_f2a"])
        h4, c_rn4 = rmsnorm_forward(h3 + f2a @ p["W_f2b"] + p["b_f2b"], p["gamma_4"])

        o_t, c_on = l2norm_forward(h4)
        E_norm, c_en = l2norm_forward(p["E"])
        temp = float(np.exp(np.clip(p["log_temp"][0], -2.0, 4.0)))
        logits = temp * (o_t @ E_norm.T) + p["b_vocab"][None, None, :]

        res = {"logits": logits, "h1": h1, "h_final": h4}
        if return_cache:
            res["cache"] = {
                "token_ids": token_ids, "c_ln0": c_ln0, "c_a1": c_a1, "c_rn1": c_rn1,
                "h1": h1, "f1a": f1a, "c_g1": c_g1, "c_rn2": c_rn2,
                "c_a2": c_a2, "c_rn3": c_rn3, "h3": h3, "f2a": f2a, "c_g2": c_g2,
                "c_rn4": c_rn4, "o_t": o_t, "c_on": c_on, "E_norm": E_norm, "c_en": c_en, "temp": temp,
            }
        return res

    def backward(self, cache: dict, dlogits: np.ndarray) -> Dict[str, np.ndarray]:
        p = self.params
        token_ids = cache["token_ids"]
        B, T = token_ids.shape
        D = self.d_model
        self.meter.backward_flops += 2.0 * self._flops_per_token_fwd * (B * T)
        self.meter.backward_tokens += int(B * T)

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        temp = cache["temp"]
        o_2d = cache["o_t"].reshape(B * T, D)
        E_norm = cache["E_norm"]
        dl_2d = dlogits.reshape(B * T, self.vocab_size)
        grads["b_vocab"] += np.sum(dlogits, axis=(0, 1))
        grads["log_temp"][0] += temp * float(np.sum(dl_2d * (o_2d @ E_norm.T)))
        do_t = (temp * (dl_2d @ E_norm)).reshape(B, T, D)
        grads["E"] += l2norm_backward(temp * (dl_2d.T @ o_2d), cache["c_en"])

        dh4 = l2norm_backward(do_t, cache["c_on"])
        dh4_pre, dg4 = rmsnorm_backward(dh4, cache["c_rn4"])
        grads["gamma_4"] += dg4
        dh3 = dh4_pre.copy()
        d2_2d = dh4_pre.reshape(B * T, D)
        f2a_2d = cache["f2a"].reshape(B * T, self.d_ffn)
        grads["W_f2b"] += f2a_2d.T @ d2_2d
        grads["b_f2b"] += np.sum(d2_2d, axis=0)
        df2a = gelu_backward((d2_2d @ p["W_f2b"].T).reshape(B, T, self.d_ffn), cache["c_g2"])
        df2a_2d = df2a.reshape(B * T, self.d_ffn)
        grads["W_f2a"] += cache["h3"].reshape(B * T, D).T @ df2a_2d
        grads["b_f2a"] += np.sum(df2a_2d, axis=0)
        dh3 += (df2a_2d @ p["W_f2a"].T).reshape(B, T, D)

        dh3_pre, dg3 = rmsnorm_backward(dh3, cache["c_rn3"])
        grads["gamma_3"] += dg3
        da2, dQ2, dK2, dV2, dO2 = causal_attn_backward(dh3_pre, cache["c_a2"])
        grads["W_Q2"] += dQ2; grads["W_K2"] += dK2; grads["W_V2"] += dV2; grads["W_O2"] += dO2
        dh2 = dh3_pre + da2

        dh2_pre, dg2 = rmsnorm_backward(dh2, cache["c_rn2"])
        grads["gamma_2"] += dg2
        dh1 = dh2_pre.copy()
        d1_2d = dh2_pre.reshape(B * T, D)
        f1a_2d = cache["f1a"].reshape(B * T, self.d_ffn)
        grads["W_f1b"] += f1a_2d.T @ d1_2d
        grads["b_f1b"] += np.sum(d1_2d, axis=0)
        df1a = gelu_backward((d1_2d @ p["W_f1b"].T).reshape(B, T, self.d_ffn), cache["c_g1"])
        df1a_2d = df1a.reshape(B * T, self.d_ffn)
        grads["W_f1a"] += cache["h1"].reshape(B * T, D).T @ df1a_2d
        grads["b_f1a"] += np.sum(df1a_2d, axis=0)
        dh1 += (df1a_2d @ p["W_f1a"].T).reshape(B, T, D)

        dh1_pre, dg1 = rmsnorm_backward(dh1, cache["c_rn1"])
        grads["gamma_1"] += dg1
        da1, dQ1, dK1, dV1, dO1 = causal_attn_backward(dh1_pre, cache["c_a1"])
        grads["W_Q1"] += dQ1; grads["W_K1"] += dK1; grads["W_V1"] += dV1; grads["W_O1"] += dO1
        demb = dh1_pre + rmsnorm_unit_backward(da1, cache["c_ln0"])
        grads["P"][:T] += np.sum(demb, axis=0)
        for b in range(B):
            for t in range(T):
                grads["E"][token_ids[b, t]] += demb[b, t]
        return grads

    def generate(self, prompt_ids: List[int], vocab: UnifiedVocab, max_new_tokens: int = 20) -> dict:
        seq = list(prompt_ids)
        gen = []
        for _ in range(max_new_tokens):
            if len(seq) >= self.max_seq_len:
                break
            out = self.forward(np.array([seq], dtype=np.int64), meter_kind="generation")
            nxt = int(np.argmax(out["logits"][0, -1]))
            seq.append(nxt)
            gen.append(nxt)
            if nxt == vocab.eos_id:
                break
        clean = [i for i in gen if i != vocab.eos_id]
        return {
            "generated_ids": gen,
            "generated_text": vocab.decode(clean, skip_special=True),
            "eos_reached": (len(gen) > 0 and gen[-1] == vocab.eos_id),
        }
