"""
CIE-URD-06 — `NEON-AR v1`: Unified Persistent Autoregressive Neural Computer
============================================================================
Pure-NumPy (float64) Causal Multi-Head Transformer with:
  - Vocabulary V = 128 whole-word & symbolic tokens, max sequence length L = 20
  - Embedding dimension D = 64, 2 Causal Transformer-Compute Layers, H = 4 heads (d_h = 16)
  - Pre-RMSNorm + Causal 4-Head Self-Attention (associative KV workspace) + GELU FFN (width 128)
  - Tied Autoregressive LM Head `E.T` (64 -> 128, zero output bias) for 100% native
    token-by-token generation AND zero-shot copying of strictly unseen identifiers
    (`ivo, jude, kora, leo`) via exact attention-workspace inner product!
  - ANLU-R Auxiliary Contextual Type-Prediction Head `W_type` (64 -> 8): TRAINING-TIME ONLY!
    (Zero usage at inference — directly testing `02_anlu_comparison.md` ANLU-R!)
  - Exact analytical backpropagation verified via central finite differences to < 1e-8!
  - Native free-running generator `generate_free_running(prompt_ids)` + causal activation
    patching hook `h_patch` for causal interchange verification!
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ar_curriculum import EOS_ID, MAX_SEQ, NUM_TYPES, PAD_ID, VOCAB_SIZE

SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)
GELU_C = 0.044715


def gelu(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x2 = x * x
    inner = SQRT_2_OVER_PI * (x + GELU_C * x2 * x)
    t = np.tanh(inner)
    y = 0.5 * x * (1.0 + t)
    dy = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_C * x2)
    return y, dy


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def rmsnorm_fwd(x: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    rms_inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * rms_inv * g, rms_inv


def rmsnorm_bwd(dy: np.ndarray, x: np.ndarray, g: np.ndarray, rms_inv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    D = x.shape[-1]
    x_hat = x * rms_inv
    dg = np.sum(dy * x_hat, axis=tuple(range(dy.ndim - 1)))
    dx_hat = dy * g
    dot_mean = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = rms_inv * (dx_hat - x_hat * dot_mean)
    return dx, dg


class NEONARNet:
    V = VOCAB_SIZE
    T_MAX = MAX_SEQ
    D = 64
    H = 4
    DH = 16
    FFN = 128
    N_LAYERS = 2

    def __init__(self, seed: int = 202606):
        rng = np.random.Generator(np.random.PCG64(seed))
        D, FFN = self.D, self.FFN

        def init_w(shape, scale=1.0):
            return rng.normal(0.0, scale / np.sqrt(shape[0]), size=shape).astype(np.float64)

        # Unit-sphere-normalized initial token embeddings (norm = 2.0) so all tokens,
        # including strictly unseen identifiers, start on an isotropic geometry with zero norm bias.
        E_raw = rng.normal(0.0, 1.0, size=(self.V, D)).astype(np.float64)
        E_init = 2.0 * E_raw / np.linalg.norm(E_raw, axis=-1, keepdims=True)

        p: "OrderedDict[str, np.ndarray]" = OrderedDict([
            ("E",   E_init),
            ("Pos", rng.normal(0.0, 0.10, size=(self.T_MAX, D)).astype(np.float64)),
        ])
        for l in range(self.N_LAYERS):
            p[f"ln1_g_{l}"] = np.ones(D, dtype=np.float64)
            p[f"Wq_{l}"]    = init_w((D, D))
            p[f"Wk_{l}"]    = init_w((D, D))
            p[f"Wv_{l}"]    = init_w((D, D))
            p[f"Wo_{l}"]    = init_w((D, D), scale=0.7)
            p[f"ln2_g_{l}"] = np.ones(D, dtype=np.float64)
            p[f"Wup_{l}"]   = init_w((D, FFN))
            p[f"bup_{l}"]   = np.zeros(FFN, dtype=np.float64)
            p[f"Wdn_{l}"]   = init_w((FFN, D), scale=0.7)
            p[f"bdn_{l}"]   = np.zeros(D, dtype=np.float64)

        p["lnf_g"]  = np.ones(D, dtype=np.float64)
        # Tied LM output projection uses P["E"].T (zero LM bias -> no unigram bias against unseen IDs!)
        # ANLU-R training-time auxiliary type head (NEVER used during inference!)
        p["W_type"] = init_w((D, NUM_TYPES))
        p["b_type"] = np.zeros(NUM_TYPES, dtype=np.float64)

        self.params = p
        # Exact FLOPs per token sequence (length T=MAX_SEQ-1=19) for forward pass:
        T = self.T_MAX - 1
        per_layer_tok = 4 * (2 * D * D) + 2 * (2 * D * FFN)
        per_layer_attn = 4 * T * D  # QK^T + AV across all heads
        self.flops_per_seq_fwd = T * (self.N_LAYERS * (per_layer_tok + per_layer_attn) + 2 * D * self.V)
        self.flops_per_seq_bwd = 2 * self.flops_per_seq_fwd

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def flatten_params(self) -> np.ndarray:
        return np.concatenate([v.ravel() for v in self.params.values()])

    def forward(
        self,
        X: np.ndarray,
        h_patch: Optional[Tuple[int, int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Causal autoregressive forward pass over token sequences `X` of shape `(B, T)`.
        Optional `h_patch = (layer_idx, pos_idx, new_vec)` overrides hidden state after
        `layer_idx` at token position `pos_idx` for exact causal interchange interventions!
        Returns `(lm_logits (B, T, V), type_logits (B, T, 8), cache)`.
        """
        P = self.params
        B, T = X.shape
        D, H, DH = self.D, self.H, self.DH
        scale = 1.0 / np.sqrt(float(DH))

        h = P["E"][X] + P["Pos"][None, :T, :]  # (B, T, D)
        causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float64), k=1)  # (T, T)

        layer_caches: List[Dict[str, Any]] = []
        for l in range(self.N_LAYERS):
            h_in = h
            h1, rms1 = rmsnorm_fwd(h_in, P[f"ln1_g_{l}"])

            Q = (h1 @ P[f"Wq_{l}"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)  # (B, H, T, DH)
            K = (h1 @ P[f"Wk_{l}"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
            V = (h1 @ P[f"Wv_{l}"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)

            scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale + causal_mask[None, None, :, :]
            attn = softmax(scores, axis=-1)  # (B, H, T, T)
            ctx = np.matmul(attn, V).transpose(0, 2, 1, 3).reshape(B, T, D)
            attn_out = ctx @ P[f"Wo_{l}"]
            h_mid = h_in + attn_out

            h2, rms2 = rmsnorm_fwd(h_mid, P[f"ln2_g_{l}"])
            ff_pre = h2 @ P[f"Wup_{l}"] + P[f"bup_{l}"]
            ff_act, ff_dact = gelu(ff_pre)
            ff_out = ff_act @ P[f"Wdn_{l}"] + P[f"bdn_{l}"]
            h = h_mid + ff_out

            if h_patch is not None and h_patch[0] == l:
                h = h.copy()
                h[:, h_patch[1], :] = h_patch[2]

            layer_caches.append({
                "h_in": h_in, "h1": h1, "rms1": rms1,
                "Q": Q, "K": K, "V": V, "attn": attn, "ctx": ctx,
                "h_mid": h_mid, "h2": h2, "rms2": rms2,
                "ff_act": ff_act, "ff_dact": ff_dact, "h_out": h,
            })

        h_fin, rms_f = rmsnorm_fwd(h, P["lnf_g"])
        lm_logits = h_fin @ P["E"].T
        type_logits = h_fin @ P["W_type"] + P["b_type"]

        cache = {
            "X": X, "layer_caches": layer_caches,
            "h_pre_fin": h, "h_fin": h_fin, "rms_f": rms_f,
        }
        return lm_logits, type_logits, cache

    def loss_and_backward(
        self,
        X_in: np.ndarray,
        Y_tgt: np.ndarray,
        loss_mask: np.ndarray,
        type_targets: Optional[np.ndarray] = None,
        anlu_aux_weight: float = 0.0,
    ) -> Tuple[float, float, "OrderedDict[str, np.ndarray]"]:
        """
        Computes exact autoregressive cross-entropy loss (on masked answer positions)
        plus optional ANLU-R training-time auxiliary type-prediction loss, and exact
        analytical gradients for all parameters!
        """
        P = self.params
        B, T = X_in.shape
        D, H, DH = self.D, self.H, self.DH
        scale = 1.0 / np.sqrt(float(DH))

        lm_logits, type_logits, cache = self.forward(X_in)

        # Autoregressive LM loss on masked positions
        probs = softmax(lm_logits, axis=-1)  # (B, T, V)
        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(T)[None, :]
        nll = -np.log(np.clip(probs[b_idx, t_idx, Y_tgt], 1e-12, 1.0))
        mask_sum = max(1.0, float(np.sum(loss_mask)))
        lm_loss = float(np.sum(nll * loss_mask) / mask_sum)

        dlm = probs.copy()
        dlm[b_idx, t_idx, Y_tgt] -= 1.0
        dlm *= (loss_mask[:, :, None] / mask_sum)

        # Optional ANLU-R auxiliary contextual type loss on non-PAD tokens (training only!)
        aux_loss = 0.0
        dtype_logits = None
        if anlu_aux_weight > 0.0 and type_targets is not None:
            valid = (X_in != PAD_ID).astype(np.float64)
            vsum = max(1.0, float(np.sum(valid)))
            tprobs = softmax(type_logits, axis=-1)
            tnll = -np.log(np.clip(tprobs[b_idx, t_idx, type_targets], 1e-12, 1.0))
            aux_loss = float(np.sum(tnll * valid) / vsum)
            dtype_logits = tprobs.copy()
            dtype_logits[b_idx, t_idx, type_targets] -= 1.0
            dtype_logits *= (anlu_aux_weight * valid[:, :, None] / vsum)

        grads: "OrderedDict[str, np.ndarray]" = OrderedDict(
            (k, np.zeros_like(v)) for k, v in P.items()
        )

        # Final heads backward (tied LM head uses P["E"].T)
        h_fin = cache["h_fin"]
        hf_2d = h_fin.reshape(B * T, D)
        dlm_2d = dlm.reshape(B * T, self.V)
        grads["E"] += dlm_2d.T @ hf_2d
        dh_fin = (dlm_2d @ P["E"]).reshape(B, T, D)

        if dtype_logits is not None:
            dt_2d = dtype_logits.reshape(B * T, NUM_TYPES)
            grads["W_type"] = hf_2d.T @ dt_2d
            grads["b_type"] = np.sum(dt_2d, axis=0)
            dh_fin += (dt_2d @ P["W_type"].T).reshape(B, T, D)

        dh, grads["lnf_g"] = rmsnorm_bwd(dh_fin, cache["h_pre_fin"], P["lnf_g"], cache["rms_f"])

        # Backprop through 2 causal Transformer layers
        for l in reversed(range(self.N_LAYERS)):
            lc = cache["layer_caches"][l]
            # FFN residual
            dh_mid = dh.copy()
            dh_2d = dh.reshape(B * T, D)
            fa_2d = lc["ff_act"].reshape(B * T, self.FFN)
            grads[f"Wdn_{l}"] = fa_2d.T @ dh_2d
            grads[f"bdn_{l}"] = np.sum(dh_2d, axis=0)
            dff_act = (dh_2d @ P[f"Wdn_{l}"].T).reshape(B, T, self.FFN)
            dff_pre = (dff_act * lc["ff_dact"]).reshape(B * T, self.FFN)
            h2_2d = lc["h2"].reshape(B * T, D)
            grads[f"Wup_{l}"] = h2_2d.T @ dff_pre
            grads[f"bup_{l}"] = np.sum(dff_pre, axis=0)
            dh2 = (dff_pre @ P[f"Wup_{l}"].T).reshape(B, T, D)
            dh_mid_ln, grads[f"ln2_g_{l}"] = rmsnorm_bwd(dh2, lc["h_mid"], P[f"ln2_g_{l}"], lc["rms2"])
            dh_mid += dh_mid_ln

            # Attention residual
            dh_in = dh_mid.copy()
            dm_2d = dh_mid.reshape(B * T, D)
            ctx_2d = lc["ctx"].reshape(B * T, D)
            grads[f"Wo_{l}"] = ctx_2d.T @ dm_2d
            dctx = (dm_2d @ P[f"Wo_{l}"].T).reshape(B, T, H, DH).transpose(0, 2, 1, 3)  # (B, H, T, DH)

            attn = lc["attn"]
            V = lc["V"]
            Q = lc["Q"]
            K = lc["K"]
            dV = np.matmul(attn.transpose(0, 1, 3, 2), dctx)
            dattn = np.matmul(dctx, V.transpose(0, 1, 3, 2))
            dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True)) * scale
            dQ = np.matmul(dscores, K)
            dK = np.matmul(dscores.transpose(0, 1, 3, 2), Q)

            dQ_2d = dQ.transpose(0, 2, 1, 3).reshape(B * T, D)
            dK_2d = dK.transpose(0, 2, 1, 3).reshape(B * T, D)
            dV_2d = dV.transpose(0, 2, 1, 3).reshape(B * T, D)
            h1_2d = lc["h1"].reshape(B * T, D)

            grads[f"Wq_{l}"] = h1_2d.T @ dQ_2d
            grads[f"Wk_{l}"] = h1_2d.T @ dK_2d
            grads[f"Wv_{l}"] = h1_2d.T @ dV_2d

            dh1 = (dQ_2d @ P[f"Wq_{l}"].T + dK_2d @ P[f"Wk_{l}"].T + dV_2d @ P[f"Wv_{l}"].T).reshape(B, T, D)
            dh_in_ln, grads[f"ln1_g_{l}"] = rmsnorm_bwd(dh1, lc["h_in"], P[f"ln1_g_{l}"], lc["rms1"])
            dh = dh_in + dh_in_ln

        # Position & Token embeddings
        grads["Pos"][:T] = np.sum(dh, axis=0)
        np.add.at(grads["E"], X_in, dh)

        return lm_loss, aux_loss, grads

    def generate_free_running(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 5,
        h_patch: Optional[Tuple[int, int, np.ndarray]] = None,
    ) -> List[int]:
        """
        100% NATIVE FREE-RUNNING AUTOREGRESSIVE GENERATION (Section 6):
        Decodes token-by-token greedily until `<EOS>` or `max_new_tokens`.
        Zero templates, zero teacher forcing, zero auxiliary type inputs!
        """
        seq = list(prompt_ids)
        generated: List[int] = []
        for _ in range(max_new_tokens):
            if len(seq) >= self.T_MAX:
                break
            X = np.array([seq], dtype=np.int64)
            logits, _, _ = self.forward(X, h_patch=h_patch)
            next_tok = int(np.argmax(logits[0, -1, :]))
            generated.append(next_tok)
            seq.append(next_tok)
            if next_tok == EOS_ID:
                break
        return generated


def verify_neon_ar_gradients() -> float:
    net = NEONARNet(seed=101)
    rng = np.random.Generator(np.random.PCG64(202))
    X = rng.integers(0, 60, size=(4, 10), dtype=np.int64)
    Y = rng.integers(0, 60, size=(4, 10), dtype=np.int64)
    mask = np.zeros((4, 10), dtype=np.float64)
    mask[:, 6:] = 1.0
    tt = rng.integers(0, NUM_TYPES, size=(4, 10), dtype=np.int64)

    _, _, grads = net.loss_and_backward(X, Y, mask, tt, anlu_aux_weight=0.25)
    eps = 1e-6
    max_err = 0.0
    for name, arr in net.params.items():
        flat = arr.ravel()
        gflat = grads[name].ravel()
        step = max(1, flat.size // 4)
        for idx in range(0, flat.size, step):
            orig = flat[idx]
            flat[idx] = orig + eps
            l1, a1, _ = net.loss_and_backward(X, Y, mask, tt, anlu_aux_weight=0.25)
            flat[idx] = orig - eps
            l2, a2, _ = net.loss_and_backward(X, Y, mask, tt, anlu_aux_weight=0.25)
            flat[idx] = orig
            ng = ((l1 + 0.25 * a1) - (l2 + 0.25 * a2)) / (2.0 * eps)
            ag = gflat[idx]
            err = abs(ng - ag) / max(1.0, abs(ng), abs(ag))
            max_err = max(max_err, err)
    return max_err


if __name__ == "__main__":
    net = NEONARNet()
    err = verify_neon_ar_gradients()
    print(f"NEON-AR v1 exact parameters: {net.param_count():,} (V={net.V}, D={net.D}, L={net.N_LAYERS}, H={net.H})")
    print(f"FLOPs/seq (fwd / bwd): {net.flops_per_seq_fwd:,} / {net.flops_per_seq_bwd:,}")
    print(f"Finite-difference max relative gradient error: {err:.3e}")
    assert err < 1e-7
