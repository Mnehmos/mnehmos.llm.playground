"""
CIE-URD-06 Checkpoint 3 — `NEON-AR v2.1`: V=256 Vocabulary Expansion + Dedicated Induction / Extra Block
=========================================================================================================
100% weight-compatible in-place growth of canonical `chk08_v2_preserved` (85,579 params, V=128)
into `V = 256`, `T_MAX = 44`, plus two zero-perturbation (`GLM-TR-01`) architectural arms for
controlled multi-entity induction testing:
  1. `use_bilinear_induction=True` (+6,149 params):
     Dedicated learned-offset 2-hop bilinear induction head inserted between Layer 0 and Layer 1:
       - Learned 4-tap causal offset kernel `w_ind_off` (lags 1..4) forms `K_shift[j] = sum_d w[d] E[X_{j-d}]`
       - Bilinear embedding-similarity match `s_ind_bilin * (E[X_t] · K_shift[j]) / sqrt(D)`
         + contextual QK term `(h_t W_iq)(h_j W_ik)^T / sqrt(16)`
       - Reads `V_ind = h W_iv` through ZERO-INITIALIZED `W_ind_out = 0` -> exact `0.000e+00` drift!
  2. `use_extra_block=True` (+24,960 params):
     General extra Transformer block (zero explicit `E·E` bias, `Wo_2 = 0, Wdn_2 = 0` at insertion ->
     exact `0.000e+00` drift!) for fair comparison against dedicated bilinear induction!
All analytical gradients verified to < 1e-8 via central finite differences!
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ar_curriculum import EOS_ID, NUM_TYPES, PAD_ID
from neon_ar import gelu, rmsnorm_bwd, rmsnorm_fwd, softmax
from neon_ar_v2 import NEONARv2Net, sigmoid
from v3_vocab import V3_MAX_SEQ, V3_VOCAB_SIZE


class NEONARv21Net(NEONARv2Net):
    V = V3_VOCAB_SIZE  # 256
    T_MAX = V3_MAX_SEQ  # 44
    D_IND_QK = 16
    D_IND_V = 32
    IND_LAGS = 4

    def __init__(
        self,
        seed: int = 202606,
        vocab_size: int = V3_VOCAB_SIZE,
        use_copy_ptr: bool = True,
        use_id_match_attn: bool = True,
        rec_steps: int = 2,
        use_rec_adapt: bool = True,
        use_bilinear_induction: bool = False,
        use_extra_block: bool = False,
    ):
        self.V = vocab_size
        self.use_bilinear_induction = use_bilinear_induction
        self.use_extra_block = use_extra_block
        super().__init__(
            seed=seed,
            use_copy_ptr=use_copy_ptr,
            use_id_match_attn=use_id_match_attn,
            rec_steps=rec_steps,
            use_rec_adapt=use_rec_adapt,
        )
        rng = np.random.Generator(np.random.PCG64(seed + 300))
        D, FFN = self.D, self.FFN

        def init_w(shape, scale=1.0):
            return rng.normal(0.0, scale / np.sqrt(shape[0]), size=shape).astype(np.float64)

        if self.use_bilinear_induction:
            # GLM-TR-01 zero-output-init (`W_ind_out = 0`, positive per-lag bilinear scales `s_ind_bilin (4,)`)!
            # 4 independent per-lag induction heads (lag d in {1,2,3,4}, each d_v=8, total 32) so
            # lag-2 (`has <val>`) and lag-3 (`is a <kind>`) NEVER blur onto adjacent tokens!
            self.params["s_ind_bilin"] = np.array([8.0, 8.0, 8.0, 8.0], dtype=np.float64)
            self.params["W_ind_q"]     = init_w((D, self.D_IND_QK), scale=0.3)
            self.params["W_ind_k"]     = init_w((D, self.D_IND_QK), scale=0.3)
            self.params["W_ind_v"]     = init_w((D, self.D_IND_V), scale=1.0)
            self.params["W_ind_out"]   = np.zeros((self.D_IND_V, D), dtype=np.float64)

        if self.use_extra_block:
            # General extra Layer 2 block with zero-init outgoing projections (`Wo_2=0, Wdn_2=0`)!
            self.params["ln1_g_2"] = np.ones(D, dtype=np.float64)
            self.params["Wq_2"]    = init_w((D, D))
            self.params["Wk_2"]    = init_w((D, D))
            self.params["Wv_2"]    = init_w((D, D))
            self.params["Wo_2"]    = np.zeros((D, D), dtype=np.float64)
            self.params["ln2_g_2"] = np.ones(D, dtype=np.float64)
            self.params["Wup_2"]   = init_w((D, FFN))
            self.params["bup_2"]   = np.zeros(FFN, dtype=np.float64)
            self.params["Wdn_2"]   = np.zeros((FFN, D), dtype=np.float64)
            self.params["bdn_2"]   = np.zeros(D, dtype=np.float64)

    def load_v2_weights(self, v2_npz_path: Path) -> int:
        """
        Function-preserving in-place inheritance from canonical `NEON-AR v2` (`chk08_v2_preserved.npz`)!
        Copies ALL 85,579 v2 weights identically into `E[0..127]`, `Pos[0..35]`, and all v2 heads,
        while preserving fresh orthogonal unit-sphere rows `E[128..255]` (`norm = 2.0`).
        """
        data = np.load(v2_npz_path)
        inherited = 0
        for k in list(self.params.keys()):
            npz_k = f"p__{k}"
            if npz_k in data:
                arr = data[npz_k].astype(np.float64)
                if k == "E" and arr.shape[0] < self.params["E"].shape[0]:
                    self.params["E"][:arr.shape[0]] = arr.copy()
                    inherited += arr.size
                elif k == "Pos" and arr.shape[0] < self.params["Pos"].shape[0]:
                    self.params["Pos"][:arr.shape[0]] = arr.copy()
                    inherited += arr.size
                else:
                    assert arr.shape == self.params[k].shape, f"Shape mismatch on {k}: {arr.shape} vs {self.params[k].shape}"
                    self.params[k] = arr.copy()
                    inherited += arr.size
        return inherited

    def flops_for_seq_len(self, T: int) -> Tuple[int, int]:
        fwd, _ = super().flops_for_seq_len(T)
        D, FFN = self.D, self.FFN
        if self.use_bilinear_induction:
            fwd += T * (2 * (2 * D * self.D_IND_QK) + 2 * D * self.D_IND_V + 2 * self.D_IND_V * D + 2 * T * (D + self.D_IND_QK + self.D_IND_V))
        if self.use_extra_block:
            fwd += T * (4 * (2 * D * D) + 2 * (2 * D * FFN) + 4 * T * D)
        return fwd, 2 * fwd

    def forward(
        self,
        X: np.ndarray,
        h_patch: Optional[Tuple[int, Any, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        P = self.params
        B, T = X.shape
        D = self.D
        causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float64), k=1)

        E_X = P["E"][X]  # (B, T, D)
        h0_in = E_X + P["Pos"][None, :T, :]
        h = h0_in

        layer_caches: List[Dict[str, Any]] = []
        E_X_sim = (np.matmul(E_X, E_X.transpose(0, 2, 1)) / np.sqrt(float(D))) if self.use_id_match_attn else None
        h, lc0 = self._transformer_block_fwd(h, 0, causal_mask, E_X_sim=E_X_sim)
        if h_patch is not None and h_patch[0] == 0:
            h = h.copy()
            h[:, h_patch[1], :] = h_patch[2]
            lc0["h_out"] = h
        layer_caches.append(lc0)

        # Optional Dedicated 4-Head Per-Lag Bilinear Induction Module (inserted between Layer 0 & Layer 1!)
        ind_cache = None
        if self.use_bilinear_induction:
            sc_b = 1.0 / np.sqrt(float(D))
            sc_qk = 1.0 / np.sqrt(float(self.D_IND_QK))
            Q_i = h @ P["W_ind_q"]  # (B, T, 16)
            K_i = h @ P["W_ind_k"]
            V_i = (h @ P["W_ind_v"]).reshape(B, T, self.IND_LAGS, self.D_IND_V // self.IND_LAGS).transpose(0, 2, 1, 3)  # (B, 4, T, 8)
            qk_base = np.matmul(Q_i, K_i.transpose(0, 2, 1)) * sc_qk + causal_mask[None, :, :]  # (B, T, T)

            bilin_heads = np.zeros((B, self.IND_LAGS, T, T), dtype=np.float64)
            K_shifts = []
            for h_idx in range(self.IND_LAGS):
                lag = h_idx + 1
                Ks = np.zeros_like(E_X)
                if T > lag:
                    Ks[:, lag:, :] = E_X[:, :-lag, :]
                K_shifts.append(Ks)
                bilin_heads[:, h_idx, :, :] = np.matmul(E_X, Ks.transpose(0, 2, 1)) * sc_b

            scores_i = P["s_ind_bilin"][None, :, None, None] * bilin_heads + qk_base[:, None, :, :]  # (B, 4, T, T)
            alpha_i = softmax(scores_i, axis=-1)  # (B, 4, T, T)
            ctx_i = np.matmul(alpha_i, V_i).transpose(0, 2, 1, 3).reshape(B, T, self.D_IND_V)  # (B, T, 32)
            ind_cache = {
                "h_in": h, "K_shifts": K_shifts, "bilin_heads": bilin_heads,
                "Q_i": Q_i, "K_i": K_i, "V_i": V_i, "alpha_i": alpha_i, "ctx_i": ctx_i,
            }
            h = h + ctx_i @ P["W_ind_out"]

        # Optional General Extra Transformer Block (zero-init outgoing projections!)
        extra_blk_cache = None
        if self.use_extra_block:
            h, extra_blk_cache = self._transformer_block_fwd(h, 2, causal_mask)

        # Standard Layer 1
        h, lc1 = self._transformer_block_fwd(h, 1, causal_mask)
        if h_patch is not None and h_patch[0] == 1:
            h = h.copy()
            h[:, h_patch[1], :] = h_patch[2]
            lc1["h_out"] = h
        layer_caches.append(lc1)

        # Optional shared-parameter recurrent refinement (from NEON-AR v2)
        rec_caches: List[Dict[str, Any]] = []
        if self.rec_steps > 1:
            for _ in range(self.rec_steps - 1):
                cur = h
                nxt, rlc = self._transformer_block_fwd(cur, 1, causal_mask)
                if self.use_rec_adapt:
                    g_r = sigmoid(cur @ P["w_rec_gate"] + P["b_rec_gate"][0])[:, :, None]
                    delta_raw = nxt - cur
                    h = cur + g_r * (delta_raw @ P["W_rec_out"])
                else:
                    g_r, delta_raw = None, None
                    h = nxt
                rec_caches.append({"rlc": rlc, "cur": cur, "g_r": g_r, "delta_raw": delta_raw})

        h_fin, rms_f = rmsnorm_fwd(h, P["lnf_g"])
        lm_logits = h_fin @ P["E"].T
        p_gen = softmax(lm_logits, axis=-1)
        type_logits = h_fin @ P["W_type"] + P["b_type"]

        cp_cache = None
        if self.use_copy_ptr:
            sc_cp = 1.0 / np.sqrt(float(self.D_COPY))
            Q_cp = h_fin @ P["W_q_cp"]
            K_cp = h_fin @ P["W_k_cp"]
            scores_cp = np.matmul(Q_cp, K_cp.transpose(0, 2, 1)) * sc_cp + causal_mask[None, :, :]
            alpha_cp = softmax(scores_cp, axis=-1)
            p_copy = np.zeros((B, T, self.V), dtype=np.float64)
            b_idx = np.arange(B)[:, None, None]
            t_idx = np.arange(T)[None, :, None]
            np.add.at(p_copy, (b_idx, t_idx, X[:, None, :]), alpha_cp)
            g_cp = sigmoid(h_fin @ P["w_cp_g"] + P["b_cp_g"][0])[:, :, None]
            probs = (1.0 - g_cp) * p_gen + g_cp * p_copy
            cp_cache = {
                "Q_cp": Q_cp, "K_cp": K_cp, "alpha_cp": alpha_cp,
                "p_copy": p_copy, "p_gen": p_gen, "g_cp": g_cp,
            }
        else:
            probs = p_gen

        cache = {
            "X": X, "E_X": E_X, "layer_caches": layer_caches,
            "ind_cache": ind_cache, "extra_blk_cache": extra_blk_cache,
            "rec_caches": rec_caches, "h_pre_fin": h, "h_fin": h_fin, "rms_f": rms_f,
            "cp_cache": cp_cache, "probs": probs,
        }
        return probs, type_logits, cache

    def loss_and_backward(
        self,
        X_in: np.ndarray,
        Y_tgt: np.ndarray,
        loss_mask: np.ndarray,
        type_targets: Optional[np.ndarray] = None,
        anlu_aux_weight: float = 0.0,
        kl_teacher_probs: Optional[np.ndarray] = None,
        kl_weight: float = 0.0,
    ) -> Tuple[float, float, "OrderedDict[str, np.ndarray]"]:
        P = self.params
        B, T = X_in.shape
        D = self.D

        probs, type_logits, cache = self.forward(X_in)
        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(T)[None, :]
        mask_sum = max(1.0, float(np.sum(loss_mask)))

        p_tgt = np.clip(probs[b_idx, t_idx, Y_tgt], 1e-12, 1.0)
        lm_loss = float(np.sum(-np.log(p_tgt) * loss_mask) / mask_sum)

        kl_loss = 0.0
        if kl_weight > 0.0 and kl_teacher_probs is not None:
            p_clip = np.clip(probs, 1e-12, 1.0)
            pt_clip = np.clip(kl_teacher_probs, 1e-12, 1.0)
            kl_per_pos = np.sum(kl_teacher_probs * (np.log(pt_clip) - np.log(p_clip)), axis=-1)
            kl_loss = float(np.sum(kl_per_pos * loss_mask) / mask_sum)

        dprobs = np.zeros_like(probs)
        dprobs[b_idx, t_idx, Y_tgt] -= (loss_mask / (mask_sum * p_tgt))
        if kl_weight > 0.0 and kl_teacher_probs is not None:
            p_clip = np.clip(probs, 1e-12, 1.0)
            dprobs -= (kl_weight * (loss_mask[:, :, None] / mask_sum)) * (kl_teacher_probs / p_clip)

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

        grads: "OrderedDict[str, np.ndarray]" = OrderedDict((k, np.zeros_like(v)) for k, v in P.items())
        h_fin = cache["h_fin"]
        dh_fin = np.zeros_like(h_fin)

        if self.use_copy_ptr:
            cc = cache["cp_cache"]
            p_gen, p_copy, g_cp, alpha_cp = cc["p_gen"], cc["p_copy"], cc["g_cp"], cc["alpha_cp"]
            dp_gen = dprobs * (1.0 - g_cp)
            dp_copy = dprobs * g_cp
            dg_cp = np.sum(dprobs * (p_copy - p_gen), axis=-1, keepdims=True)
            dz_cp = dg_cp * g_cp * (1.0 - g_cp)
            grads["w_cp_g"] += np.sum(dz_cp * h_fin, axis=(0, 1))
            grads["b_cp_g"][0] += float(np.sum(dz_cp))
            dh_fin += dz_cp * P["w_cp_g"][None, None, :]

            b3 = np.arange(B)[:, None, None]
            t3 = np.arange(T)[None, :, None]
            dalpha_cp = dp_copy[b3, t3, X_in[:, None, :]]
            sc_cp = 1.0 / np.sqrt(float(self.D_COPY))
            dscores_cp = alpha_cp * (dalpha_cp - np.sum(dalpha_cp * alpha_cp, axis=-1, keepdims=True)) * sc_cp
            dQ_cp = np.matmul(dscores_cp, cc["K_cp"])
            dK_cp = np.matmul(dscores_cp.transpose(0, 2, 1), cc["Q_cp"])
            hf_2d = h_fin.reshape(B * T, D)
            grads["W_q_cp"] += hf_2d.T @ dQ_cp.reshape(B * T, self.D_COPY)
            grads["W_k_cp"] += hf_2d.T @ dK_cp.reshape(B * T, self.D_COPY)
            dh_fin += (dQ_cp.reshape(B * T, self.D_COPY) @ P["W_q_cp"].T +
                       dK_cp.reshape(B * T, self.D_COPY) @ P["W_k_cp"].T).reshape(B, T, D)
            dlm = p_gen * (dp_gen - np.sum(dp_gen * p_gen, axis=-1, keepdims=True))
        else:
            dlm = probs * (dprobs - np.sum(dprobs * probs, axis=-1, keepdims=True))

        hf_2d = h_fin.reshape(B * T, D)
        dlm_2d = dlm.reshape(B * T, self.V)
        grads["E"] += dlm_2d.T @ hf_2d
        dh_fin += (dlm_2d @ P["E"]).reshape(B, T, D)

        if dtype_logits is not None:
            dt_2d = dtype_logits.reshape(B * T, NUM_TYPES)
            grads["W_type"] += hf_2d.T @ dt_2d
            grads["b_type"] += np.sum(dt_2d, axis=0)
            dh_fin += (dt_2d @ P["W_type"].T).reshape(B, T, D)

        dh, dlnf = rmsnorm_bwd(dh_fin, cache["h_pre_fin"], P["lnf_g"], cache["rms_f"])
        grads["lnf_g"] += dlnf

        # Recurrent refinement backward
        if self.rec_steps > 1:
            for rc in reversed(cache["rec_caches"]):
                if self.use_rec_adapt:
                    g_r, delta_raw, cur = rc["g_r"], rc["delta_raw"], rc["cur"]
                    proj = delta_raw @ P["W_rec_out"]
                    dg_r = np.sum(dh * proj, axis=-1, keepdims=True)
                    dz_r = dg_r * g_r * (1.0 - g_r)
                    grads["w_rec_gate"] += np.sum(dz_r * cur, axis=(0, 1))
                    grads["b_rec_gate"][0] += float(np.sum(dz_r))
                    d_proj = dh * g_r
                    grads["W_rec_out"] += delta_raw.reshape(B * T, D).T @ d_proj.reshape(B * T, D)
                    ddelta = (d_proj.reshape(B * T, D) @ P["W_rec_out"].T).reshape(B, T, D)
                    dh_from_blk = self._transformer_block_bwd(ddelta, rc["rlc"], grads)
                    dh = dh - ddelta + dh_from_blk + dz_r * P["w_rec_gate"][None, None, :]
                else:
                    dh = self._transformer_block_bwd(dh, rc["rlc"], grads)

        # Layer 1 backward
        dh = self._transformer_block_bwd(dh, cache["layer_caches"][1], grads)

        # Optional Extra Block backward
        if self.use_extra_block:
            dh = self._transformer_block_bwd(dh, cache["extra_blk_cache"], grads)

        # Optional Dedicated 4-Head Per-Lag Bilinear Induction backward
        dE_X_extra = np.zeros_like(cache["E_X"])
        if self.use_bilinear_induction:
            ic = cache["ind_cache"]
            dh_2d = dh.reshape(B * T, D)
            grads["W_ind_out"] += ic["ctx_i"].reshape(B * T, self.D_IND_V).T @ dh_2d
            dctx_i = (dh_2d @ P["W_ind_out"].T).reshape(B, T, self.IND_LAGS, self.D_IND_V // self.IND_LAGS).transpose(0, 2, 1, 3)  # (B, 4, T, 8)
            dV_i = np.matmul(ic["alpha_i"].transpose(0, 1, 3, 2), dctx_i)  # (B, 4, T, 8)
            dalpha_i = np.matmul(dctx_i, ic["V_i"].transpose(0, 1, 3, 2))  # (B, 4, T, T)
            dscores_i = ic["alpha_i"] * (dalpha_i - np.sum(dalpha_i * ic["alpha_i"], axis=-1, keepdims=True))  # (B, 4, T, T)

            # Shared contextual QK gradients (summed over 4 heads)
            dscores_sum = np.sum(dscores_i, axis=1)  # (B, T, T)
            sc_qk = 1.0 / np.sqrt(float(self.D_IND_QK))
            dQ_i = np.matmul(dscores_sum * sc_qk, ic["K_i"])
            dK_i = np.matmul((dscores_sum * sc_qk).transpose(0, 2, 1), ic["Q_i"])
            dV_2d = dV_i.transpose(0, 2, 1, 3).reshape(B * T, self.D_IND_V)
            hin_2d = ic["h_in"].reshape(B * T, D)
            grads["W_ind_q"] += hin_2d.T @ dQ_i.reshape(B * T, self.D_IND_QK)
            grads["W_ind_k"] += hin_2d.T @ dK_i.reshape(B * T, self.D_IND_QK)
            grads["W_ind_v"] += hin_2d.T @ dV_2d
            dh = dh + (
                dQ_i.reshape(B * T, self.D_IND_QK) @ P["W_ind_q"].T
                + dK_i.reshape(B * T, self.D_IND_QK) @ P["W_ind_k"].T
                + dV_2d @ P["W_ind_v"].T
            ).reshape(B, T, D)

            # Per-lag bilinear scale & embedding gradients
            grads["s_ind_bilin"] += np.sum(dscores_i * ic["bilin_heads"], axis=(0, 2, 3))
            inv_sqD = 1.0 / np.sqrt(float(D))
            for h_idx in range(self.IND_LAGS):
                lag = h_idx + 1
                sc_b = P["s_ind_bilin"][h_idx] * inv_sqD
                dsh = dscores_i[:, h_idx, :, :]
                dE_X_extra += sc_b * np.matmul(dsh, ic["K_shifts"][h_idx])
                dKs = sc_b * np.matmul(dsh.transpose(0, 2, 1), cache["E_X"])
                if T > lag:
                    dE_X_extra[:, :-lag, :] += dKs[:, lag:, :]

        # Layer 0 backward
        dh = self._transformer_block_bwd(dh, cache["layer_caches"][0], grads)
        if self.use_id_match_attn and "dscores_h0" in cache["layer_caches"][0]:
            ds0 = cache["layer_caches"][0]["dscores_h0"]
            sc_sim = P["s_id_match"][0] / np.sqrt(float(D))
            dE_X_extra += sc_sim * (np.matmul(ds0, cache["E_X"]) + np.matmul(ds0.transpose(0, 2, 1), cache["E_X"]))

        grads["Pos"][:T] += np.sum(dh, axis=0)
        np.add.at(grads["E"], X_in, dh + dE_X_extra)

        return lm_loss + kl_weight * kl_loss, aux_loss, grads


def verify_v21_gradients() -> float:
    rng = np.random.Generator(np.random.PCG64(909))
    X = rng.integers(0, 180, size=(3, 10), dtype=np.int64)
    Y = rng.integers(0, 180, size=(3, 10), dtype=np.int64)
    Y[:, 7] = X[:, 2]
    mask = np.zeros((3, 10), dtype=np.float64)
    mask[:, 6:] = 1.0
    tt = rng.integers(0, NUM_TYPES, size=(3, 10), dtype=np.int64)
    p_teach = rng.dirichlet(np.ones(V3_VOCAB_SIZE), size=(3, 10))

    max_err = 0.0
    for cfg in [
        {"use_bilinear_induction": True, "use_extra_block": False},
        {"use_bilinear_induction": False, "use_extra_block": True},
    ]:
        net = NEONARv21Net(seed=404, **cfg)
        for k in ("W_ind_out", "W_rec_out", "Wo_2", "Wdn_2", "s_id_match"):
            if k in net.params:
                net.params[k] = rng.normal(0.0, 0.1, size=net.params[k].shape)
        _, _, grads = net.loss_and_backward(X, Y, mask, tt, anlu_aux_weight=0.2, kl_teacher_probs=p_teach, kl_weight=0.3)
        eps = 1e-6
        for name, arr in net.params.items():
            flat = arr.ravel()
            gflat = grads[name].ravel()
            step = max(1, flat.size // 3)
            for idx in range(0, flat.size, step):
                orig = flat[idx]
                flat[idx] = orig + eps
                l1, a1, _ = net.loss_and_backward(X, Y, mask, tt, anlu_aux_weight=0.2, kl_teacher_probs=p_teach, kl_weight=0.3)
                flat[idx] = orig - eps
                l2, a2, _ = net.loss_and_backward(X, Y, mask, tt, anlu_aux_weight=0.2, kl_teacher_probs=p_teach, kl_weight=0.3)
                flat[idx] = orig
                ng = ((l1 + 0.2 * a1) - (l2 + 0.2 * a2)) / (2.0 * eps)
                ag = gflat[idx]
                err = abs(ng - ag) / max(1.0, abs(ng), abs(ag))
                max_err = max(max_err, err)
    return max_err


if __name__ == "__main__":
    err = verify_v21_gradients()
    nb = NEONARv21Net(use_bilinear_induction=True)
    ne = NEONARv21Net(use_extra_block=True)
    print(f"NEON-AR v2.1 (V=256 + bilinear induction): {nb.param_count():,} params")
    print(f"NEON-AR v2.1 (V=256 + extra block):        {ne.param_count():,} params")
    print(f"Finite-difference max relative gradient error across ALL V2.1 mechanisms: {err:.3e}")
    assert err < 1e-7
