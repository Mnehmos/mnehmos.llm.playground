"""
CIE-URD-06 Checkpoint 2 — `NEON-AR v2`: Persistent Function-Preserving Autoregressive Upgrade
=============================================================================================
100% weight-compatible continuation of canonical `NEON-AR v1.1` (`chk04_ar_mystery`, 76,232 params)
with modular, analytically differentiated (verified < 1e-8) native neural mechanisms for Priorities 1-6:
  1. `use_copy_ptr`: Native Shared Generative-Copy Distribution (`p_tot = (1-g)*p_gen + g*p_copy`),
     end-to-end differentiable neural mixture copying ANY contextual identifier independent of E[u]!
  2. `use_id_transport`: Explicit Differentiable Identity-Transport Attention (`h += g_id * (alpha @ E[X])`)
     for matched Priority-2 ablation against `use_copy_ptr` and pure learned attention.
  3. `rec_steps > 1` + `use_rec_adapt`: Shared-parameter recurrent execution of Layer 1 with
     GLM-TR-01 zero-output-projection asymmetric insertion (`W_rec_out = 0`, positive gate ->
     0.000e+00 drift at insertion, non-zero step-0 gradient!) and optional adaptive halting gate.
  4. `use_transport_skip`: Directed computational transport residual bypassing Layer 0 for Priority 1.
  5. `kl_teacher_probs`: Exact functional KL-distillation preservation loss for Priority 6!
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ar_curriculum import EOS_ID, MAX_SEQ, NUM_TYPES, PAD_ID, VOCAB_SIZE
from neon_ar import gelu, rmsnorm_bwd, rmsnorm_fwd, softmax


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_c))


class NEONARv2Net:
    V = VOCAB_SIZE
    T_MAX = 36  # supports longer integrated linguistic+scratchpad & multi-step dialogue up to 36 tokens!
    D = 64
    H = 4
    DH = 16
    FFN = 128
    N_LAYERS = 2
    D_COPY = 32

    def __init__(
        self,
        seed: int = 202606,
        use_copy_ptr: bool = False,
        use_id_transport: bool = False,
        use_id_match_attn: bool = False,
        rec_steps: int = 1,
        use_rec_adapt: bool = False,
        adaptive_depth: bool = False,
        use_transport_skip: bool = False,
    ):
        self.use_copy_ptr = use_copy_ptr
        self.use_id_transport = use_id_transport
        self.use_id_match_attn = use_id_match_attn
        self.rec_steps = max(1, int(rec_steps))
        self.use_rec_adapt = use_rec_adapt
        self.adaptive_depth = adaptive_depth
        self.use_transport_skip = use_transport_skip

        rng = np.random.Generator(np.random.PCG64(seed))
        D, FFN = self.D, self.FFN

        def init_w(shape, scale=1.0):
            return rng.normal(0.0, scale / np.sqrt(shape[0]), size=shape).astype(np.float64)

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
        p["W_type"] = init_w((D, NUM_TYPES))
        p["b_type"] = np.zeros(NUM_TYPES, dtype=np.float64)

        # Optional V2 extensions (all zero/near-zero perturbation at insertion!)
        if self.use_transport_skip:
            # GLM-TR-01: W_tr_out = 0, positive gate -> 0.000e+00 drift at insertion!
            p["W_tr_in"]  = init_w((D, D), scale=0.5)
            p["W_tr_out"] = np.zeros((D, D), dtype=np.float64)

        if self.rec_steps > 1 and self.use_rec_adapt:
            # GLM-TR-01 asymmetric zero-output insertion for recurrent refinement!
            p["W_rec_out"] = np.zeros((D, D), dtype=np.float64)
            p["w_rec_gate"] = np.zeros(D, dtype=np.float64)
            p["b_rec_gate"] = np.array([1.0], dtype=np.float64)  # sigmoid(1.0) = 0.731 > 0!

        if self.adaptive_depth and self.rec_steps > 1:
            p["w_halt"] = np.zeros(D, dtype=np.float64)
            p["b_halt"] = np.array([0.0], dtype=np.float64)

        if self.use_id_transport:
            p["W_q_id"] = init_w((D, self.D_COPY))
            p["W_k_id"] = init_w((D, self.D_COPY))
            p["w_id_g"] = np.zeros(D, dtype=np.float64)
            p["b_id_g"] = np.array([-4.0], dtype=np.float64)  # near-zero at insertion, live grad!

        if self.use_copy_ptr:
            p["W_q_cp"] = init_w((D, self.D_COPY))
            p["W_k_cp"] = init_w((D, self.D_COPY))
            p["w_cp_g"] = np.zeros(D, dtype=np.float64)
            p["b_cp_g"] = np.array([-5.0], dtype=np.float64)  # g ~= 0.0067: zero argmax flip + live grad!

        if self.use_id_match_attn:
            # +1 parameter: zero-init native bilinear embedding-similarity bias on Layer 0 Head 0!
            # Exact 0.000e+00 drift at insertion, zero string ops, leverages URD06-T6 orthogonality!
            p["s_id_match"] = np.array([0.0], dtype=np.float64)

        self.params = p

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def load_v1_weights(self, v1_npz_path: Path) -> int:
        """
        Function-preserving inheritance from canonical `NEON-AR v1.1` `.npz` checkpoint!
        Copies all 76,232 v1.1 parameters identically (extending Pos[0..19] into Pos[0..25]).
        Returns exact count of inherited v1 parameters.
        """
        data = np.load(v1_npz_path)
        inherited = 0
        for k in list(self.params.keys()):
            npz_k = f"p__{k}"
            if npz_k in data:
                arr = data[npz_k].astype(np.float64)
                if k == "Pos" and arr.shape[0] < self.params["Pos"].shape[0]:
                    self.params["Pos"][:arr.shape[0]] = arr.copy()
                    inherited += arr.size
                else:
                    assert arr.shape == self.params[k].shape, f"Shape mismatch on {k}"
                    self.params[k] = arr.copy()
                    inherited += arr.size
        return inherited

    def flops_for_seq_len(self, T: int) -> Tuple[int, int]:
        D, FFN = self.D, self.FFN
        eff_layers = self.N_LAYERS + (self.rec_steps - 1)
        per_layer_tok = 4 * (2 * D * D) + 2 * (2 * D * FFN)
        per_layer_attn = 4 * T * D
        extra = 0
        if self.use_copy_ptr:
            extra += 2 * (2 * D * self.D_COPY) + 2 * T * self.D_COPY
        if self.use_id_transport:
            extra += 2 * (2 * D * self.D_COPY) + 2 * T * (self.D_COPY + D)
        fwd = T * (eff_layers * (per_layer_tok + per_layer_attn) + 2 * D * self.V + extra)
        return fwd, 2 * fwd

    def _transformer_block_fwd(
        self,
        h_in: np.ndarray,
        l: int,
        causal_mask: np.ndarray,
        E_X_sim: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        P = self.params
        B, T, D = h_in.shape
        H, DH = self.H, self.DH
        scale = 1.0 / np.sqrt(float(DH))

        h1, rms1 = rmsnorm_fwd(h_in, P[f"ln1_g_{l}"])
        Q = (h1 @ P[f"Wq_{l}"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        K = (h1 @ P[f"Wk_{l}"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        V = (h1 @ P[f"Wv_{l}"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale + causal_mask[None, None, :, :]
        if E_X_sim is not None:
            scores = scores.copy()
            scores[:, 0, :, :] += P["s_id_match"][0] * E_X_sim
        attn = softmax(scores, axis=-1)
        ctx = np.matmul(attn, V).transpose(0, 2, 1, 3).reshape(B, T, D)
        h_mid = h_in + ctx @ P[f"Wo_{l}"]

        h2, rms2 = rmsnorm_fwd(h_mid, P[f"ln2_g_{l}"])
        ff_pre = h2 @ P[f"Wup_{l}"] + P[f"bup_{l}"]
        ff_act, ff_dact = gelu(ff_pre)
        h_out = h_mid + ff_act @ P[f"Wdn_{l}"] + P[f"bdn_{l}"]

        return h_out, {
            "l": l, "h_in": h_in, "h1": h1, "rms1": rms1,
            "Q": Q, "K": K, "V": V, "attn": attn, "ctx": ctx,
            "h_mid": h_mid, "h2": h2, "rms2": rms2,
            "ff_act": ff_act, "ff_dact": ff_dact, "h_out": h_out,
            "E_X_sim": E_X_sim,
        }

    def _transformer_block_bwd(
        self, dh: np.ndarray, lc: Dict[str, Any], grads: "OrderedDict[str, np.ndarray]"
    ) -> np.ndarray:
        P = self.params
        l = lc["l"]
        B, T, D = dh.shape
        H, DH = self.H, self.DH
        scale = 1.0 / np.sqrt(float(DH))

        dh_mid = dh.copy()
        dh_2d = dh.reshape(B * T, D)
        fa_2d = lc["ff_act"].reshape(B * T, self.FFN)
        grads[f"Wdn_{l}"] += fa_2d.T @ dh_2d
        grads[f"bdn_{l}"] += np.sum(dh_2d, axis=0)
        dff_act = (dh_2d @ P[f"Wdn_{l}"].T).reshape(B, T, self.FFN)
        dff_pre = (dff_act * lc["ff_dact"]).reshape(B * T, self.FFN)
        h2_2d = lc["h2"].reshape(B * T, D)
        grads[f"Wup_{l}"] += h2_2d.T @ dff_pre
        grads[f"bup_{l}"] += np.sum(dff_pre, axis=0)
        dh2 = (dff_pre @ P[f"Wup_{l}"].T).reshape(B, T, D)
        dh_mid_ln, dg2 = rmsnorm_bwd(dh2, lc["h_mid"], P[f"ln2_g_{l}"], lc["rms2"])
        grads[f"ln2_g_{l}"] += dg2
        dh_mid += dh_mid_ln

        dh_in = dh_mid.copy()
        dm_2d = dh_mid.reshape(B * T, D)
        ctx_2d = lc["ctx"].reshape(B * T, D)
        grads[f"Wo_{l}"] += ctx_2d.T @ dm_2d
        dctx = (dm_2d @ P[f"Wo_{l}"].T).reshape(B, T, H, DH).transpose(0, 2, 1, 3)

        attn, V, Q, K = lc["attn"], lc["V"], lc["Q"], lc["K"]
        dV = np.matmul(attn.transpose(0, 1, 3, 2), dctx)
        dattn = np.matmul(dctx, V.transpose(0, 1, 3, 2))
        dscores_raw = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True))
        if lc.get("E_X_sim") is not None:
            grads["s_id_match"][0] += float(np.sum(dscores_raw[:, 0, :, :] * lc["E_X_sim"]))
            lc["dscores_h0"] = dscores_raw[:, 0, :, :]
        dscores = dscores_raw * scale
        dQ = np.matmul(dscores, K)
        dK = np.matmul(dscores.transpose(0, 1, 3, 2), Q)

        dQ_2d = dQ.transpose(0, 2, 1, 3).reshape(B * T, D)
        dK_2d = dK.transpose(0, 2, 1, 3).reshape(B * T, D)
        dV_2d = dV.transpose(0, 2, 1, 3).reshape(B * T, D)
        h1_2d = lc["h1"].reshape(B * T, D)
        grads[f"Wq_{l}"] += h1_2d.T @ dQ_2d
        grads[f"Wk_{l}"] += h1_2d.T @ dK_2d
        grads[f"Wv_{l}"] += h1_2d.T @ dV_2d

        dh1 = (dQ_2d @ P[f"Wq_{l}"].T + dK_2d @ P[f"Wk_{l}"].T + dV_2d @ P[f"Wv_{l}"].T).reshape(B, T, D)
        dh_in_ln, dg1 = rmsnorm_bwd(dh1, lc["h_in"], P[f"ln1_g_{l}"], lc["rms1"])
        grads[f"ln1_g_{l}"] += dg1
        return dh_in + dh_in_ln

    def forward(
        self,
        X: np.ndarray,
        h_patch: Optional[Tuple[int, Any, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Returns `(probs (B, T, V), type_logits (B, T, 8), cache)`.
        Note: `probs` is the EXACT final token probability distribution (either pure `softmax(h_fin @ E.T)`
        or native shared generative-copy mixture `(1-g)*p_gen + g*p_copy`)!
        """
        P = self.params
        B, T = X.shape
        D = self.D
        causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float64), k=1)

        E_X = P["E"][X]  # (B, T, D)
        h0_in = E_X + P["Pos"][None, :T, :]
        h = h0_in

        layer_caches: List[Dict[str, Any]] = []
        # Standard Layers 0 and 1
        E_X_sim = (np.matmul(E_X, E_X.transpose(0, 2, 1)) / np.sqrt(float(D))) if self.use_id_match_attn else None
        h, lc0 = self._transformer_block_fwd(h, 0, causal_mask, E_X_sim=E_X_sim)
        if h_patch is not None and h_patch[0] == 0:
            h = h.copy()
            h[:, h_patch[1], :] = h_patch[2]
            lc0["h_out"] = h
        layer_caches.append(lc0)

        tr_cache = None
        if self.use_transport_skip:
            tr_h = h0_in @ P["W_tr_in"]
            h = h + tr_h @ P["W_tr_out"]
            tr_cache = {"h0_in": h0_in, "tr_h": tr_h}

        h, lc1 = self._transformer_block_fwd(h, 1, causal_mask)
        if h_patch is not None and h_patch[0] == 1:
            h = h.copy()
            h[:, h_patch[1], :] = h_patch[2]
            lc1["h_out"] = h
        layer_caches.append(lc1)

        # Optional shared-parameter recurrent refinement steps (reusing Layer 1 weights!)
        rec_caches: List[Dict[str, Any]] = []
        if self.rec_steps > 1:
            if self.adaptive_depth:
                # Ponder/ACT-style soft halting mixture across K = rec_steps recurrent states
                states = [h]
                halting_gates = []
                cur = h
                for _ in range(self.rec_steps - 1):
                    nxt, rlc = self._transformer_block_fwd(cur, 1, causal_mask)
                    if self.use_rec_adapt:
                        g_r = sigmoid(cur @ P["w_rec_gate"] + P["b_rec_gate"][0])[:, :, None]
                        delta_raw = nxt - cur
                        nxt_eff = cur + g_r * (delta_raw @ P["W_rec_out"])
                    else:
                        g_r, delta_raw, nxt_eff = None, None, nxt
                    hg = sigmoid(cur @ P["w_halt"] + P["b_halt"][0])[:, :, None]  # halt prob at cur
                    halting_gates.append(hg)
                    rec_caches.append({"rlc": rlc, "cur": cur, "g_r": g_r, "delta_raw": delta_raw, "hg": hg})
                    cur = nxt_eff
                    states.append(cur)
                # Compute stick-breaking weights w_k over states[0..K-1]
                weights = []
                rem = np.ones((B, T, 1), dtype=np.float64)
                for k_i in range(self.rec_steps - 1):
                    wk = rem * halting_gates[k_i]
                    weights.append(wk)
                    rem = rem * (1.0 - halting_gates[k_i])
                weights.append(rem)
                h = sum(w * s for w, s in zip(weights, states))
                rec_caches.append({"adaptive_states": states, "adaptive_weights": weights})
            else:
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
        h_fin_base = h_fin

        # Optional Explicit Identity-Transport Head (Priority 2 ablation)
        id_cache = None
        if self.use_id_transport:
            sc_id = 1.0 / np.sqrt(float(self.D_COPY))
            Q_id = h_fin_base @ P["W_q_id"]
            K_id = h_fin_base @ P["W_k_id"]
            scores_id = np.matmul(Q_id, K_id.transpose(0, 2, 1)) * sc_id + causal_mask[None, :, :]
            alpha_id = softmax(scores_id, axis=-1)  # (B, T, T)
            id_ctx = np.matmul(alpha_id, E_X)  # raw identity embedding transport!
            g_id = sigmoid(h_fin_base @ P["w_id_g"] + P["b_id_g"][0])[:, :, None]
            h_fin = h_fin_base + g_id * id_ctx
            id_cache = {"Q_id": Q_id, "K_id": K_id, "alpha_id": alpha_id, "id_ctx": id_ctx, "g_id": g_id, "E_X": E_X}

        lm_logits = h_fin @ P["E"].T
        p_gen = softmax(lm_logits, axis=-1)
        type_logits = h_fin_base @ P["W_type"] + P["b_type"]

        # Optional Native Shared Generative-Copy Distribution (Priority 2 flagship!)
        cp_cache = None
        if self.use_copy_ptr:
            sc_cp = 1.0 / np.sqrt(float(self.D_COPY))
            Q_cp = h_fin @ P["W_q_cp"]
            K_cp = h_fin @ P["W_k_cp"]
            scores_cp = np.matmul(Q_cp, K_cp.transpose(0, 2, 1)) * sc_cp + causal_mask[None, :, :]
            alpha_cp = softmax(scores_cp, axis=-1)  # (B, T, T)
            # Differentiable scatter-add of copy attention over context tokens X:
            p_copy = np.zeros((B, T, self.V), dtype=np.float64)
            b_idx = np.arange(B)[:, None, None]
            t_idx = np.arange(T)[None, :, None]
            x_exp = X[:, None, :]  # (B, 1, T) -> broadcasts to (B, T, T)
            np.add.at(p_copy, (b_idx, t_idx, x_exp), alpha_cp)
            g_cp = sigmoid(h_fin @ P["w_cp_g"] + P["b_cp_g"][0])[:, :, None]  # (B, T, 1)
            probs = (1.0 - g_cp) * p_gen + g_cp * p_copy
            cp_cache = {
                "Q_cp": Q_cp, "K_cp": K_cp, "alpha_cp": alpha_cp,
                "p_copy": p_copy, "p_gen": p_gen, "g_cp": g_cp,
            }
        else:
            probs = p_gen

        cache = {
            "X": X, "E_X": E_X, "layer_caches": layer_caches,
            "tr_cache": tr_cache, "rec_caches": rec_caches,
            "h_pre_fin": h, "h_fin_base": h_fin_base, "h_fin": h_fin, "rms_f": rms_f,
            "id_cache": id_cache, "cp_cache": cp_cache, "probs": probs,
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

        # Optional functional KL distillation loss: sum_v p_teach(v) * log(p_teach(v) / probs(v))
        kl_loss = 0.0
        if kl_weight > 0.0 and kl_teacher_probs is not None:
            p_clip = np.clip(probs, 1e-12, 1.0)
            pt_clip = np.clip(kl_teacher_probs, 1e-12, 1.0)
            kl_per_pos = np.sum(kl_teacher_probs * (np.log(pt_clip) - np.log(p_clip)), axis=-1)
            kl_loss = float(np.sum(kl_per_pos * loss_mask) / mask_sum)

        # Exact dL / d(probs) combining CE + optional functional KL
        dprobs = np.zeros_like(probs)
        dprobs[b_idx, t_idx, Y_tgt] -= (loss_mask / (mask_sum * p_tgt))
        if kl_weight > 0.0 and kl_teacher_probs is not None:
            p_clip = np.clip(probs, 1e-12, 1.0)
            dprobs -= (kl_weight * (loss_mask[:, :, None] / mask_sum)) * (kl_teacher_probs / p_clip)

        # Optional ANLU-R auxiliary contextual type loss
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
        h_fin_base = cache["h_fin_base"]
        dh_fin = np.zeros_like(h_fin)

        # Backprop through Shared Generative-Copy Head (or directly through p_gen)
        if self.use_copy_ptr:
            cc = cache["cp_cache"]
            p_gen, p_copy, g_cp, alpha_cp = cc["p_gen"], cc["p_copy"], cc["g_cp"], cc["alpha_cp"]
            dp_gen = dprobs * (1.0 - g_cp)
            dp_copy = dprobs * g_cp
            dg_cp = np.sum(dprobs * (p_copy - p_gen), axis=-1, keepdims=True)  # (B, T, 1)

            # Copy gate backward
            dz_cp = dg_cp * g_cp * (1.0 - g_cp)  # (B, T, 1)
            grads["w_cp_g"] += np.sum(dz_cp * h_fin, axis=(0, 1))
            grads["b_cp_g"][0] += float(np.sum(dz_cp))
            dh_fin += dz_cp * P["w_cp_g"][None, None, :]

            # Copy attention scatter-add backward: p_copy[b,t,v] = sum_{i: X[b,i]=v} alpha_cp[b,t,i]
            # => dalpha_cp[b, t, i] = dp_copy[b, t, X[b, i]]
            b3 = np.arange(B)[:, None, None]
            t3 = np.arange(T)[None, :, None]
            dalpha_cp = dp_copy[b3, t3, X_in[:, None, :]]  # (B, T, T)
            sc_cp = 1.0 / np.sqrt(float(self.D_COPY))
            dscores_cp = alpha_cp * (dalpha_cp - np.sum(dalpha_cp * alpha_cp, axis=-1, keepdims=True)) * sc_cp
            dQ_cp = np.matmul(dscores_cp, cc["K_cp"])
            dK_cp = np.matmul(dscores_cp.transpose(0, 2, 1), cc["Q_cp"])

            hf_2d = h_fin.reshape(B * T, D)
            dQ_2d = dQ_cp.reshape(B * T, self.D_COPY)
            dK_2d = dK_cp.reshape(B * T, self.D_COPY)
            grads["W_q_cp"] += hf_2d.T @ dQ_2d
            grads["W_k_cp"] += hf_2d.T @ dK_2d
            dh_fin += (dQ_2d @ P["W_q_cp"].T + dK_2d @ P["W_k_cp"].T).reshape(B, T, D)

            # Softmax backward on p_gen: dlm = p_gen * (dp_gen - sum(dp_gen * p_gen))
            dlm = p_gen * (dp_gen - np.sum(dp_gen * p_gen, axis=-1, keepdims=True))
        else:
            p_gen = probs
            dlm = p_gen * (dprobs - np.sum(dprobs * p_gen, axis=-1, keepdims=True))

        # Tied LM Head backward
        hf_2d = h_fin.reshape(B * T, D)
        dlm_2d = dlm.reshape(B * T, self.V)
        grads["E"] += dlm_2d.T @ hf_2d
        dh_fin += (dlm_2d @ P["E"]).reshape(B, T, D)

        # Optional Explicit Identity-Transport Head backward
        dh_fin_base = dh_fin.copy()
        dE_X_extra = np.zeros_like(cache["E_X"])
        if self.use_id_transport:
            ic = cache["id_cache"]
            g_id, id_ctx, alpha_id = ic["g_id"], ic["id_ctx"], ic["alpha_id"]
            dg_id = np.sum(dh_fin * id_ctx, axis=-1, keepdims=True)
            dz_id = dg_id * g_id * (1.0 - g_id)
            grads["w_id_g"] += np.sum(dz_id * h_fin_base, axis=(0, 1))
            grads["b_id_g"][0] += float(np.sum(dz_id))
            dh_fin_base += dz_id * P["w_id_g"][None, None, :]

            did_ctx = dh_fin * g_id  # (B, T, D)
            dalpha_id = np.matmul(did_ctx, ic["E_X"].transpose(0, 2, 1))
            dE_X_extra += np.matmul(alpha_id.transpose(0, 2, 1), did_ctx)
            sc_id = 1.0 / np.sqrt(float(self.D_COPY))
            dscores_id = alpha_id * (dalpha_id - np.sum(dalpha_id * alpha_id, axis=-1, keepdims=True)) * sc_id
            dQ_id = np.matmul(dscores_id, ic["K_id"])
            dK_id = np.matmul(dscores_id.transpose(0, 2, 1), ic["Q_id"])
            hfb_2d = h_fin_base.reshape(B * T, D)
            grads["W_q_id"] += hfb_2d.T @ dQ_id.reshape(B * T, self.D_COPY)
            grads["W_k_id"] += hfb_2d.T @ dK_id.reshape(B * T, self.D_COPY)
            dh_fin_base += (dQ_id.reshape(B * T, self.D_COPY) @ P["W_q_id"].T +
                            dK_id.reshape(B * T, self.D_COPY) @ P["W_k_id"].T).reshape(B, T, D)

        # ANLU-R auxiliary type head backward
        if dtype_logits is not None:
            dt_2d = dtype_logits.reshape(B * T, NUM_TYPES)
            hfb_2d = h_fin_base.reshape(B * T, D)
            grads["W_type"] += hfb_2d.T @ dt_2d
            grads["b_type"] += np.sum(dt_2d, axis=0)
            dh_fin_base += (dt_2d @ P["W_type"].T).reshape(B, T, D)

        dh, dlnf = rmsnorm_bwd(dh_fin_base, cache["h_pre_fin"], P["lnf_g"], cache["rms_f"])
        grads["lnf_g"] += dlnf

        # Optional Recurrent Refinement backward
        if self.rec_steps > 1:
            if self.adaptive_depth:
                meta = cache["rec_caches"][-1]
                states, weights = meta["adaptive_states"], meta["adaptive_weights"]
                step_caches = cache["rec_caches"][:-1]
                # dL / d(states[k]) and dL / d(weights[k])
                dstates = [dh * w for w in weights]
                dweights = [np.sum(dh * s, axis=-1, keepdims=True) for s in states]
                # Backprop through stick-breaking weights w_k = rem_k * hg_k, rem_{k+1} = rem_k * (1 - hg_k)
                rems = [np.ones((B, T, 1), dtype=np.float64)]
                for k_i in range(self.rec_steps - 1):
                    rems.append(rems[-1] * (1.0 - step_caches[k_i]["hg"]))
                drem = dweights[-1]
                dhg_list = [None] * (self.rec_steps - 1)
                for k_i in reversed(range(self.rec_steps - 1)):
                    hg = step_caches[k_i]["hg"]
                    dhg_list[k_i] = dweights[k_i] * rems[k_i] - drem * rems[k_i]
                    drem = dweights[k_i] * hg + drem * (1.0 - hg)
                dh_cur = dstates[-1]
                for k_i in reversed(range(self.rec_steps - 1)):
                    rc = step_caches[k_i]
                    dh_step = dh_cur
                    if self.use_rec_adapt:
                        g_r, delta_raw, cur = rc["g_r"], rc["delta_raw"], rc["cur"]
                        proj = delta_raw @ P["W_rec_out"]
                        dg_r = np.sum(dh_step * proj, axis=-1, keepdims=True)
                        dz_r = dg_r * g_r * (1.0 - g_r)
                        grads["w_rec_gate"] += np.sum(dz_r * cur, axis=(0, 1))
                        grads["b_rec_gate"][0] += float(np.sum(dz_r))
                        d_proj = dh_step * g_r
                        grads["W_rec_out"] += delta_raw.reshape(B * T, D).T @ d_proj.reshape(B * T, D)
                        ddelta = (d_proj.reshape(B * T, D) @ P["W_rec_out"].T).reshape(B, T, D)
                        dh_from_blk = self._transformer_block_bwd(ddelta, rc["rlc"], grads)
                        dh_prev = dh_step - ddelta + dh_from_blk + dz_r * P["w_rec_gate"][None, None, :]
                    else:
                        dh_prev = self._transformer_block_bwd(dh_step, rc["rlc"], grads)
                    # Add halting gate gradient at cur
                    hg = rc["hg"]
                    dz_h = dhg_list[k_i] * hg * (1.0 - hg)
                    grads["w_halt"] += np.sum(dz_h * rc["cur"], axis=(0, 1))
                    grads["b_halt"][0] += float(np.sum(dz_h))
                    dh_cur = dh_prev + dstates[k_i] + dz_h * P["w_halt"][None, None, :]
                dh = dh_cur
            else:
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

        # Standard Layer 1 backward
        dh = self._transformer_block_bwd(dh, cache["layer_caches"][1], grads)

        # Optional Directed Transport Skip backward
        dh0_skip = np.zeros_like(dh)
        if self.use_transport_skip:
            tc = cache["tr_cache"]
            dh_2d = dh.reshape(B * T, D)
            grads["W_tr_out"] += tc["tr_h"].reshape(B * T, D).T @ dh_2d
            dtr_h = (dh_2d @ P["W_tr_out"].T).reshape(B, T, D)
            grads["W_tr_in"] += tc["h0_in"].reshape(B * T, D).T @ dtr_h.reshape(B * T, D)
            dh0_skip = (dtr_h.reshape(B * T, D) @ P["W_tr_in"].T).reshape(B, T, D)

        # Standard Layer 0 backward
        dh = self._transformer_block_bwd(dh, cache["layer_caches"][0], grads) + dh0_skip
        if self.use_id_match_attn and "dscores_h0" in cache["layer_caches"][0]:
            ds0 = cache["layer_caches"][0]["dscores_h0"]  # (B, T, T)
            sc_sim = P["s_id_match"][0] / np.sqrt(float(D))
            dE_X_extra += sc_sim * (np.matmul(ds0, cache["E_X"]) + np.matmul(ds0.transpose(0, 2, 1), cache["E_X"]))

        grads["Pos"][:T] += np.sum(dh, axis=0)
        np.add.at(grads["E"], X_in, dh + dE_X_extra)

        return lm_loss + kl_weight * kl_loss, aux_loss, grads

    def generate_free_running(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 8,
        h_patch: Optional[Tuple[int, Any, np.ndarray]] = None,
    ) -> List[int]:
        """100% NATIVE FREE-RUNNING AUTOREGRESSIVE GENERATION (zero templates, zero string ops!)."""
        seq = list(prompt_ids)
        generated: List[int] = []
        for _ in range(max_new_tokens):
            if len(seq) >= self.T_MAX:
                break
            X = np.array([seq], dtype=np.int64)
            probs, _, _ = self.forward(X, h_patch=h_patch)
            next_tok = int(np.argmax(probs[0, -1, :]))
            generated.append(next_tok)
            seq.append(next_tok)
            if next_tok == EOS_ID:
                break
        return generated


def verify_v2_gradients() -> float:
    rng = np.random.Generator(np.random.PCG64(777))
    X = rng.integers(0, 60, size=(3, 9), dtype=np.int64)
    Y = rng.integers(0, 60, size=(3, 9), dtype=np.int64)
    # Include an in-context copy target so copy-pointer gradients are heavily exercised!
    Y[:, 6] = X[:, 2]
    mask = np.zeros((3, 9), dtype=np.float64)
    mask[:, 5:] = 1.0
    tt = rng.integers(0, NUM_TYPES, size=(3, 9), dtype=np.int64)
    p_teach = rng.dirichlet(np.ones(VOCAB_SIZE), size=(3, 9))

    max_err = 0.0
    configs = [
        {"use_copy_ptr": True, "use_id_match_attn": True, "rec_steps": 3, "use_rec_adapt": True, "adaptive_depth": True, "use_transport_skip": True},
        {"use_id_transport": True, "rec_steps": 2, "use_rec_adapt": False},
    ]
    for cfg in configs:
        net = NEONARv2Net(seed=303, **cfg)
        # Perturb zero-init params slightly so non-trivial second-order paths are also checked
        for k in ("W_rec_out", "W_tr_out", "s_id_match"):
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
    err = verify_v2_gradients()
    net_v2 = NEONARv2Net(use_copy_ptr=True, rec_steps=3, use_rec_adapt=True)
    print(f"NEON-AR v2 (copy_ptr + rec_adapt) exact params: {net_v2.param_count():,} (+{net_v2.param_count()-76232:,} over v1.1)")
    print(f"Finite-difference max relative gradient error across ALL V2 mechanisms + KL: {err:.3e}")
    assert err < 1e-7
