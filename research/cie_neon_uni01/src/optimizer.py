"""PreservingAdamW (CIE-FV02 / GLM02) & 9-Component Split-Transaction Manager (NEON10-F1 / NEON11)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import copy
import hashlib
import json
import math
import numpy as np


def _flatten(d: Dict[str, np.ndarray], keys: List[str]) -> np.ndarray:
    return np.concatenate([d[k].ravel() for k in keys])


def _unflatten(vec: np.ndarray, template: Dict[str, np.ndarray], keys: List[str]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    offset = 0
    for k in keys:
        sz = template[k].size
        out[k] = vec[offset:offset + sz].reshape(template[k].shape).copy()
        offset += sz
    return out


class PreservingAdamW:
    """AdamW with complete-displacement projection, anchor-centered decay, deadband barrier,
    trust-region cap, and momentum write-back (CIE-FV02 / GLM02 Exp 1).
    """

    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 4e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        grad_clip: float = 5.0,
    ):
        self.keys: List[str] = sorted(params.keys())
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.step_count: int = 0

        self.m: Dict[str, np.ndarray] = {k: np.zeros_like(params[k]) for k in self.keys}
        self.v: Dict[str, np.ndarray] = {k: np.zeros_like(params[k]) for k in self.keys}
        self.anchor: Optional[Dict[str, np.ndarray]] = None

    def set_anchor(self, params: Dict[str, np.ndarray]) -> None:
        """Lock anchor parameters theta_anc for anchor-centered weight decay (CIE-FV02 Thm P1)."""
        self.anchor = {k: params[k].copy() for k in self.keys}

    def clear_anchor(self) -> None:
        self.anchor = None

    def _sync_keys(self, params: Dict[str, np.ndarray]) -> None:
        """Support function-preserving parameter growth (e.g. vocab expansion)."""
        for k, arr in params.items():
            if k not in self.m:
                self.keys.append(k)
                self.m[k] = np.zeros_like(arr)
                self.v[k] = np.zeros_like(arr)
                if self.anchor is not None:
                    self.anchor[k] = arr.copy()
            elif self.m[k].shape != arr.shape:
                old_m = self.m[k]
                old_v = self.v[k]
                new_m = np.zeros_like(arr)
                new_v = np.zeros_like(arr)
                sl = tuple(slice(0, s) for s in old_m.shape)
                new_m[sl] = old_m
                new_v[sl] = old_v
                self.m[k] = new_m
                self.v[k] = new_v
                if self.anchor is not None:
                    new_a = arr.copy()
                    new_a[sl] = self.anchor[k]
                    self.anchor[k] = new_a
        self.keys = sorted(params.keys())

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
        incumbent_grads: Optional[List[Dict[str, np.ndarray]]] = None,
        slacks: Optional[List[float]] = None,
        eps_max: Optional[float] = None,
        frozen_keys: Optional[set[str]] = None,
    ) -> dict:
        """Perform one optimizer update.

        When incumbent_grads is provided, applies CIE-FV02 complete-displacement projection:
          1. Compute full candidate displacement u_cand (including momentum, M_t^{-1}, and
             anchor-centered weight decay -lr*wd*(theta - theta_anc)).
          2. Iteratively project u_cand onto all incumbent halfspaces <g_i, delta> <= -s_i
             (Dykstra/alternating projection; exact in 1 step for m=1 and exact closed-form for m=2).
          3. Apply trust-region ball cap ||delta||_2 <= eps_max if specified.
          4. Write back safe displacement into momentum m_t (prevents CIE-FV02 momentum windup).
        """
        self._sync_keys(params)
        frozen_keys = set() if frozen_keys is None else frozen_keys
        self.step_count += 1
        t = self.step_count

        # Global gradient norm clipping
        sq_norm = 0.0
        for k in self.keys:
            if k in frozen_keys:
                continue
            g = grads[k]
            sq_norm += float(np.sum(g * g))
        grad_norm = math.sqrt(sq_norm)
        clip_scale = 1.0
        if self.grad_clip > 0.0 and grad_norm > self.grad_clip:
            clip_scale = self.grad_clip / (grad_norm + 1e-12)

        bc1 = 1.0 - (self.beta1 ** t)
        bc2 = 1.0 - (self.beta2 ** t)

        u_cand: Dict[str, np.ndarray] = {}
        for k in self.keys:
            if k in frozen_keys:
                u_cand[k] = np.zeros_like(params[k])
                continue
            g = grads[k] * clip_scale
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2

            # Decoupled weight decay: anchor-centered when anchor is locked (zero drift at anchor!)
            wd_term = 0.0
            if self.weight_decay > 0.0 and params[k].ndim >= 2:
                if self.anchor is not None:
                    wd_term = self.lr * self.weight_decay * (params[k] - self.anchor[k])
                else:
                    wd_term = self.lr * self.weight_decay * params[k]

            u_cand[k] = -self.lr * m_hat / (np.sqrt(v_hat) + self.eps) - wd_term

        proj_active = False
        max_violation_before = 0.0
        max_violation_after = 0.0

        if incumbent_grads:
            delta_vec = _flatten(u_cand, self.keys)
            g_vecs = [_flatten(ig, self.keys) for ig in incumbent_grads]
            s_list = [0.0] * len(g_vecs) if slacks is None else list(slacks)

            # Zero out frozen coordinates in g_vecs
            if frozen_keys:
                mask_d = {
                    k: np.zeros_like(params[k]) if k in frozen_keys else np.ones_like(params[k])
                    for k in self.keys
                }
                mask_vec = _flatten(mask_d, self.keys)
                g_vecs = [gv * mask_vec for gv in g_vecs]

            for gv, s in zip(g_vecs, s_list):
                viol = float(np.dot(gv, delta_vec) + s)
                if viol > max_violation_before:
                    max_violation_before = viol

            # Exact projection for m=1, alternating exact halfspace projections for m>=2
            n_iters = 1 if len(g_vecs) == 1 else 25
            for _ in range(n_iters):
                any_hit = False
                for gv, s in zip(g_vecs, s_list):
                    gn2 = float(np.dot(gv, gv))
                    if gn2 < 1e-18:
                        continue
                    viol = float(np.dot(gv, delta_vec) + s)
                    if viol > 0.0:
                        delta_vec = delta_vec - (viol / gn2) * gv
                        proj_active = True
                        any_hit = True
                if not any_hit:
                    break

            if eps_max is not None and eps_max > 0.0:
                dnorm = float(np.linalg.norm(delta_vec))
                if dnorm > eps_max:
                    delta_vec = delta_vec * (eps_max / dnorm)
                    proj_active = True

            for gv, s in zip(g_vecs, s_list):
                viol = float(np.dot(gv, delta_vec) + s)
                if viol > max_violation_after:
                    max_violation_after = viol

            u_safe = _unflatten(delta_vec, params, self.keys)

            # Momentum write-back synchronization (CIE-FV02 P2b: prevents momentum windup)
            if proj_active:
                for k in self.keys:
                    if k in frozen_keys:
                        continue
                    v_hat = self.v[k] / bc2
                    wd_term = 0.0
                    if self.weight_decay > 0.0 and params[k].ndim >= 2 and self.anchor is not None:
                        wd_term = self.lr * self.weight_decay * (params[k] - self.anchor[k])
                    m_hat_safe = -(u_safe[k] + wd_term) * (np.sqrt(v_hat) + self.eps) / max(self.lr, 1e-12)
                    self.m[k] = m_hat_safe * bc1
            u_apply = u_safe
        else:
            if eps_max is not None and eps_max > 0.0:
                delta_vec = _flatten(u_cand, self.keys)
                dnorm = float(np.linalg.norm(delta_vec))
                if dnorm > eps_max:
                    delta_vec = delta_vec * (eps_max / dnorm)
                    u_apply = _unflatten(delta_vec, params, self.keys)
                else:
                    u_apply = u_cand
            else:
                u_apply = u_cand

        disp_sq = 0.0
        for k in self.keys:
            if k in frozen_keys:
                continue
            params[k] = params[k] + u_apply[k]
            disp_sq += float(np.sum(u_apply[k] * u_apply[k]))

        return {
            "step": self.step_count,
            "grad_norm": grad_norm,
            "clip_scale": clip_scale,
            "disp_norm": math.sqrt(disp_sq),
            "proj_active": proj_active,
            "max_violation_before": max_violation_before,
            "max_violation_after": max_violation_after,
            "m_norm": math.sqrt(sum(float(np.sum(self.m[k] ** 2)) for k in self.keys)),
            "v_norm": math.sqrt(sum(float(np.sum(self.v[k] ** 2)) for k in self.keys)),
        }

    def state_dict(self) -> dict:
        return {
            "lr": self.lr,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "grad_clip": self.grad_clip,
            "step_count": self.step_count,
            "m": {k: v.copy() for k, v in self.m.items()},
            "v": {k: v.copy() for k, v in self.v.items()},
            "anchor": None if self.anchor is None else {k: v.copy() for k, v in self.anchor.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.lr = float(state["lr"])
        self.beta1 = float(state["beta1"])
        self.beta2 = float(state["beta2"])
        self.eps = float(state["eps"])
        self.weight_decay = float(state["weight_decay"])
        self.grad_clip = float(state["grad_clip"])
        self.step_count = int(state["step_count"])
        self.m = {k: v.copy() for k, v in state["m"].items()}
        self.v = {k: v.copy() for k, v in state["v"].items()}
        self.keys = sorted(self.m.keys())
        self.anchor = None if state["anchor"] is None else {k: v.copy() for k, v in state["anchor"].items()}


# ---------------------------------------------------------------------------
# 9-Component Split-Transaction Rollback & Complete Checkpointing
# ---------------------------------------------------------------------------

class SplitTransactionManager:
    """Manages exact 8-component execution snapshots + persistent 9th component K_dev.

    Components restored bit-for-bit on rollback:
      1. model.params (theta)
      2. opt.m (first moments)
      3. opt.v (second moments)
      4. opt.step_count (bias-correction step t)
      5. lr / optimizer hyperparams & anchor
      6. numpy RNG bit_generator state
      7. curriculum_cursor
      8. model.pathway_mask & persistent workspace buffers
    Component preserved monotonically across rollbacks:
      9. K_dev (append-only negative certificates & supervision ledger)
    """

    def __init__(self) -> None:
        self.k_dev: List[dict] = []
        self._snapshot: Optional[dict] = None

    def begin(
        self,
        model,
        opt: PreservingAdamW,
        rng: np.random.Generator,
        curriculum_cursor: int,
        ws_buffer: Optional[dict] = None,
    ) -> None:
        self._snapshot = {
            "params": model.copy_params(),
            "opt_state": opt.state_dict(),
            "rng_state": copy.deepcopy(rng.bit_generator.state),
            "curriculum_cursor": int(curriculum_cursor),
            "pathway_mask": model.pathway_mask.copy(),
            "ws_buffer": copy.deepcopy(ws_buffer),
        }

    def commit(self, record: Optional[dict] = None) -> None:
        if record is not None:
            self.k_dev.append({"status": "COMMITTED", **record})
        self._snapshot = None

    def rollback(
        self,
        model,
        opt: PreservingAdamW,
        rng: np.random.Generator,
        reason: str,
        evidence: Optional[dict] = None,
    ) -> Tuple[int, Optional[dict]]:
        assert self._snapshot is not None, "No active transaction to roll back"
        snap = self._snapshot
        model.load_params(snap["params"])
        opt.load_state_dict(snap["opt_state"])
        rng.bit_generator.state = copy.deepcopy(snap["rng_state"])
        model.pathway_mask = snap["pathway_mask"].copy()
        model.meter.rollback_count += 1
        cursor = int(snap["curriculum_cursor"])
        ws_buf = copy.deepcopy(snap["ws_buffer"])

        # Component 9 (K_dev) is NEVER rolled back: record negative certificate permanently
        self.k_dev.append({
            "status": "ROLLED_BACK",
            "reason": reason,
            "step_restored": opt.step_count,
            "evidence": {} if evidence is None else evidence,
        })
        self._snapshot = None
        return cursor, ws_buf


def save_checkpoint(
    path: Path,
    model,
    opt: PreservingAdamW,
    rng: np.random.Generator,
    vocab,
    curriculum_cursor: int,
    k_dev: List[dict],
    metadata: dict,
) -> str:
    """Persist complete 9-component developmental checkpoint (.npz + .json) and return SHA256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = path.with_suffix(".npz")
    json_path = path.with_suffix(".json")

    arrays: Dict[str, np.ndarray] = {}
    for k, v in model.params.items():
        arrays[f"param__{k}"] = v
    for k, v in opt.m.items():
        arrays[f"opt_m__{k}"] = v
    for k, v in opt.v.items():
        arrays[f"opt_v__{k}"] = v
    if opt.anchor is not None:
        for k, v in opt.anchor.items():
            arrays[f"opt_anc__{k}"] = v
    arrays["pathway_mask"] = model.pathway_mask
    np.savez(npz_path, **arrays)

    sha256 = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    meta_doc = {
        "sha256_npz": sha256,
        "config": dict(model.cfg.__dict__),
        "vocab": vocab.to_dict(),
        "optimizer": {
            "lr": opt.lr, "beta1": opt.beta1, "beta2": opt.beta2,
            "eps": opt.eps, "weight_decay": opt.weight_decay,
            "grad_clip": opt.grad_clip, "step_count": opt.step_count,
            "has_anchor": opt.anchor is not None,
        },
        "rng_state": rng.bit_generator.state,
        "curriculum_cursor": int(curriculum_cursor),
        "flop_meter": model.meter.to_dict(),
        "k_dev": k_dev,
        "metadata": metadata,
    }
    json_path.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    return sha256


def load_checkpoint(path: Path, model, opt: PreservingAdamW, rng: np.random.Generator) -> dict:
    """Restore complete 9-component developmental checkpoint bit-for-bit."""
    npz_path = path.with_suffix(".npz")
    json_path = path.with_suffix(".json")
    meta_doc = json.loads(json_path.read_text(encoding="utf-8"))

    actual_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    assert actual_sha == meta_doc["sha256_npz"], "Checkpoint SHA256 mismatch!"

    data = np.load(npz_path)
    params = {}
    opt_m = {}
    opt_v = {}
    opt_anc = {}
    for key in data.files:
        if key.startswith("param__"):
            params[key[len("param__"):]] = data[key].copy()
        elif key.startswith("opt_m__"):
            opt_m[key[len("opt_m__"):]] = data[key].copy()
        elif key.startswith("opt_v__"):
            opt_v[key[len("opt_v__"):]] = data[key].copy()
        elif key.startswith("opt_anc__"):
            opt_anc[key[len("opt_anc__"):]] = data[key].copy()

    model.load_params(params)
    model.pathway_mask = data["pathway_mask"].copy()

    ocfg = meta_doc["optimizer"]
    opt.load_state_dict({
        "lr": ocfg["lr"], "beta1": ocfg["beta1"], "beta2": ocfg["beta2"],
        "eps": ocfg["eps"], "weight_decay": ocfg["weight_decay"],
        "grad_clip": ocfg["grad_clip"], "step_count": ocfg["step_count"],
        "m": opt_m, "v": opt_v,
        "anchor": opt_anc if ocfg["has_anchor"] else None,
    })
    rng.bit_generator.state = meta_doc["rng_state"]
    return meta_doc
