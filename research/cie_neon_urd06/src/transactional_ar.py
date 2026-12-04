"""
CIE-URD-06 — Transactional Persistent State & Zero-Gradient-Safe PreservingAdamW for NEON-AR v1
================================================================================================
Extends CIE-NEON11's 9-component Split-Transaction `DevelopmentalState` for `NEONARNet` with:
  1. Zero-gradient-safe sparse embedding weight decay (`active_embed_wd=True`):
     Decoupled weight decay on `E` applies ONLY to token rows with non-zero gradient in the
     current step (plus zero decay on RMSNorm gains `ln*` and biases `b*`). This directly
     implements `CIE-FV02`'s `std_weight_decay_harms_incumbent` lesson: strictly unseen
     vocabulary tokens (such as `ivo, jude, kora, leo`) are never silently shrunk by blind
     optimizer weight decay before they are encountered, while actively trained tokens (`0..15`,
     concepts, operators) receive full weight decay for autonomous geometric crystallization!
  2. Complete-displacement `PreservingAdamW` (`CIE-FV02` total_update_safe_proj_optimal).
  3. Complete 9-component `.npz` + `.json` checkpoint serialization and Split-Transaction rollback.
"""

from __future__ import annotations

import copy
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from neon_ar import NEONARNet


@dataclass
class ResourceLedger:
    train_flops: int = 0
    diag_flops: int = 0
    verif_flops: int = 0
    txn_snapshots: int = 0
    txn_rollbacks: int = 0
    txn_bytes_copied: int = 0
    updates: int = 0
    wall_seconds: float = 0.0
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def total_flops(self) -> int:
        return self.train_flops + self.diag_flops + self.verif_flops

    def finish_timer(self) -> None:
        self.wall_seconds = time.perf_counter() - self._t0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_flops": self.train_flops,
            "diag_flops": self.diag_flops,
            "verif_flops": self.verif_flops,
            "total_flops": self.total_flops(),
            "txn_snapshots": self.txn_snapshots,
            "txn_rollbacks": self.txn_rollbacks,
            "txn_bytes_copied": self.txn_bytes_copied,
            "updates": self.updates,
            "wall_seconds": round(self.wall_seconds, 4),
        }


class ARDevelopmentalState:
    def __init__(
        self,
        net: NEONARNet,
        lr: float = 4e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 2e-2,
        eps: float = 1e-8,
        seed: int = 202606,
    ):
        self.net = net
        self.m: "OrderedDict[str, np.ndarray]" = OrderedDict(
            (k, np.zeros_like(v)) for k, v in net.params.items()
        )
        self.v: "OrderedDict[str, np.ndarray]" = OrderedDict(
            (k, np.zeros_like(v)) for k, v in net.params.items()
        )
        self.step: int = 0
        self.t_row: np.ndarray = np.zeros(net.V, dtype=np.int64)
        self.lr_sched: Dict[str, float] = {
            "lr": lr,
            "base_lr": lr,
            "beta1": beta1,
            "beta2": beta2,
            "weight_decay": weight_decay,
            "eps": eps,
        }
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.data_cursor: Dict[str, int] = {}
        self.buffers: Dict[str, Any] = {}
        self.K_dev: List[Dict[str, Any]] = []

    def clone_exec_snapshot(self, ledger: Optional[ResourceLedger] = None) -> Dict[str, Any]:
        snap = {
            "params": OrderedDict((k, v.copy()) for k, v in self.net.params.items()),
            "m": OrderedDict((k, v.copy()) for k, v in self.m.items()),
            "v": OrderedDict((k, v.copy()) for k, v in self.v.items()),
            "step": int(self.step),
            "lr_sched": copy.deepcopy(self.lr_sched),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "data_cursor": copy.deepcopy(self.data_cursor),
            "buffers": copy.deepcopy(self.buffers),
        }
        if ledger is not None:
            ledger.txn_snapshots += 1
            ledger.txn_bytes_copied += 3 * self.net.param_count() * 8
        return snap

    def restore_exec_snapshot(
        self,
        snap: Dict[str, Any],
        failure_cert: Optional[Dict[str, Any]] = None,
        ledger: Optional[ResourceLedger] = None,
    ) -> None:
        self.net.params = OrderedDict((k, v.copy()) for k, v in snap["params"].items())
        self.m = OrderedDict((k, v.copy()) for k, v in snap["m"].items())
        self.v = OrderedDict((k, v.copy()) for k, v in snap["v"].items())
        self.step = int(snap["step"])
        self.lr_sched = copy.deepcopy(snap["lr_sched"])
        self.rng.bit_generator.state = copy.deepcopy(snap["rng_state"])
        self.data_cursor = copy.deepcopy(snap["data_cursor"])
        self.buffers = copy.deepcopy(snap["buffers"])
        if failure_cert is not None:
            self.K_dev.append(copy.deepcopy(failure_cert))
        if ledger is not None:
            ledger.txn_rollbacks += 1
            ledger.txn_bytes_copied += 3 * self.net.param_count() * 8

    def adamw_step(
        self,
        grads: "OrderedDict[str, np.ndarray]",
        incumbent_grads: Optional[List["OrderedDict[str, np.ndarray]"]] = None,
        safety_margin: float = 0.0,
        active_embed_wd: bool = True,
        active_token_mask: Optional[np.ndarray] = None,
        max_grad_norm: float = 2.0,
        ledger: Optional[ResourceLedger] = None,
    ) -> Dict[str, float]:
        self.step += 1
        t = self.step
        lr = self.lr_sched["lr"]
        b1 = self.lr_sched["beta1"]
        b2 = self.lr_sched["beta2"]
        wd = self.lr_sched["weight_decay"]
        eps = self.lr_sched["eps"]
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)

        # Global gradient clipping for stable causal Transformer updates
        total_gn2 = sum(float(np.sum(g * g)) for g in grads.values())
        gnorm = float(np.sqrt(total_gn2))
        g_scale = (max_grad_norm / gnorm) if (max_grad_norm > 0 and gnorm > max_grad_norm) else 1.0

        delta_parts: List[np.ndarray] = []
        shapes: List[Tuple[str, Tuple[int, ...], int]] = []
        for k, p in self.net.params.items():
            g = grads[k] * g_scale
            if k == "E" and active_token_mask is not None:
                # URD06-V2-T3 Per-Token-Step Sparse-Tail-Safe AdamW for Tied Embeddings:
                # Active batch tokens (X_in U Y_tgt) get AdamW with exact PER-TOKEN bias correction
                # `t_row[u]` (eliminating the 3.16x first-activation overshoot!).
                # Unvisited vocabulary rows receive ONLY plain SGD (-lr * g, 0 WD, frozen m/v),
                # eliminating AdamW softmax-tail rank-1 collapse (URD06-T6)!
                act_bool = active_token_mask.astype(bool)
                self.t_row[act_bool] += 1
                act = act_bool[:, None].astype(np.float64)  # (V, 1)
                self.m[k] = np.where(act > 0.5, b1 * self.m[k] + (1.0 - b1) * g, self.m[k])
                self.v[k] = np.where(act > 0.5, b2 * self.v[k] + (1.0 - b2) * (g * g), self.v[k])
                t_safe = np.maximum(self.t_row, 1)[:, None].astype(np.float64)
                m_hat = self.m[k] / (1.0 - (b1 ** t_safe))
                v_hat = self.v[k] / (1.0 - (b2 ** t_safe))
                d_act = -lr * wd * p - lr * (m_hat / (np.sqrt(v_hat) + eps))
                d_inact = -lr * g  # plain SGD tail: zero WD, zero 1/sqrt(v) amplification
                d = act * d_act + (1.0 - act) * d_inact
            else:
                self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
                self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
                m_hat = self.m[k] / bc1
                v_hat = self.v[k] / bc2

                # Zero weight decay on RMSNorm gains and biases; zero-gradient-safe row decay on E
                if k.startswith("ln") or k.startswith("b") or k == "Pos":
                    wd_term = 0.0
                elif k == "E" and active_embed_wd:
                    active_rows = (np.sum(np.abs(g), axis=-1, keepdims=True) > 1e-12).astype(np.float64)
                    wd_term = lr * wd * p * active_rows
                else:
                    wd_term = lr * wd * p

                d = -wd_term - lr * (m_hat / (np.sqrt(v_hat) + eps))
            delta_parts.append(d.ravel())
            shapes.append((k, p.shape, p.size))

        delta_cand = np.concatenate(delta_parts)
        delta_applied = delta_cand.copy()

        max_pre_dot = 0.0
        max_post_dot = 0.0
        proj_distortion = 0.0
        if incumbent_grads:
            inc_vecs = [
                np.concatenate([ig[k].ravel() for k, _, _ in shapes])
                for ig in incumbent_grads
            ]
            pre_dots = [float(np.dot(gv, delta_cand)) for gv in inc_vecs]
            max_pre_dot = max(pre_dots)
            for _ in range(3 if len(inc_vecs) > 1 else 1):
                for gv in inc_vecs:
                    gn2 = float(np.dot(gv, gv))
                    if gn2 > 1e-18:
                        dot_val = float(np.dot(gv, delta_applied))
                        if dot_val > -safety_margin:
                            delta_applied -= ((dot_val + safety_margin) / gn2) * gv
            post_dots = [float(np.dot(gv, delta_applied)) for gv in inc_vecs]
            max_post_dot = max(post_dots)
            diff = delta_applied - delta_cand
            proj_distortion = float(np.sqrt(np.dot(diff, diff)))

        offset = 0
        for k, shp, sz in shapes:
            self.net.params[k] = self.net.params[k] + delta_applied[offset:offset + sz].reshape(shp)
            offset += sz

        if ledger is not None:
            ledger.updates += 1

        return {
            "grad_norm": gnorm,
            "disp_norm": float(np.sqrt(np.dot(delta_applied, delta_applied))),
            "max_pre_inc_dot": max_pre_dot,
            "max_post_inc_dot": max_post_dot,
            "proj_distortion": proj_distortion,
        }

    def save_checkpoint(self, path_prefix: Path, metadata: Dict[str, Any]) -> Dict[str, str]:
        path_prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = path_prefix.with_suffix(".npz")
        meta_path = path_prefix.with_suffix(".json")
        arrays: Dict[str, np.ndarray] = {}
        for k, v in self.net.params.items():
            arrays[f"p__{k}"] = v
            arrays[f"m__{k}"] = self.m[k]
            arrays[f"v__{k}"] = self.v[k]
        arrays["t_row"] = self.t_row
        np.savez(npz_path, **arrays)

        state_json = {
            "step": self.step,
            "lr_sched": self.lr_sched,
            "rng_state": {
                "bit_generator": self.rng.bit_generator.state["bit_generator"],
                "state": {k: str(v) for k, v in self.rng.bit_generator.state["state"].items()},
                "has_uint32": int(self.rng.bit_generator.state["has_uint32"]),
                "uinteger": int(self.rng.bit_generator.state["uinteger"]),
            },
            "data_cursor": self.data_cursor,
            "K_dev": self.K_dev,
            "param_count": self.net.param_count(),
            "metadata": metadata,
        }
        meta_path.write_text(json.dumps(state_json, indent=2) + "\n", encoding="utf-8")
        return {"npz": str(npz_path), "json": str(meta_path)}

    def load_checkpoint(self, path_prefix: Path) -> Dict[str, Any]:
        npz_path = path_prefix.with_suffix(".npz")
        meta_path = path_prefix.with_suffix(".json")
        data = np.load(npz_path)
        for k in self.net.params.keys():
            self.net.params[k] = data[f"p__{k}"].astype(np.float64).copy()
            self.m[k] = data[f"m__{k}"].astype(np.float64).copy()
            self.v[k] = data[f"v__{k}"].astype(np.float64).copy()
        if "t_row" in data:
            self.t_row = data["t_row"].astype(np.int64).copy()
        else:
            self.t_row = np.zeros(self.net.V, dtype=np.int64)
        st = json.loads(meta_path.read_text(encoding="utf-8"))
        self.step = int(st["step"])
        self.lr_sched = dict(st["lr_sched"])
        rs = st["rng_state"]
        self.rng.bit_generator.state = {
            "bit_generator": rs["bit_generator"],
            "state": {k: int(v) for k, v in rs["state"].items()},
            "has_uint32": int(rs["has_uint32"]),
            "uinteger": int(rs["uinteger"]),
        }
        self.data_cursor = dict(st["data_cursor"])
        self.K_dev = list(st["K_dev"])
        return st["metadata"]
