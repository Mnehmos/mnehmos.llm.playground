"""Full resource accounting, checkpoint hashing, and RNG persistence for CIE-GLM01.

Implements Section 14 (Resource accounting) and Section 15 (Persistence & reproducibility):
tracks stored, active, trainable, and nonzero parameters, precision, workspace storage,
optimizer state bytes, training examples, gradient updates, inference passes, diagnostic/
intervention/verification/failed costs, wall-clock time, peak memory, and SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def set_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def count_parameters(model: nn.Module) -> Dict[str, Any]:
    """Exact breakdown of stored, trainable, frozen, active, nonzero parameters and bytes."""
    stored = 0
    trainable = 0
    nonzero = 0
    param_bytes = 0
    dtypes = set()
    for p in model.parameters():
        n = p.numel()
        stored += n
        if p.requires_grad:
            trainable += n
        nonzero += int((p.detach() != 0).sum().item())
        param_bytes += n * p.element_size()
        dtypes.add(str(p.dtype))

    buffer_floats = 0
    buffer_bytes = 0
    persistent_mem_floats = 0
    for name, b in model.named_buffers():
        n = b.numel()
        buffer_floats += n
        buffer_bytes += n * b.element_size()
        if "prim_mem" in name or "dev_mem" in name or "basis" in name or "hyp_bank" in name:
            persistent_mem_floats += n

    workspace_floats = 0
    if hasattr(model, "workspace_storage_floats"):
        workspace_floats = int(model.workspace_storage_floats())

    return {
        "stored_parameters": stored,
        "trainable_parameters": trainable,
        "frozen_parameters": stored - trainable,
        "active_parameters_per_step": stored,
        "nonzero_parameters": nonzero,
        "parameter_bytes": param_bytes,
        "dtypes": sorted(dtypes),
        "buffer_elements": buffer_floats,
        "buffer_bytes": buffer_bytes,
        "persistent_memory_elements": persistent_mem_floats,
        "recurrent_workspace_floats": workspace_floats,
        "recurrent_workspace_bytes": workspace_floats * 4,
    }


def optimizer_state_bytes(optimizer: Optional[torch.optim.Optimizer]) -> int:
    if optimizer is None:
        return 0
    total = 0
    for state in optimizer.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total


@dataclass
class ResourceLedger:
    """Cumulative resource ledger across training, diagnostics, interventions, and verification."""

    experiment_id: str
    training_examples: int = 0
    gradient_updates: int = 0
    diagnostic_passes: int = 0
    diagnostic_updates: int = 0
    intervention_updates: int = 0
    failed_acquisition_updates: int = 0
    verification_passes: int = 0
    inference_token_steps: int = 0
    recurrent_deliberation_passes: int = 0
    wall_clock_sec: float = 0.0
    peak_memory_mb: float = 0.0
    model_stats: Dict[str, Any] = field(default_factory=dict)
    optimizer_bytes: int = 0
    notes: Dict[str, Any] = field(default_factory=dict)

    _t0: float = field(default=0.0, repr=False, compare=False)

    def start_timer(self) -> None:
        if not tracemalloc.is_tracing():
            tracemalloc.start()
        self._t0 = time.perf_counter()

    def stop_timer(self) -> None:
        if self._t0 > 0:
            self.wall_clock_sec += time.perf_counter() - self._t0
            self._t0 = 0.0
        if tracemalloc.is_tracing():
            _, peak = tracemalloc.get_traced_memory()
            self.peak_memory_mb = max(self.peak_memory_mb, peak / (1024 * 1024))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("_t0", None)
        d["total_all_updates"] = (
            self.gradient_updates
            + self.diagnostic_updates
            + self.intervention_updates
            + self.failed_acquisition_updates
        )
        return d


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    config: Dict[str, Any],
    lineage: Dict[str, Any],
    metrics: Dict[str, Any],
    ledger: ResourceLedger,
) -> str:
    """Save full reproducible checkpoint (weights, optimizer, RNG, config, lineage) + SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "rng_state": get_rng_state(),
        "config": config,
        "lineage": lineage,
        "metrics": metrics,
        "resource_ledger": ledger.to_dict(),
        "param_accounting": count_parameters(model),
    }
    torch.save(payload, path)
    digest = sha256_file(path)

    # Update SHA256SUMS.json in checkpoints directory
    sums_path = path.parent / "SHA256SUMS.json"
    sums: Dict[str, Any] = {}
    if sums_path.exists():
        sums = json.loads(sums_path.read_text(encoding="utf-8"))
    sums[path.name] = {
        "sha256": digest,
        "bytes": os.path.getsize(path),
        "lineage_step": lineage.get("step", 0),
        "parent": lineage.get("parent_checkpoint"),
        "stored_parameters": payload["param_accounting"]["stored_parameters"],
    }
    sums_path.write_text(json.dumps(sums, indent=2, sort_keys=True), encoding="utf-8")
    return digest
