"""Explicit entry points for initialization, stopped sprints and evaluation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import Lineage, cells, configure, panel

ART = Path(__file__).parent / "artifacts"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def save_json(name, data):
    (ART / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def metric(output, target, logits):
    err = (output - target).abs()
    return {
        "mae": err.mean(0).tolist(),
        "exact": (logits.argmax(-1) + 1 == target + torch.tensor([1, 0])).float().mean(0).tolist(),
        "nll": (-logits.log_softmax(-1).gather(
            -1, (target + torch.tensor([0, -1]))[..., None]).mean(0)).flatten().tolist()
    }


@torch.no_grad()
def evaluate(model, split, repeats=40, seed=None):
    seed = {"train": 9300, "dev": 9301, "test": 9302, "ood": 9303}[split] if seed is None else seed
    tokens, targets, coords = panel(split, repeats, seed)
    output = model(tokens)
    logits = model.logits(output)
    return metric(output, targets, logits), (tokens, targets, coords, output, logits)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sprint = sub.add_parser("sprint")
    sprint.add_argument("parent")
    sprint.add_argument("name")
    sprint.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    configure()
    ART.mkdir(exist_ok=True)
    run = Lineage()
    if args.command == "init":
        if (ART / "step000.pt").exists():
            raise FileExistsError("Canonical initialization already exists")
        groups = {split: set(cells(split)) for split in ("train", "dev", "test", "ood")}
        assert all(not a & b for i, a in enumerate(groups.values())
                   for j, b in enumerate(groups.values()) if i < j)
        run.save(ART / "step000.pt")
        # Hash-only partition audit. Qualification inputs are not evaluated here.
        hashes = {}
        streams = set()
        for split, group in groups.items():
            tokens, _, _ = panel(split, 40, 9300 + len(hashes))
            hashes[split] = {"cells": len(group), "coordinate_sha256": digest(sorted(group)),
                             "stream_sha256": digest(tokens.numpy())}
            instance_set = {tuple(row) for row in tokens.tolist()}
            assert streams.isdisjoint(instance_set)
            streams.update(instance_set)
        dev, _ = evaluate(run.model, "dev")
        result = {"parameters": sum(p.numel() for p in run.model.parameters()),
                  "parameter_tensors": {name: list(p.shape) for name, p in run.model.named_parameters()},
                  "buffers": {name: list(b.shape) for name, b in run.model.named_buffers()},
                  "torch": torch.__version__, "splits": hashes, "development": dev}
        save_json("step000", result)
    else:
        if (ART / f"{args.name}.pt").exists():
            raise FileExistsError(f"Checkpoint {args.name} already exists")
        run.restore(ART / (args.parent + ".pt"))
        wall, cpu = time.perf_counter(), time.process_time()
        records = [run.update((0, 1) if args.joint else (0,)) for _ in range(25)]
        run.save(ART / f"{args.name}.pt")
        dev, (tokens, targets, coords, output, logits) = evaluate(run.model, "dev")
        np.savez_compressed(ART / f"{args.name}_dev.npz", tokens=tokens.numpy(),
                            coordinates=coords, target=targets.numpy(), output=output.numpy(),
                            logits=logits.numpy())
        result = {"updates": records, "development": dev, "wall_s": time.perf_counter() - wall,
                  "cpu_s": time.process_time() - cpu, "optimizer_examples": 25 * 192,
                  "dev_forward_examples": len(tokens)}
        save_json(args.name, result)
    print(json.dumps({key: val for key, val in result.items() if key != "updates"}, indent=2))


if __name__ == "__main__":
    main()
