"""Matched 25-update continuation and qualification after manual selection."""
import argparse
import time

import numpy as np
import torch

from geometry import design
from intervention import features, fingerprint, same_bytes
from model import Lineage, configure, panel
from run import ART, evaluate, save_json

ARMS = ("conditioned", "ordinary_readout", "joint_transport", "joint_conventional")


def save_outputs(name, data):
    tokens, targets, coordinates, output, logits = data
    np.savez_compressed(ART / f"{name}.npz", tokens=tokens.numpy(), targets=targets.numpy(),
                        coordinates=coordinates, output=output.numpy(), logits=logits.numpy())


def investigate():
    baseline = Lineage()
    baseline.restore(ART / "update025_derived.pt")
    _, frozen = evaluate(baseline.model, "dev")
    reports = {}
    first_stream = None
    for name in ARMS:
        wall, cpu = time.perf_counter(), time.process_time()
        run = Lineage()
        initial = "step025" if name == "joint_conventional" else "update025_derived"
        run.restore(ART / f"{initial}.pt")
        details = {"optimizer_examples": 4800, "calibration_forward_examples": 0,
                   "development_forward_examples": 760}
        readout_only = name in ("conditioned", "ordinary_readout")
        if readout_only:
            run.enable_remaining_transport()
            _, preedit = evaluate(run.model, "dev")
            details["zero_path_bitwise"] = same_bytes(preedit[-1], frozen[-1])
            assert details["zero_path_bitwise"]
            details["development_forward_examples"] += 760
        if name == "conditioned":
            tokens, _, _ = panel("train", 12, 28500)
            x, _, _ = features(run.model, tokens)
            a = design(x)
            gram = a.T @ a / len(a)
            regularized = gram + .002 * np.eye(a.shape[1])
            run.preconditioner = torch.from_numpy(np.linalg.solve(regularized, np.eye(len(gram)))).float()
            details["calibration_forward_examples"] = len(tokens)
            details["linear_solves"] = 1
            details["unregularized_spectrum"] = np.linalg.eigvalsh(gram).tolist()
        by_update = []
        for _ in range(25):
            entry = run.update_remaining_readout() if readout_only else run.update((0, 1))
            by_update.append(entry)
        batches = [entry["batch_sha256"] for entry in by_update]
        if first_stream is None:
            first_stream = batches
        assert first_stream == batches
        name = f"step050_{name}"
        run.save(ART / f"{name}.pt")
        metrics, data = evaluate(run.model, "dev")
        reports[name] = {"development": metrics, "updates": by_update,
                         "second_bitwise": same_bytes(data[-1][:, 1], frozen[-1][:, 1]),
                         "second_logit_linf": float((data[-1][:, 1] - frozen[-1][:, 1]).abs().max()),
                         "complete_state_sha256": fingerprint(run.snapshot()),
                         "parameters": sum(p.numel() for p in run.model.parameters()),
                         "preconditioner_float32": 0 if run.preconditioner is None
                             else run.preconditioner.numel(),
                         "resources": details, "wall_s": time.perf_counter()-wall,
                         "cpu_s": time.process_time()-cpu}
        save_outputs(f"{name}_dev", data)
        print(name, metrics, "second bitwise", reports[name]["second_bitwise"])
    save_json("step050_continuations", reports)


def qualify():
    # The update-50 disposition is recorded before this entry point is run.
    wall, cpu = time.perf_counter(), time.process_time()
    reports = {}
    names = ["step025", "update025_derived", "update025_terminal_ridge",
             "update025_transport_ridge", "update025_transport_label_matched",
             *[f"step050_{name}" for name in ARMS]]
    for name in names:
        run = Lineage()
        run.restore(ART / f"{name}.pt")
        reports[name] = {}
        for split in ("test", "ood"):
            scores, data = evaluate(run.model, split)
            save_outputs(f"{name}_{split}", data)
            reports[name][split] = scores
        print(name, reports[name])
    save_json("step050_sealed_qualification", {"checkpoints": reports,
              "forward_examples": len(names)*1760, "wall_s": time.perf_counter()-wall,
              "cpu_s": time.process_time()-cpu})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("investigate", "qualify"))
    args = parser.parse_args()
    configure()
    if args.operation == "investigate":
        investigate()
    else:
        qualify()
