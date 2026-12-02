"""Held-cell geometry and intervention instruments."""
import argparse
import time

import numpy as np
import torch

from model import Lineage, configure, panel
from run import ART, save_json

TIMES = {"prefix": 15, "terminal": 29}


def design(x):
    return np.column_stack((x, np.ones(len(x))))


def ridge(x, y, strength=0.001):
    x = design(x)
    penalty = np.eye(x.shape[1]) * strength
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def columns(coords):
    width, count = coords.T
    return np.column_stack((width, count, width - count, 2*width - count + 2))


def target_errors(x, y, new_x, new_y):
    weights = ridge(x, y)
    linear_mae = np.abs(design(new_x) @ weights - new_y).mean(0)
    random_features = np.random.default_rng(192).normal(size=(x.shape[1], 64))
    # A single fixed nonlinear probe family, with the same fitting partition.
    center = x.mean(0)
    scale = np.maximum(x.std(0), 0.04)
    nonlin = lambda a: np.column_stack((a, np.tanh(((a - center) / scale) @ random_features / 4)))
    nonlinear_mae = np.abs(design(nonlin(new_x)) @ ridge(nonlin(x), y, .5) - new_y).mean(0)
    return {"linear_mae": linear_mae.tolist(), "nonlinear_mae": nonlinear_mae.tolist()}


def conditional_ratio(centroids, group):
    overall = centroids.mean(0)
    total = np.linalg.norm(centroids - overall)**2
    between = sum(len(part) * np.linalg.norm(part.mean(0) - overall)**2
                  for key in np.unique(group) if len(part := centroids[group == key]))
    return float(between / total)


@torch.no_grad()
def analyze(run, name):
    wall, cpu = time.perf_counter(), time.process_time()
    train_x, _, train_coords = panel("train", 20, 9680)
    dev_x, _, dev_coords = panel("dev", 20, 9681)
    train_traces = run.model.encode(train_x)
    dev_traces = run.model.encode(dev_x)
    report = {}
    arrays = {"train_coords": train_coords, "dev_coords": dev_coords}
    y = columns(train_coords)
    dev_y = columns(dev_coords)
    for layer, (train_trace, dev_trace) in enumerate(zip(train_traces, dev_traces), 1):
        for location, index in TIMES.items():
            x = train_trace[:, index].double().numpy()
            dev_x = dev_trace[:, index].double().numpy()
            rows = np.unique(dev_coords, axis=0)
            centroids = np.stack([dev_x[(dev_coords == row).all(1)].mean(0) for row in rows])
            target = columns(rows)
            _, singular, right = np.linalg.svd(centroids-centroids.mean(0), full_matrices=False)
            power = singular**2
            prop = power / power.sum()
            state = target_errors(x, y, dev_x, dev_y)
            key = f"{layer}_{location}"
            state.update({"singular_values": singular.tolist(),
                          "pc_variance": prop[:6].tolist(),
                          "effective_rank": float(np.exp(-np.dot(prop, np.log(prop + 1e-30)))),
                          "conditional_between_variance": [
                              conditional_ratio(centroids, col) for col in target.T]})
            report[key] = state
            arrays[f"{key}_centroids"] = centroids
            arrays[f"{key}_top_subspace"] = right[:3]
            arrays[f"{key}_train_states"] = x
            arrays[f"{key}_dev_states"] = dev_x
    angles = {}
    for layer in (1, 2):
        prefix = arrays[f"{layer}_prefix_top_subspace"]
        terminal = arrays[f"{layer}_terminal_top_subspace"]
        cosines = np.linalg.svd(prefix @ terminal.T, compute_uv=False).clip(0, 1)
        angles[str(layer)] = np.degrees(np.arccos(cosines)).tolist()
    np.savez_compressed(ART / f"{name}_geometry.npz", **arrays)
    save_json(f"{name}_geometry", {"axes": ["width", "count", "remaining", "second_break"],
                                   "locations": report, "principal_angles_deg": angles,
                                   "layer_forward_examples": len(train_x) + len(dev_coords),
                                   "wall_s": time.perf_counter()-wall,
                                   "cpu_s": time.process_time()-cpu})
    for key, entry in report.items():
        print(key, "linear", np.round(entry["linear_mae"], 3),
              "nonlinear", np.round(entry["nonlinear_mae"], 3),
              "leading PC", round(entry["pc_variance"][0], 3))
    print("principal angles", angles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    configure()
    lineage = Lineage()
    lineage.restore(ART / f"{args.checkpoint}.pt")
    analyze(lineage, args.checkpoint)
