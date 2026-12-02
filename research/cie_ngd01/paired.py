"""Same-remaining contrast learning and matched association controls."""
import argparse
import time

import numpy as np
import torch

from continuation import save_outputs
from intervention import fingerprint, generate_pairs, same_bytes
from model import Lineage, configure, examples
from run import ART, evaluate, metric, save_json

ARMS = ("genuine", "plain", "shuffled")


def paired_batch(run):
    a = run.train_cells[run.sampler.integers(len(run.train_cells), size=96)]
    b = []
    for width, count in a:
        same_remaining = (run.train_cells[:, 0] - run.train_cells[:, 1] == width-count)
        options = run.train_cells[same_remaining & (run.train_cells[:, 0] != width)]
        b.append(options[run.sampler.integers(len(options))] if len(options) else (width, count))
    tokens, targets, coordinates = examples(np.concatenate((a, b), axis=0), run.sampler)
    assert torch.equal(targets[:96, 0], targets[96:, 0])
    return tokens, targets, coordinates


@torch.no_grad()
def contrast(model, split, seed=None):
    x, y, a, b, ca, cb = generate_pairs(split, "same_remaining", seed=seed)
    start = model(x)
    end = model(y)
    delta = end - start
    predicted = model.logits(torch.cat((start, end)))
    truth = (b - a).float()
    result = {"paired_rows": len(x), "first_swap_mae": float(delta[:, 0].abs().mean()),
              "second_direction": float((delta[:, 1] * truth[:, 1] > 0).float().mean()),
              "second_effect_mae": float((delta[:, 1] - truth[:, 1]).abs().mean())}
    data = {"left": x.numpy(), "right": y.numpy(), "left_coords": ca, "right_coords": cb,
            "delta": delta.numpy(), "expected_delta": truth.numpy(),
            "logits": predicted.numpy()}
    return result, data


def investigate():
    parent = Lineage()
    parent.restore(ART / "step050_conditioned.pt")
    dev, data = evaluate(parent.model, "dev")
    causal, _ = contrast(parent.model, "dev")
    report = {"frozen": {"dev": dev, "causal": causal, "forward_examples": 760+2*944}}
    expected = None
    raw = {}
    for arm in ARMS:
        wall, cpu = time.perf_counter(), time.process_time()
        run = Lineage()
        run.restore(ART / "step050_conditioned.pt")
        updates = []
        for i in range(25):
            tokens, labels, coords = paired_batch(run)
            associated = torch.arange(96) if arm == "genuine" else None
            if arm == "shuffled":
                associated = torch.randperm(96, generator=torch.Generator().manual_seed(434+i))
            entry = run.revise_remaining(tokens, labels, associated)
            entry["different_width_pairs"] = int((coords[:96, 0] != coords[96:, 0]).sum())
            updates.append(entry)
        stream = [u["batch_sha256"] for u in updates]
        if expected is None:
            expected = stream
        assert stream == expected
        name = f"step075_{arm}"
        run.save(ART / f"{name}.pt")
        m, dev_out = evaluate(run.model, "dev")
        c, intervention = contrast(run.model, "dev")
        assert same_bytes(dev_out[-1][:, 1], data[-1][:, 1])
        save_outputs(f"{name}_dev", dev_out)
        raw[f"{arm}_delta"] = intervention["delta"]
        if arm == "genuine":
            for key, v in intervention.items():
                if key not in ("delta", "logits"):
                    raw[key] = v
        report[arm] = {"dev": m, "causal": c, "updates": updates, "second_bitwise": True,
                       "snapshot_sha256": fingerprint(run.snapshot()), "forward_examples": 760+2*944,
                       "optimizer_examples": 4800, "wall_s": time.perf_counter()-wall,
                       "cpu_s": time.process_time()-cpu}
        print(arm, m, c)
    np.savez_compressed(ART / "step075_paired_dev.npz", **raw)
    save_json("step075_controls", report)
    print("parent", report["frozen"])


@torch.no_grad()
def challenge(name):
    wall, cpu = time.perf_counter(), time.process_time()
    run = Lineage()
    run.restore(ART / f"step075_{name}.pt")
    parent = Lineage()
    parent.restore(ART / "step050_conditioned.pt")
    held, data = evaluate(run.model, "test", seed=97600)
    _, frozen = evaluate(parent.model, "test", seed=97600)
    assert same_bytes(data[-1][:, 1], frozen[-1][:, 1])
    c, raw = contrast(run.model, "test", 97601)
    save_outputs("step075_fresh_predictions", data)
    np.savez_compressed(ART / "step075_fresh_pairs.npz", **raw)
    tokens, target, coords = examples([(4, c) for c in range(5)] * 80,
                                      np.random.default_rng(97602))
    output = run.model(tokens)
    logits = run.model.logits(output)
    new_width = metric(output, target, logits)
    save_outputs("step075_width4", (tokens, target, coords, output, logits))
    ood, ood_data = evaluate(run.model, "ood")
    save_outputs("step075_width13_14", ood_data)
    counts = {"held_prediction": held, "held_contrast": c, "novel_width4": new_width,
              "width13_14": ood, "selected": name, "second_bitwise": True, "forward_examples": 4136,
              "wall_s": time.perf_counter()-wall, "cpu_s": time.process_time()-cpu}
    save_json("step075_challenge", counts)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("investigate", "challenge"))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    configure()
    if args.operation == "investigate":
        investigate()
    else:
        if args.arm is None:
            parser.error("Pass the recorded selection as --arm")
        challenge(args.arm)
