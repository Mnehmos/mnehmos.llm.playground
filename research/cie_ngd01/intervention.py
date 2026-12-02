"""Readout transplant arms with matched histories, causal swaps and state replay."""
import argparse
import hashlib
import itertools
import time

import numpy as np
import torch

from geometry import design, ridge
from model import Lineage, SCALE, cells, configure, examples, panel
from run import ART, evaluate, metric, save_json


def features(model, tokens):
    trace = model.encode(tokens)[1]
    prefix, terminal = trace[:, 15], trace[:, -1]
    return np.column_stack((prefix.detach().numpy(), terminal.detach().numpy())), prefix, terminal


def original_readout(model):
    return np.r_[np.zeros(32), model.second.weight.detach().numpy()[0] * SCALE,
                 float(model.second.bias.detach()[0] * SCALE)]


def derived(x, coordinates):
    width = ridge(x[:, :32], coordinates[:, 0])
    count = ridge(x[:, 32:], coordinates[:, 1])
    return np.r_[2*width[:-1], -count[:-1], 2*width[-1]-count[-1]+2]


def conventional(x, target, initial):
    a = torch.from_numpy(design(x)).float()
    y = torch.from_numpy(np.asarray(target)).float() / SCALE
    p = torch.nn.Parameter(torch.tensor(initial / SCALE, dtype=torch.float32))
    opt = torch.optim.AdamW([p], lr=.006, foreach=False)
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        (a @ p - y).square().mean().backward()
        opt.step()
    return p.detach().numpy() * SCALE


def install(run, coefficients, use_bridge=True):
    if use_bridge:
        run.enable_transport()
    with torch.no_grad():
        if use_bridge:
            run.model.bridge.weight.copy_(torch.from_numpy(coefficients[:32]) / SCALE)
        run.model.second.weight.copy_(torch.from_numpy(coefficients[32:-1]) / SCALE)
        run.model.second.bias.copy_(torch.from_numpy(coefficients[-1:]) / SCALE)
    for p in run.model.second.parameters():
        run.optimizer.state.pop(p, None)


def same_bytes(a, b):
    return a.detach().numpy().tobytes() == b.detach().numpy().tobytes()


@torch.no_grad()
def arms(run):
    wall, cpu = time.perf_counter(), time.process_time()
    dev_tokens, dev_target, coords = panel("dev", 40, 9301)
    dev, pre, end = features(run.model, dev_tokens)
    incumbent = run.model.read(end)
    before_logits = run.model.logits(incumbent)
    base = original_readout(run.model)
    rows, raw, recipes = {}, {}, {}
    totals = {"fit_forward_examples": 0, "dev_recurrent_forward_examples": len(dev),
              "dev_prediction_rows": 0, "linear_solves": 0, "readout_optimizer_updates": 0,
              "readout_optimizer_example_updates": 0, "scalar_fit_labels": 0}
    train = cells("train")
    for n, replicate in itertools.product((14, 42, 168), range(4)):
        key = f"{n}_{replicate}"
        rng = np.random.default_rng(13100 + n * 11 + replicate)
        state = [train[i] for i in rng.integers(len(train), size=n*2)]
        tokens, targets, coordinates = examples(state, rng)
        x, _, _ = features(run.model, tokens)
        raw[f"{key}_fit_tokens"] = tokens.numpy()
        raw[f"{key}_fit_targets"] = targets.numpy()
        raw[f"{key}_fit_coordinates"] = coordinates
        totals["fit_forward_examples"] += len(x)
        x0, y0 = x[:n], targets[:n, 1].numpy()
        constructed = derived(x0, coordinates[:n])
        # Allow local autograd only for the conventional cached-readout control.
        with torch.enable_grad():
            trained = np.r_[np.zeros(32), conventional(x0[:, 32:], y0, base[32:])]
            trained_bridge = conventional(x0, y0, base)
        direct = {
            "parent": base,
            "terminal_gradient": trained,
            "transport_gradient": trained_bridge,
            "terminal_ridge": np.r_[np.zeros(32), ridge(x0[:, 32:], y0)],
            "transport_ridge": ridge(x0, y0),
            "transport_label_matched": ridge(x, targets[:, 1].numpy()),
            "derived": constructed,
        }
        for i in range(5):
            direction = rng.normal(size=len(base))
            direct[f"random_{i}"] = base + direction * (
                np.linalg.norm(constructed - base) / np.linalg.norm(direction))
        totals["linear_solves"] += 5
        totals["readout_optimizer_updates"] += 50
        totals["readout_optimizer_example_updates"] += 50 * n
        totals["scalar_fit_labels"] += 8*n
        for label, weight in direct.items():
            trial = f"{key}_{label}"
            raw[trial] = (design(dev) @ weight).astype("float32")
            recipes[trial] = weight
            pred = torch.column_stack((incumbent[:, 0], torch.from_numpy(raw[trial])))
            rows[trial] = metric(pred, dev_target, run.model.logits(pred))
            totals["dev_prediction_rows"] += len(dev)
    raw.update({"dev_tokens": dev_tokens.numpy(), "dev_coordinates": coords,
                "dev_targets": dev_target.numpy(), "dev_incumbent": incumbent[:, 0].numpy()})
    np.savez_compressed(ART / "update025_control_outputs.npz", **raw)
    np.savez_compressed(ART / "update025_control_coefficients.npz", **recipes)
    summary = {s: {arm: float(np.mean([rows[f"{s}_{i}_{arm}"]["mae"][1] for i in range(4)]))
                   for arm in direct} for s in (14, 42, 168)}
    save_json("update025_controls", {"trials": rows, "mean_mae": summary, "resources": totals,
                                   "wall_s": time.perf_counter()-wall,
                                   "cpu_s": time.process_time()-cpu})
    print(summary)

    for variant in ("derived", "transport_ridge", "terminal_ridge", "transport_label_matched"):
        candidate = Lineage()
        candidate.restore(ART / "step025.pt")
        install(candidate, recipes[f"168_0_{variant}"], variant != "terminal_ridge")
        outcomes, data = evaluate(candidate.model, "dev")
        assert same_bytes(before_logits[:, 0], data[-1][:, 0])
        candidate.save(ART / f"update025_{variant}.pt")
        print(variant, outcomes)


def generate_pairs(split, kind, repeats=16, seed=None):
    pairs = [(a, b) for a, b in itertools.combinations(cells(split), 2)
             if (a[0] - a[1] == b[0] - b[1] if kind == "same_remaining" else a[1] == b[1])]
    rng = np.random.default_rng({"dev": 7620, "test": 7621, "ood": 7622}[split]
                                if seed is None else seed)
    left, right = zip(*(pairs * repeats))
    # Same-count comparisons share the exact suffix. In each comparison the
    # narrower prefix is a subset of the wider prefix's matched nuisance pattern.
    x, ya, ca = examples(left, rng)
    y, yb, cb = examples(right, rng)
    for i, ((wa, na), (wb, nb)) in enumerate(zip(left, right)):
        slots = rng.permutation(14)
        kinds = rng.integers(2, 4, size=14)
        for array, width, count in ((x, wa, na), (y, wb, nb)):
            array[i, 1:15] = 0
            array[i, 1+slots[:width]] = torch.from_numpy(kinds[:width])
        slots = rng.permutation(14)
        kinds = rng.integers(2, 4, size=14)
        for array, count in ((x, na), (y, nb)):
            array[i, 16:30] = 0
            array[i, 16+slots[:count]] = torch.from_numpy(kinds[:count])
    return x, y, ya, yb, ca, cb


@torch.no_grad()
def causal(run, name, split="dev"):
    wall, cpu = time.perf_counter(), time.process_time()
    report, raw = {}, {}
    m = run.model
    for kind in ("same_remaining", "same_count"):
        # Same-count dev/qualification within r-fold requires counts aligned
        # and widths separated by five, so use all registered pairs.
        x, y, ya, yb, ca, cb = generate_pairs(split, kind)
        lower_x, upper_x = m.encode(x)
        lower_y, upper_y = m.encode(y)
        baseline = m.forecasts(upper_x[:, 15], upper_x[:, -1])
        donor = m.forecasts(upper_y[:, 15], upper_y[:, -1])
        isolated = m.forecasts(upper_y[:, 15], upper_x[:, -1])
        lower_suffix, _ = m.lower(m.embedding(x[:, 16:]), lower_y[:, 15][None].contiguous())
        upper_suffix, _ = m.upper(lower_suffix, upper_y[:, 15][None].contiguous())
        recurrence = m.forecasts(upper_y[:, 15], upper_suffix[:, -1])
        # Norm-matched perturbation, with one independently seeded isotropic direction per row.
        rng = torch.Generator().manual_seed(2535)
        noise = torch.randn(upper_x[:, 15].shape, generator=rng)
        noise *= (upper_x[:, 15] - upper_y[:, 15]).norm(dim=1, keepdim=True) / noise.norm(
            dim=1, keepdim=True)
        random_prefix = m.forecasts(upper_x[:, 15]+noise, upper_x[:, -1])
        target = (yb - ya).float()
        width = torch.from_numpy(cb[:, 0] - ca[:, 0]).float()
        rows = {}
        for tag, changed in (("natural_pair", donor), ("prefix_only", isolated),
                             ("suffix_replay", recurrence), ("random_prefix", random_prefix)):
            delta = changed - baseline
            expected_first = width if m.remaining_bridge is not None else torch.zeros_like(width)
            expected = (torch.column_stack((expected_first, 2 * width))
                        if tag in ("prefix_only", "random_prefix") else target)
            if tag == "suffix_replay":
                expected = torch.column_stack((width, 2*width))
            rows[tag] = {"mean_abs_delta": delta.abs().mean(0).tolist(),
                         "expected_delta_mae": (delta - expected).abs().mean(0).tolist(),
                         "second_direction": float((delta[:, 1] * expected[:, 1] > 0).float().mean())}
            raw[f"{kind}_{tag}"] = delta.numpy()
        report[kind] = {"pairs": len(x), "arms": rows}
        for tag, a in (("x", x), ("y", y), ("ya", ya), ("yb", yb), ("ca", ca), ("cb", cb)):
            raw[f"{kind}_{tag}"] = np.asarray(a)
    save_json(f"{name}_causal_{split}", {"tests": report,
        "resources": {"full_recurrence_examples": sum(v["pairs"]*2 for v in report.values()),
                      "suffix_only_examples": sum(v["pairs"] for v in report.values()),
                      "readout_examples": sum(v["pairs"]*5 for v in report.values())},
        "wall_s": time.perf_counter()-wall, "cpu_s": time.process_time()-cpu})
    np.savez_compressed(ART / f"{name}_causal_{split}.npz", **raw)
    print(report)


def fingerprint(state):
    """Stable content digest of all saved values, including the three global RNGs."""
    h = hashlib.sha256()

    def field(x):
        h.update(type(x).__name__.encode() + b":")
        if isinstance(x, torch.Tensor):
            h.update(repr((x.shape, x.dtype)).encode() + x.numpy().tobytes())
        elif isinstance(x, np.ndarray):
            h.update(repr((x.shape, x.dtype)).encode() + x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                field(k)
                field(x[k])
        elif isinstance(x, (list, tuple)):
            for child in x:
                field(child)
        else:
            h.update(repr(x).encode())
        h.update(b"\x00")

    field(state)
    return h.hexdigest()


def rollback(run, name):
    wall, cpu = time.perf_counter(), time.process_time()
    parent = ART / f"{name}.pt"
    before = fingerprint(run.snapshot())
    readout_only = run.model.remaining_bridge is not None
    def advance():
        return run.update_remaining_readout() if readout_only else run.update((0, 1))

    advance()
    control = fingerprint(run.snapshot())
    run.restore(parent)
    assert before == fingerprint(run.snapshot())
    if run.model.bridge is None:
        run.enable_transport()
    with torch.no_grad():
        run.model.embedding.weight.fill_(42)
        run.model.horizons.zero_()
        if readout_only:
            run.preconditioner.mul_(2)
            run.revision_optimizer.param_groups[0]["lr"] *= 3
    advance()
    torch.rand(11)
    np.random.random(9)
    import random
    random.random()
    run.restore(parent)
    restored = fingerprint(run.snapshot())
    assert restored == before
    advance()
    replay = fingerprint(run.snapshot())
    assert replay == control
    result = {"parent": before, "restored": restored, "control_next_update": control,
              "replay_next_update": replay, "optimizer_updates": 3, "optimizer_examples": 576,
              "wall_s": time.perf_counter()-wall, "cpu_s": time.process_time()-cpu}
    save_json(f"{name}_rollback", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("arms", "causal", "rollback"))
    parser.add_argument("name", default="step025", nargs="?")
    parser.add_argument("--split", default="dev")
    args = parser.parse_args()
    configure()
    run = Lineage()
    run.restore(ART / f"{args.name}.pt")
    if args.operation == "arms":
        arms(run)
    elif args.operation == "causal":
        causal(run, args.name, args.split)
    else:
        rollback(run, args.name)
