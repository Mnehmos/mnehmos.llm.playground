"""Matched trajectory readouts continuing the update-125 provisional learner."""
import argparse
import json
import time

import numpy as np
import torch

from geometry import ridge
from intervention import fingerprint, generate_pairs, same_bytes
from model import BATCH, cells, configure, examples
from periodic import score, score_panel
from repair import RepairedPhase
from run import ART, save_json

MODES = ("retained", "lower_endpoint", "upper_mean", "lower_mean")
PARENT = ART / "step125_probe_prototype.pt"
PANELS = (("test", 150051), ("ood", 150052), ("width4", 150053))


def evidence(lower, upper, mode):
    if mode == "retained":
        return upper[:, 15], upper[:, -1]
    if mode == "lower_endpoint":
        return lower[:, 14], lower[:, -1]
    states = lower if mode == "lower_mean" else upper
    return states[:, 1:15].mean(1), states[:, 16:].mean(1)


class TracePhase(RepairedPhase):
    def __init__(self, transport, coefficients=None):
        original = np.load(ART / "step125_coordinate_coefficients.npy")
        super().__init__("probe_prototype", original)
        self.transport = transport
        parent = torch.load(PARENT, map_location="cpu", weights_only=False)
        self.restore_repair_state(parent)
        if coefficients is not None:
            with torch.no_grad():
                for layer, row in zip((self.width, self.count), coefficients):
                    layer.weight.copy_(torch.as_tensor(row[:-1]))
                    layer.bias.copy_(torch.as_tensor(row[-1:]))

    @torch.no_grad()
    def trace_state(self, tokens):
        model = self.base.model
        lower, upper = model.encode(tokens)
        prefix, terminal = upper[:, 15], upper[:, -1]
        first_window, second_window = evidence(lower, upper, self.transport)
        width = self.width(first_window).flatten()
        count = self.count(second_window).flatten()
        return prefix, terminal, width, count, model.forecasts(prefix, terminal)

    @torch.no_grad()
    def encode(self, tokens, query):
        prefix, terminal, width, count, forecasts = self.trace_state(tokens)
        return prefix, terminal, torch.where(query == 0, count, width-count), forecasts

    def snapshot(self):
        state = super().snapshot()
        state["trace_transport"] = self.transport
        return state

    def restore(self, path):
        if not hasattr(self, "transport"):
            super().restore(path)
            return
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["trace_transport"] != self.transport:
            raise ValueError("Restore the matching recurrent feature path")
        self.restore_repair_state(state)


@torch.no_grad()
def calibration(model):
    with np.load(ART / "update025_control_outputs.npz") as archive:
        tokens = torch.from_numpy(archive["168_0_fit_tokens"][:168])
        labels = archive["168_0_fit_coordinates"][:168]
    lower, upper = model.encode(tokens)
    coefficients = {}
    for arm in MODES[1:]:
        first, second = evidence(lower, upper, arm)
        coefficients[arm] = np.stack((ridge(first, labels[:, 0]), ridge(second, labels[:, 1])))
    np.savez(ART / "step150_coefficients.npz", **coefficients)
    return coefficients


def investigate():
    wall, cpu = time.perf_counter(), time.process_time()
    ref = TracePhase("retained")
    weights = calibration(ref.base.model)
    report = {}
    stream = None
    for arm in MODES:
        t0 = time.process_time()
        run = TracePhase(arm, weights.get(arm))
        frozen = fingerprint(run.base.model.state_dict())
        pre, _ = score(run, "dev", 150010)
        updates = [run.update() for _ in range(25)]
        hashes = [u["batch_sha256"] for u in updates]
        if stream is None:
            stream = hashes
        assert hashes == stream
        assert fingerprint(run.base.model.state_dict()) == frozen
        raw_outputs, panels = {}, {}
        for seed in (150010, 150011):
            panel, raw = score(run, "dev", seed)
            panels[str(seed)] = panel
            raw_outputs.update({f"{seed}_{k}": v for k, v in raw.items()})
        run.save(ART / f"step150_{arm}.pt")
        np.savez_compressed(ART / f"step150_{arm}_dev.npz", **raw_outputs)
        report[arm] = {"pre": pre, "post": panels, "updates": updates,
                       "cpu_s": time.process_time()-t0, "optimizer_examples": 25*BATCH,
                       "base_sha256": frozen}
        print(arm, [(p["count"]["accuracy"], p["remaining"]["accuracy"],
                     p["count"]["shift1_rotation"], p["remaining"]["shift1_rotation"])
                    for p in panels.values()], flush=True)
    save_json("step150_controls", {"arms": report, "calibration_forward_examples": 168,
        "historical_labels": 336, "readout_solves": 6,
        "cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-wall})


def packed_panel():
    coords = cells("test") * 32
    rng = np.random.default_rng(150054)
    tokens, targets, coordinates = examples(coords, rng)
    for i, (width, count) in enumerate(coords):
        for start, n in ((1, width), (16, count)):
            tokens[i, start:start+14] = 0
            offset = 14-n if i % 2 else 0
            tokens[i, start+offset:start+offset+n] = torch.from_numpy(rng.integers(2, 4, size=n))
    return tokens, targets, coordinates


@torch.no_grad()
def width_swap(run, relation):
    x, y, ya, yb, ca, cb = generate_pairs("test", relation, repeats=12, seed=150055)
    prefix, terminal, wa, count, forecast = run.trace_state(x)
    _, _, wb, _, _ = run.trace_state(y)
    query = torch.ones(len(x), dtype=torch.long)
    base = (prefix, terminal, wa-count, forecast)
    intervened = (prefix, terminal, wb-count, forecast)
    assert same_bytes(run.base.model.logits(base[3]), run.base.model.logits(intervened[3]))
    orig = run.predict(base, query).argmax(1)
    new = run.predict(intervened, query).argmax(1)
    width_change = torch.from_numpy(cb[:, 0]-ca[:, 0])
    assert (width_change != 0).all()
    effect = (new-orig) % 3
    eligible = width_change % 3 != 0
    # A prefix-only swap targets the width contrast even for same-remaining donors.
    result = {"pairs": len(x), "nonzero_modular_effect_pairs": int(eligible.sum()),
              "forecast_bitwise": True,
              "width_delta_mae": float((wb-wa-width_change).abs().mean()),
              "phase_delta_accuracy": float((effect == width_change%3).float().mean()),
              "nonzero_phase_delta_accuracy": float(
                  (effect[eligible] == width_change[eligible]%3).float().mean())}
    return result, {"recipient_tokens": x.numpy(), "donor_tokens": y.numpy(),
                    "recipient_target": ya.numpy(), "donor_target": yb.numpy(),
                    "width_delta": width_change.numpy(), "inferred_width_delta": (wb-wa).numpy(),
                    "original": orig.numpy(), "patched": new.numpy()}


def challenge(winner):
    wall, cpu = time.perf_counter(), time.process_time()
    report = {}
    forecasts = {}
    reference = TracePhase("retained")
    for split, seed in PANELS:
        _, data = score(reference, split, seed)
        forecasts[split] = str(data["forecast_logits_sha256"])
    packed = packed_panel()
    _, data = score_panel(reference, *packed)
    forecasts["packed"] = str(data["forecast_logits_sha256"])
    for arm in MODES:
        run = TracePhase(arm)
        run.restore(ART / f"step150_{arm}.pt")
        report[arm] = {}
        for split, seed in (*PANELS, ("packed", None)):
            result, raw = score_panel(run, *packed) if split == "packed" else score(run, split, seed)
            assert str(raw["forecast_logits_sha256"]) == forecasts[split]
            report[arm][split] = result
            np.savez_compressed(ART / f"step150_{arm}_{split}.npz", **raw)
        print(arm, {k: tuple(round(v[c]["accuracy"], 4) for c in ("count", "remaining"))
                    for k, v in report[arm].items()}, flush=True)
    run = TracePhase(winner)
    run.restore(ART / f"step150_{winner}.pt")
    causal, arrays = {}, {}
    for relation in ("same_count", "same_remaining"):
        causal[relation], raw = width_swap(run, relation)
        arrays.update({f"{relation}_{k}": v for k, v in raw.items()})
    np.savez_compressed(ART / "step150_width_swap.npz", **arrays)
    n = sum(p["full_forward_examples"] for p in report[winner].values())
    save_json("step150_sealed", {"selected": winner, "arms": report, "paired_swap": causal,
        "panel_forward_examples": (len(MODES)+1)*n,
        "panel_classifier_rows": (len(MODES)+1)*4*n,
        "swap_forward_examples": 2*sum(v["pairs"] for v in causal.values()),
        "swap_classifier_rows": 2*sum(v["pairs"] for v in causal.values()),
        "forecast_sha256": forecasts, "cpu_s": time.process_time()-cpu,
        "wall_s": time.perf_counter()-wall})
    print(json.dumps(causal, sort_keys=True))


def rollback(arm):
    start = time.process_time()
    run = TracePhase(arm)
    path = ART / f"step150_{arm}.pt"
    run.restore(path)
    parent = fingerprint(run.snapshot())
    update = run.update()
    expected = fingerprint(run.snapshot())
    with torch.no_grad():
        run.width.weight.add_(1)
        run.adapter.weight.mul_(0)
    run.optimizer.param_groups[-1]["lr"] *= 3
    run.update()
    run.restore(path)
    restored = fingerprint(run.snapshot())
    assert restored == parent and update == run.update()
    actual = fingerprint(run.snapshot())
    assert actual == expected
    save_json("step150_rollback", {"parent": parent, "restored": restored,
        "continuation": expected, "replayed": actual, "optimizer_examples": 3*BATCH,
        "cpu_s": time.process_time()-start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("investigate", "challenge", "rollback"))
    parser.add_argument("--arm", choices=MODES)
    args = parser.parse_args()
    configure()
    if args.command == "investigate":
        investigate()
    elif args.arm is None:
        parser.error("Pass the recorded development selection as --arm")
    elif args.command == "challenge":
        challenge(args.arm)
    else:
        rollback(args.arm)
