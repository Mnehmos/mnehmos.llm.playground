"""Matched readout and coordinate repairs for a contextual phase learner."""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn

from geometry import ridge
from intervention import features, fingerprint
from periodic import PeriodicExperiment, score
from run import ART, save_json
from model import configure

ARMS = ("probe_prototype", "probe_random", "forecast_prototype", "probe_zero")


class RepairedPhase(PeriodicExperiment):
    def __init__(self, arm, coordinates):
        super().__init__("period_three")
        self.restore(ART / "step100_period_three.pt")
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            self.width = nn.Linear(32, 1).requires_grad_(False)
            self.count = nn.Linear(32, 1).requires_grad_(False)
            self.adapter = nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            for path, v in ((self.width, coordinates[0]), (self.count, coordinates[1])):
                path.weight.copy_(torch.as_tensor(v[:-1]))
                path.bias.copy_(torch.as_tensor(v[-1:]))
            angles = torch.arange(3) * (2 * math.pi / 3)
            prototypes = 4 * torch.column_stack((angles.cos(), angles.sin()))
            if arm == "probe_random":
                prototypes = torch.randn((3, 2), generator=torch.Generator().manual_seed(5125))
                prototypes *= 4 / prototypes.norm(dim=1, keepdim=True)
            if arm == "probe_zero":
                prototypes.zero_()
            self.adapter.weight.copy_(prototypes)
        self.optimizer.add_param_group({"params": self.adapter.parameters()})

    @torch.no_grad()
    def encode(self, tokens, query):
        prefix, terminal, from_forecast, forecasts = super().encode(tokens, query)
        if self.arm == "forecast_prototype":
            return prefix, terminal, from_forecast, forecasts
        count = self.count(terminal).flatten()
        width = self.width(prefix).flatten()
        return prefix, terminal, torch.where(query == 0, count, width-count), forecasts

    def predict(self, state, query, shift=0):
        angle = (state[2] + shift) * (2 * math.pi / 3)
        features = torch.column_stack((angle.cos(), angle.sin()))
        return self.adapter(features) + .25 * super().predict(state, query, shift)

    def snapshot(self):
        state = super().snapshot()
        state["repair"] = {"arm": self.arm, "width": self.width.state_dict(),
                           "count": self.count.state_dict(), "adapter": self.adapter.state_dict()}
        return state

    def restore(self, path):
        if not hasattr(self, "arm"):
            super().restore(path)
            return
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.restore_repair_state(state)

    def restore_repair_state(self, state):
        repair = state["repair"]
        assert repair["arm"] == self.arm
        self.base.restore_state(state["base"])
        self.readout.load_state_dict(state["extension"])
        self.readout.train(state["train_mode"])
        self.width.load_state_dict(repair["width"])
        self.count.load_state_dict(repair["count"])
        self.adapter.load_state_dict(repair["adapter"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def fit_coordinates():
    collector = PeriodicExperiment("period_three")
    old = np.load(ART / "update025_control_outputs.npz")
    n = 168
    tokens = torch.from_numpy(old["168_0_fit_tokens"][:n])
    coords = old["168_0_fit_coordinates"][:n]
    x, _, _ = features(collector.base.model, tokens)
    return np.stack((ridge(x[:, :32], coords[:, 0]), ridge(x[:, 32:], coords[:, 1])))


def investigate():
    wall, cpu = time.perf_counter(), time.process_time()
    coords = fit_coordinates()
    np.save(ART / "step125_coordinate_coefficients.npy", coords)
    report = {}
    stream, forecast = None, None
    for arm in ARMS:
        arm_wall, arm_cpu = time.perf_counter(), time.process_time()
        run = RepairedPhase(arm, coords)
        buffer = fingerprint(run.base.model.state_dict())
        pre, _ = score(run, "dev")
        updates = [run.update() for _ in range(25)]
        hashes = [u["batch_sha256"] for u in updates]
        if stream is None:
            stream = hashes
        assert stream == hashes
        assert fingerprint(run.base.model.state_dict()) == buffer
        post, outputs = score(run, "dev")
        h = str(outputs["forecast_logits_sha256"])
        if forecast is None:
            forecast = h
        assert forecast == h
        run.save(ART / f"step125_{arm}.pt")
        np.savez_compressed(ART / f"step125_{arm}_dev.npz", **outputs)
        report[arm] = {"pre": pre, "post": post, "updates": updates, "optimizer_examples": 4800,
                       "forecast_sha256": h, "base_sha256": buffer,
                       "cpu_s": time.process_time()-arm_cpu, "wall_s": time.perf_counter()-arm_wall}
        print(arm, post)
    save_json("step125_controls", {"arms": report, "calibration_forward_examples": 168,
        "scalar_coordinate_fit_labels": 336, "linear_solves": 2,
        "total_cpu_s": time.process_time()-cpu, "total_wall_s": time.perf_counter()-wall})


def challenge():
    wall, cpu = time.perf_counter(), time.process_time()
    coords = np.load(ART / "step125_coordinate_coefficients.npy")
    report = {}
    prior = PeriodicExperiment("period_three")
    forecast = {split: str(score(prior, split, seed)[1]["forecast_logits_sha256"])
                for split, seed in (("test", 102051), ("ood", 102052), ("width4", 102053))}
    for arm in ARMS:
        run = RepairedPhase(arm, coords)
        run.restore(ART / f"step125_{arm}.pt")
        report[arm] = {}
        for split, seed in (("test", 102051), ("ood", 102052), ("width4", 102053)):
            metrics, raw = score(run, split, seed)
            assert str(raw["forecast_logits_sha256"]) == forecast[split]
            report[arm][split] = metrics
            np.savez_compressed(ART / f"step125_{arm}_{split}.npz", **raw)
        print(arm, report[arm])
    save_json("step125_sealed", {"arms": report, "bitwise_incumbents": True,
        "recurrent_forward_examples": 5*3580, "classifier_prediction_rows": 5*14320,
        "cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-wall})


def rollback():
    wall, cpu = time.perf_counter(), time.process_time()
    mode = "probe_prototype"
    coords = np.load(ART / "step125_coordinate_coefficients.npy")
    run = RepairedPhase(mode, coords)
    path = ART / f"step125_{mode}.pt"
    run.restore(path)
    parent = fingerprint(run.snapshot())
    run.update()
    expected = fingerprint(run.snapshot())
    with torch.no_grad():
        run.adapter.weight.mul_(0)
        run.count.weight.add_(1)
    run.optimizer.param_groups[-1]["lr"] *= 5
    run.update()
    run.restore(path)
    restored = fingerprint(run.snapshot())
    assert restored == parent
    run.update()
    replay = fingerprint(run.snapshot())
    assert expected == replay
    save_json("step125_rollback", {"parent": parent, "restored": restored, "expected": expected,
                                  "replay": replay, "optimizer_examples": 576,
                                  "cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-wall})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("investigate", "challenge", "rollback"))
    args = parser.parse_args()
    configure()
    {"investigate": investigate, "challenge": challenge, "rollback": rollback}[args.command]()
