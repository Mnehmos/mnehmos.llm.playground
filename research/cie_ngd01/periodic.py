"""Context-conditioned neural readout of the provisional counter state."""
import argparse
import hashlib
import math
import time

import numpy as np
import torch
from torch import nn

from intervention import fingerprint
from model import BATCH, Lineage, configure, examples, panel
from run import ART, save_json

MODES = ("period_three", "period_five", "nonperiodic")


class PhaseReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Embedding(2, 8)
        self.classifier = nn.Sequential(nn.Linear(75, 48), nn.Tanh(), nn.Linear(48, 3))

    def forward(self, prefix, terminal, coordinate, query, mode, shift=0):
        if mode == "nonperiodic":
            phase = torch.column_stack(((coordinate + shift).tanh(),
                                        ((coordinate + shift) * .37).tanh()))
        else:
            period = 3 if mode == "period_three" else 5
            angle = (coordinate + shift) * (2 * math.pi / period)
            phase = torch.column_stack((angle.cos(), angle.sin()))
        return self.classifier(torch.column_stack((prefix, terminal, coordinate / 8,
                                                   phase, self.context(query))))


class PeriodicExperiment:
    def __init__(self, mode):
        self.mode = mode
        self.base = Lineage()
        self.base.restore(ART / "step075_genuine.pt")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19234)
            self.readout = PhaseReadout()
        self.optimizer = torch.optim.AdamW(self.readout.parameters(), lr=.009, foreach=False)

    @torch.no_grad()
    def encode(self, tokens, query):
        model = self.base.model
        trace = model.encode(tokens)[1]
        prefix, terminal = trace[:, 15], trace[:, -1]
        forecasts = model.forecasts(prefix, terminal)
        remaining, second = forecasts.unbind(1)
        count = second - 2 * remaining - 2
        coordinate = torch.where(query == 0, count, remaining)
        return prefix, terminal, coordinate, forecasts

    def predict(self, state, query, shift=0):
        return self.readout(*state[:3], query, self.mode, shift)

    def update(self):
        tokens, targets, _ = self.base.draw()
        query = torch.from_numpy(self.base.sampler.permutation(np.tile([0, 1], BATCH//2)))
        label, _ = residue_truth(tokens, query, targets)
        state = self.encode(tokens, query)
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.predict(state, query)
        loss = nn.functional.cross_entropy(logits, label)
        loss.backward()
        grad = sum(float(p.grad.square().sum()) for group in self.optimizer.param_groups
                   for p in group["params"] if p.grad is not None)**.5
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.base.updates += 1
        batch_sha = hashlib.sha256(tokens.numpy().tobytes()+query.numpy().tobytes()).hexdigest()
        return {"update": self.base.updates, "loss": float(loss.detach()), "gradient_l2": grad,
                "batch_sha256": batch_sha}

    def snapshot(self):
        return {"base": self.base.snapshot(), "extension": self.readout.state_dict(),
                "optimizer": self.optimizer.state_dict(), "train_mode": self.readout.training,
                "mode": self.mode}

    def save(self, path):
        temporary = path.with_suffix(".tmp")
        torch.save(self.snapshot(), temporary)
        temporary.replace(path)

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["mode"] != self.mode:
            raise ValueError("Restore the saved phase mode")
        self.base.restore_state(state["base"])
        self.readout.load_state_dict(state["extension"])
        self.readout.train(state["train_mode"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.optimizer.zero_grad(set_to_none=True)


def residue_truth(tokens, query, targets):
    count = (tokens[:, 16:] >= 2).sum(1)
    width = ((tokens[:, 1:15] == 2) | (tokens[:, 1:15] == 3)).sum(1)
    remaining = width - count
    assert torch.equal(targets[:, 0], remaining)
    assert torch.equal(targets[:, 1], 2*width-count+2)
    coordinate = torch.where(query == 0, count, remaining)
    return coordinate % 3, coordinate


@torch.no_grad()
def score(run, split, seed=None):
    if split == "width4":
        tokens, targets, coords = examples([(4, c) for c in range(5)] * 50,
                                          np.random.default_rng(100804 if seed is None else seed))
    else:
        default = {"dev": 100801, "test": 100802, "ood": 100803}[split]
        tokens, targets, coords = panel(split, 35, default if seed is None else seed)
    return score_panel(run, tokens, targets, coords)


@torch.no_grad()
def score_panel(run, tokens, targets, coords):
    count = len(tokens)
    tokens = tokens.repeat(2, 1)
    targets = targets.repeat(2, 1)
    query = torch.arange(2).repeat_interleave(count)
    label, truth = residue_truth(tokens, query, targets)
    state = run.encode(tokens, query)
    full = run.predict(state, query)
    plus_one = run.predict(state, query, shift=1)
    plus_three = run.predict(state, query, shift=3)
    # This diagnostic replaces both the numerical estimate and its phase; it is
    # excluded from the scored native outcomes.
    oracle = run.predict((state[0], state[1], truth.float(), state[3]), query)
    pred = full.argmax(1)
    delta_one = plus_one.argmax(1)
    delta_three = plus_three.argmax(1)
    groups = []
    for q in range(2):
        keep = query == q
        groups.append({"accuracy": float((pred[keep] == label[keep]).float().mean()),
            "oracle_accuracy": float((oracle.argmax(1)[keep] == label[keep]).float().mean()),
            "coordinate_mae": float((state[2][keep] - truth[keep]).abs().mean()),
            "shift1_rotation": float((delta_one[keep] == (pred[keep]+1)%3).float().mean()),
            "shift3_invariance": float((delta_three[keep] == pred[keep]).float().mean())})
    incumbent = run.base.model.logits(state[3]).numpy()
    raw = {"tokens": tokens.numpy(), "coordinates": np.tile(coords, (2, 1)),
           "label": label.numpy(), "query": query.numpy(), "coordinate_estimate": state[2].numpy(),
           "coordinate_truth": truth.numpy(), "logits": full.numpy(), "shift1": plus_one.numpy(),
           "shift3": plus_three.numpy(), "oracle": oracle.numpy(),
           "forecast_logits_sha256": np.asarray(hashlib.sha256(incumbent.tobytes()).hexdigest())}
    return {"count": groups[0], "remaining": groups[1], "full_forward_examples": 2*count,
            "classifier_prediction_rows": 8*count}, raw


def investigate():
    common_stream, initial_head, incumbent_hash = None, None, None
    report = {}
    for mode in MODES:
        wall, cpu = time.perf_counter(), time.process_time()
        run = PeriodicExperiment(mode)
        init = fingerprint(run.readout.state_dict())
        if initial_head is None:
            initial_head = init
        assert initial_head == init
        base_hash = fingerprint(run.base.model.state_dict())
        pre, _ = score(run, "dev")
        updates = [run.update() for _ in range(25)]
        stream = [entry["batch_sha256"] for entry in updates]
        if common_stream is None:
            common_stream = stream
        assert common_stream == stream
        assert base_hash == fingerprint(run.base.model.state_dict())
        post, data = score(run, "dev")
        h = str(data["forecast_logits_sha256"])
        if incumbent_hash is None:
            incumbent_hash = h
        assert incumbent_hash == h
        run.save(ART / f"step100_{mode}.pt")
        np.savez_compressed(ART / f"step100_{mode}_dev.npz", **data)
        report[mode] = {"pre": pre, "post": post, "updates": updates, "frozen_base_sha256": base_hash,
                        "initial_head_sha256": initial_head, "optimizer_examples": 25*BATCH,
                        "added_coefficients": sum(p.numel() for p in run.readout.parameters()),
                        "cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-wall}
        print(mode, post)
    save_json("step100_controls", report)


@torch.no_grad()
def challenge():
    wall, cpu = time.perf_counter(), time.process_time()
    report = {}
    incumbent = Lineage()
    incumbent.restore(ART / "step075_genuine.pt")
    for mode in MODES:
        run = PeriodicExperiment(mode)
        run.restore(ART / f"step100_{mode}.pt")
        assert fingerprint(run.base.model.state_dict()) == fingerprint(incumbent.model.state_dict())
        report[mode] = {}
        for split in ("test", "ood", "width4"):
            metrics, data = score(run, split)
            np.savez_compressed(ART / f"step100_{mode}_{split}.npz", **data)
            report[mode][split] = metrics
        print(mode, report[mode])
    save_json("step100_sealed", {"modes": report, "cpu_s": time.process_time()-cpu,
                                "wall_s": time.perf_counter()-wall})


def rollback(mode):
    run = PeriodicExperiment(mode)
    path = ART / f"step100_{mode}.pt"
    run.restore(path)
    initial = fingerprint(run.snapshot())
    run.update()
    gold = fingerprint(run.snapshot())
    with torch.no_grad():
        run.readout.context.weight.mul_(0)
        run.base.model.horizons.zero_()
    run.update()
    run.restore(path)
    assert fingerprint(run.snapshot()) == initial
    run.update()
    replay = fingerprint(run.snapshot())
    assert replay == gold
    save_json("step100_rollback", {"restored": initial, "expected_next": gold, "replayed_next": replay,
                                  "optimizer_examples": 3 * BATCH, "mode": mode})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("investigate", "challenge", "rollback"))
    parser.add_argument("--mode", choices=MODES, default="period_three")
    args = parser.parse_args()
    configure()
    if args.command == "investigate":
        investigate()
    elif args.command == "challenge":
        challenge()
    else:
        rollback(args.mode)
