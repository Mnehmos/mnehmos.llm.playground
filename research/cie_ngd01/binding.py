"""Episodic binding over the qualified trace-pooled modulo learner."""
import argparse
import hashlib
import time
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from intervention import fingerprint, same_bytes
from model import BATCH, configure, panel
from periodic import residue_truth
from run import ART, save_json
from trace_transport import TracePhase

MODES = ("aligned", "shared_random", "independent")
CHALLENGES = (
    ("seen", "test", 175051, range(8)),
    ("held", "test", 175052, range(8, 16)),
    ("episode_vectors", "test", 175053, None),
    ("width_ood", "ood", 175054, range(8, 16)),
)


class Episode(NamedTuple):
    tokens: torch.Tensor
    targets: torch.Tensor
    register_roles: torch.Tensor
    names: torch.Tensor
    requested_role: torch.Tensor

    @property
    def correct_slot(self):
        return (self.register_roles[:, 0] != self.requested_role).long()

    @property
    def query(self):
        return self.names[torch.arange(len(self.tokens)), self.correct_slot]


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def episode_keys(n, rng, choices):
    if choices is None:
        return normalize(rng.normal(size=(n, 2, 8))).astype(np.float32)
    table = normalize(np.random.default_rng(1750).normal(size=(24, 8))).astype(np.float32)
    choices = np.asarray(choices)
    first = rng.integers(len(choices), size=n)
    other = (first + rng.integers(1, len(choices), size=n)) % len(choices)
    return table[choices[np.column_stack((first, other))]]


def episode(tokens, targets, rng, choices, balanced):
    n = len(tokens)
    swap = rng.integers(2, size=n)
    roles = torch.from_numpy(np.column_stack((swap, 1-swap)))
    keys = torch.from_numpy(episode_keys(n, rng, choices))
    if balanced:
        zeroes = torch.zeros(n, dtype=torch.long)
        ones = torch.ones(n, dtype=torch.long)
        return Episode(tokens.repeat(2, 1), targets.repeat(2, 1), roles.repeat(2, 1),
                       keys.repeat(2, 1, 1), torch.cat((zeroes, ones)))
    return Episode(tokens, targets, roles, keys, torch.from_numpy(rng.integers(2, size=n)))


class Router(nn.Module):
    def __init__(self, mode):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.key = nn.Linear(8, 4, bias=False)
            self.query = nn.Linear(8, 4, bias=False)
        rng = torch.Generator().manual_seed(17501)
        left = torch.eye(8)[:4] if mode == "aligned" else torch.randn((4, 8), generator=rng)
        right = torch.randn((4, 8), generator=rng) if mode == "independent" else left
        with torch.no_grad():
            self.key.weight.copy_(nn.functional.normalize(left))
            self.query.weight.copy_(nn.functional.normalize(right))

    def forward(self, keys, query):
        delta = self.key(keys) - self.query(query)[:, None]
        return -8 * delta.square().sum(2)


class BindingRun:
    def __init__(self, mode):
        self.mode = mode
        self.phase = TracePhase("lower_mean")
        self.phase.restore(ART / "step150_lower_mean.pt")
        self.router = Router(mode)
        self.optimizer = torch.optim.AdamW(self.router.parameters(), lr=.009, foreach=False)

    def snapshot(self):
        return {"parent": self.phase.snapshot(), "mode": self.mode,
                "router": self.router.state_dict(), "optimizer": self.optimizer.state_dict()}

    def save(self, output):
        temporary = output.with_suffix(".tmp")
        torch.save(self.snapshot(), temporary)
        temporary.replace(output)

    def restore(self, path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.restore_state(data)

    def restore_state(self, data):
        if data["mode"] != self.mode:
            raise ValueError("Restore the registered router initialization mode")
        self.phase.restore_repair_state(data["parent"])
        self.router.load_state_dict(data["router"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.optimizer.zero_grad(set_to_none=True)

    def update(self):
        tokens, targets, _ = self.phase.base.draw()
        task = episode(tokens, targets, self.phase.base.sampler, range(8), False)
        self.optimizer.zero_grad(set_to_none=True)
        scores = self.router(task.names, task.query)
        loss = nn.functional.cross_entropy(scores, task.correct_slot)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.phase.base.updates += 1
        digest = hashlib.sha256()
        for array in task:
            digest.update(array.numpy().tobytes())
        return {"step": self.phase.base.updates, "loss": float(loss.detach()),
                "batch_sha256": digest.hexdigest()}

    @torch.no_grad()
    def residues(self, state, names, query, roles):
        scores = self.router(names, query)
        slot = scores.argmax(1)
        role = roles.gather(1, slot[:, None]).flatten()
        prefix, terminal, width, count, forecasts = state
        coordinate = torch.where(role == 0, count, width-count)
        response = self.phase.predict((prefix, terminal, coordinate, forecasts), role)
        return scores, slot, role, response


def test_episode(split, seed, names):
    tokens, targets, _ = panel(split, 32, seed)
    return episode(tokens, targets, np.random.default_rng(seed+10), names, True)


@torch.no_grad()
def evaluate(run, task, counterfactual=False):
    state = run.phase.trace_state(task.tokens)
    rows = torch.arange(len(task.tokens))
    scores, slots, roles, logits = run.residues(state, task.names, task.query, task.register_roles)
    truth, _ = residue_truth(task.tokens, task.requested_role, task.targets)
    prefix, terminal, width, count, forecast = state
    q = task.requested_role
    direct = run.phase.predict((prefix, terminal, torch.where(q == 0, count, width-count),
                               forecast), q)
    pred = logits.argmax(1)
    full = {"examples": len(rows), "row_accuracy": float((slots == task.correct_slot).float().mean()),
            "residue_accuracy": float((pred == truth).float().mean()),
            "direct_residue_accuracy": float((direct.argmax(1) == truth).float().mean())}
    forecast_bytes = run.phase.base.model.logits(forecast).numpy().tobytes()
    full["forecast_sha256"] = hashlib.sha256(forecast_bytes).hexdigest()
    full["direct_modulo_sha256"] = hashlib.sha256(direct.numpy().tobytes()).hexdigest()
    data = {"tokens": task.tokens.numpy(), "event_targets": task.targets.numpy(),
            "name_codes": task.names.numpy(), "register_roles": task.register_roles.numpy(),
            "requested_role": q.numpy(), "slot_target": task.correct_slot.numpy(),
            "slot_prediction": slots.numpy(), "predicted_role": roles.numpy(),
            "residue_target": truth.numpy(), "residue_logits": logits.numpy(),
            "router_logits": scores.numpy(), "direct_logits": direct.numpy()}
    if not counterfactual:
        return full, data

    renamed = torch.from_numpy(episode_keys(len(rows), np.random.default_rng(175099), None))
    _, renamed_slot, _, renamed_out = run.residues(state, renamed,
        renamed[rows, task.correct_slot], task.register_roles)
    _, row_flip, _, row_out = run.residues(state, task.names.flip(1), task.query,
                                          task.register_roles.flip(1))
    _, rebound_slot, _, rebound = run.residues(state, task.names.flip(1), task.query,
                                               task.register_roles)
    _, erased_slot, _, _ = run.residues(state, task.names, torch.zeros_like(task.query),
                                       task.register_roles)
    other_truth, _ = residue_truth(task.tokens, 1-q, task.targets)
    different = truth != other_truth
    rebound_pred = rebound.argmax(1)
    full["causal"] = {
        "renamed_same_slot": float((renamed_slot == slots).float().mean()),
        "renamed_bitwise_logits": same_bytes(renamed_out, logits),
        "rows_reordered_slot_equivariant": float((row_flip == 1-slots).float().mean()),
        "rows_reordered_bitwise_logits": same_bytes(row_out, logits),
        "rebound_opposite_slot": float((rebound_slot == 1-slots).float().mean()),
        "distinct_residue_pairs": int(different.sum()),
        "rebound_expected_flips": float(
            ((pred[different] == truth[different]) &
             (rebound_pred[different] == other_truth[different])).float().mean()),
        "query_erased_selection": float((erased_slot == task.correct_slot).float().mean()),
    }
    data.update({"renamed_codes": renamed.numpy(), "renamed_slot": renamed_slot.numpy(),
                 "renamed_logits": renamed_out.numpy(), "row_flip": row_flip.numpy(),
                 "row_flip_logits": row_out.numpy(), "rebound_slot": rebound_slot.numpy(),
                 "rebound_logits": rebound.numpy(), "erased_slot": erased_slot.numpy(),
                 "rebound_target": other_truth.numpy()})
    return full, data


def preserved_paths(snapshot):
    base = snapshot["base"]
    return fingerprint({"base_model": base["model"], "base_optimizer": base["optimizer"],
                        "base_readout_optimizer": base["revision_optimizer"],
                        "base_scheduler": base["schedule"], "geometry": snapshot["repair"],
                        "phase": snapshot["extension"], "phase_optimizer": snapshot["optimizer"]})


def investigate():
    start, cpu = time.perf_counter(), time.process_time()
    dev = test_episode("dev", 175010, range(16, 24))
    matched, incumbent = None, None
    report = {}
    for arm in MODES:
        run = BindingRun(arm)
        frozen = preserved_paths(run.phase.snapshot())
        pre, before = evaluate(run, dev)
        run.save(ART / f"step175_{arm}_init.pt")
        updates = [run.update() for _ in range(25)]
        hashes = [u["batch_sha256"] for u in updates]
        if matched is None:
            matched = hashes
        assert hashes == matched and preserved_paths(run.phase.snapshot()) == frozen
        post, after = evaluate(run, dev)
        same = (post["forecast_sha256"], post["direct_modulo_sha256"])
        if incumbent is None:
            incumbent = same
        assert same == incumbent == (pre["forecast_sha256"], pre["direct_modulo_sha256"])
        run.save(ART / f"step175_{arm}.pt")
        np.savez_compressed(ART / f"step175_{arm}_dev.npz",
            **{f"before_{k}": v for k, v in before.items()}, **{f"after_{k}": v for k, v in after.items()})
        report[arm] = {"pre": pre, "post": post, "updates": updates, "preserved_sha256": frozen}
        print(arm, [(p["row_accuracy"], p["residue_accuracy"]) for p in (pre, post)], flush=True)
    save_json("step175_controls", {"arms": report, "optimizer_examples": len(MODES)*25*BATCH,
        "recurrent_forward_examples": len(MODES)*2*len(dev.tokens), "cpu_s": time.process_time()-cpu,
        "wall_s": time.perf_counter()-start})


def challenge(selected):
    start, cpu = time.perf_counter(), time.process_time()
    report = {}
    panels = {name: test_episode(split, seed, pool) for name, split, seed, pool in CHALLENGES}
    for arm in MODES:
        run = BindingRun(arm)
        run.restore(ART / f"step175_{arm}_init.pt")
        pre = {split: evaluate(run, task)[0] for split, task in panels.items()}
        run.restore(ART / f"step175_{arm}.pt")
        post = {}
        for split, task in panels.items():
            post[split], raw = evaluate(run, task, arm == selected)
            assert post[split]["forecast_sha256"] == pre[split]["forecast_sha256"]
            assert post[split]["direct_modulo_sha256"] == pre[split]["direct_modulo_sha256"]
            np.savez_compressed(ART / f"step175_{arm}_{split}.npz", **raw)
        report[arm] = {"init": pre, "trained": post}
        print(arm, {p: (v["row_accuracy"], v["residue_accuracy"], v.get("causal"))
                    for p, v in post.items()}, flush=True)
    n = sum(len(t.tokens) for t in panels.values())
    save_json("step175_sealed", {"selected": selected, "arms": report,
        "recurrent_forward_examples": 2*len(MODES)*n,
        "router_call_rows": (2*len(MODES)+4)*n, "consumer_call_rows": (4*len(MODES)+4)*n,
        "cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-start})


def rollback(arm):
    run = BindingRun(arm)
    path = ART / f"step175_{arm}.pt"
    run.restore(path)
    parent = fingerprint(run.snapshot())
    record = run.update()
    expected = fingerprint(run.snapshot())
    with torch.no_grad():
        run.router.key.weight.mul_(0)
        run.phase.width.bias.add_(1)
    run.optimizer.param_groups[0]["lr"] *= 4
    run.update()
    run.restore(path)
    restored = fingerprint(run.snapshot())
    assert restored == parent and record == run.update()
    replayed = fingerprint(run.snapshot())
    assert replayed == expected
    save_json("step175_rollback", {"parent": parent, "restored": restored, "next": expected,
                                  "replayed": replayed, "optimizer_examples": 3*BATCH})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("investigate", "challenge", "rollback"))
    parser.add_argument("--arm", choices=MODES)
    args = parser.parse_args()
    configure()
    if args.command == "investigate":
        investigate()
    elif args.arm is None:
        parser.error("Pass the recorded developmental selection as --arm")
    elif args.command == "challenge":
        challenge(args.arm)
    else:
        rollback(args.arm)
