"""Train a write gate over the existing two-register episodic router."""

import argparse
import hashlib
import time
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from binding import BindingRun, episode, episode_keys, preserved_paths
from intervention import fingerprint, same_bytes
from model import BATCH, configure, panel
from periodic import residue_truth
from run import ART, save_json

MODES = ("overwrite", "first_write", "final_command")
PANELS = (
    ("seen", "test", 200051, range(8), 5),
    ("held", "test", 200052, range(8, 16), 5),
    ("long_held", "test", 200053, range(8, 16), 11),
    ("long_ood", "ood", 200054, None, 11),
)


class Commands(NamedTuple):
    cue: torch.Tensor
    address: torch.Tensor
    source_role: torch.Tensor


class Labels(NamedTuple):
    row: torch.Tensor
    write: torch.Tensor


def cue_vectors(action, rng):
    center = np.random.default_rng(2000).normal(size=8)
    center /= np.linalg.norm(center)
    return torch.from_numpy(((2 * action[..., None] - 1) * center
                             + rng.normal(0, .18, (*action.shape, 8))).astype(np.float32))


def book(tokens, targets, rng, names, length, balanced, collision=False):
    task = episode(tokens, targets, rng, names, balanced)
    n = len(tokens)
    row = rng.integers(2, size=(n, length))
    write = rng.integers(2, size=(n, length))
    role = rng.integers(2, size=(n, length))
    if collision:
        row[:, 1:] = row[:, :1]
        write[:] = (1, 0, 1)
        role[:, 2] = 1 - role[:, 0]
    cue = cue_vectors(write, rng)
    indexes = tuple(torch.from_numpy(x) for x in (row, write, role))
    rows, writes, source = indexes
    names_at_event = task.names[:n][torch.arange(n)[:, None], rows]
    if balanced:
        rows, writes, source = (x.repeat(2, 1) for x in indexes)
        names_at_event = names_at_event.repeat(2, 1, 1)
        cue = cue.repeat(2, 1, 1)
    return task, Commands(cue, names_at_event, source), Labels(rows, writes)


def oracle(initial, row, write, role):
    values = initial.clone()
    for t in range(row.shape[1]):
        active = write[:, t].bool()
        batch = torch.arange(len(row))[active]
        values[batch, row[active, t]] = role[active, t]
    return values


class MutableRun:
    def __init__(self, mode):
        self.mode = mode
        self.binding = BindingRun("aligned")
        self.binding.restore(ART / "step175_aligned.pt")
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(8, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.optimizer = torch.optim.AdamW(self.gate.parameters(), lr=.09, foreach=False)

    def snapshot(self):
        return {"binding": self.binding.snapshot(), "gate": self.gate.state_dict(),
                "optimizer": self.optimizer.state_dict(), "mode": self.mode}

    def save(self, path):
        temporary = path.with_suffix(".tmp")
        torch.save(self.snapshot(), temporary)
        temporary.replace(path)

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["mode"] != self.mode:
            raise ValueError("Use the recorded mutable transition mode")
        self.binding.restore_state(state["binding"])
        self.gate.load_state_dict(state["gate"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.optimizer.zero_grad(set_to_none=True)

    def address(self, names, commands):
        n, length, dim = commands.address.shape
        keys = names[:, None].expand(-1, length, -1, -1).reshape(-1, 2, dim)
        scores = self.binding.router(keys, commands.address.reshape(-1, dim))
        return scores.argmax(1).reshape(n, length)

    def apply_commands(self, task, commands, soft=False):
        with torch.no_grad():
            address = self.address(task.names, commands)
            selected = nn.functional.one_hot(address, 2)
        logits = self.gate(commands.cue).squeeze(-1)
        action = logits.sigmoid() if soft else (logits > 0).float()
        values = task.register_roles.float()
        latched = torch.zeros_like(values)
        horizon = action.shape[1]
        start = horizon-1 if self.mode == "final_command" else 0
        for t in range(start, horizon):
            write = action[:, t, None]*selected[:, t]
            if self.mode == "first_write":
                write = write*(1-latched)
                latched = latched+write
            values = torch.lerp(values, commands.source_role[:, t, None].float(), write)
        return values, address, logits

    def update(self):
        base = self.binding.phase.base
        tokens, targets, _ = base.draw()
        task, commands, labels = book(tokens, targets, base.sampler, range(8), 5, False)
        target = oracle(task.register_roles, labels.row, labels.write, commands.source_role)
        self.optimizer.zero_grad(set_to_none=True)
        values, _, _ = self.apply_commands(task, commands, soft=True)
        loss = nn.functional.binary_cross_entropy(values.clamp(.000001, .999999), target.float())
        loss.backward()
        gradients = torch.cat([p.grad.flatten() for p in self.gate.parameters()])
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        base.updates += 1
        digest = hashlib.sha256()
        for array in (*task, *commands, *labels):
            digest.update(array.numpy().tobytes())
        return {"step": base.updates, "loss": float(loss.detach()), "gradient_l2": float(gradients.norm()),
                "batch_sha256": digest.hexdigest()}


@torch.no_grad()
def evaluate(run, task, commands, labels, audit=False):
    state = run.binding.phase.trace_state(task.tokens)
    rows = torch.arange(len(task.tokens))
    values, address, gate = run.apply_commands(task, commands)
    true_roles = oracle(task.register_roles, labels.row, labels.write, commands.source_role)
    _, _, role, output = run.binding.residues(state, task.names, task.query, values.long())
    _, _, _, prior = run.binding.residues(state, task.names, task.query, task.register_roles)
    truth, _ = residue_truth(task.tokens, true_roles[rows, task.correct_slot], task.targets)
    forecasts = run.binding.phase.base.model.logits(state[-1])
    result = {"queries": len(rows), "commands": gate.numel(),
              "address_accuracy": float((address == labels.row).float().mean()),
              "write_accuracy": float(((gate > 0) == labels.write.bool()).float().mean()),
              "all_row_accuracy": float((values == true_roles).float().mean()),
              "role_accuracy": float((role == true_roles[rows, task.correct_slot]).float().mean()),
              "residue_accuracy": float((output.argmax(1) == truth).float().mean()),
              "forecast_sha256": hashlib.sha256(forecasts.numpy().tobytes()).hexdigest(),
              "read_only_sha256": hashlib.sha256(prior.numpy().tobytes()).hexdigest()}
    raw = {"tokens": task.tokens.numpy(), "targets": task.targets.numpy(),
           "names": task.names.numpy(), "query": task.query.numpy(), "initial": task.register_roles.numpy(),
           "address": commands.address.numpy(), "cue": commands.cue.numpy(),
           "source_role": commands.source_role.numpy(), "target_address": labels.row.numpy(),
           "target_write": labels.write.numpy(), "address_prediction": address.numpy(),
           "gate": gate.numpy(), "oracle_rows": true_roles.numpy(), "end_rows": values.numpy(),
           "queried_role": role.numpy(), "residue_target": truth.numpy(), "residue_logits": output.numpy()}
    if audit:
        renamed = torch.from_numpy(episode_keys(len(rows), np.random.default_rng(200099), None))
        # The old addressed row is independently recovered by exact code equality for data-side renaming.
        old_lookup = (commands.address[:, :, None] == task.names[:, None]).all(-1)
        assert (old_lookup.sum(-1) == 1).all()
        old_slot = old_lookup.long().argmax(-1)
        rename_inputs = task._replace(names=renamed)
        rename_commands = commands._replace(address=renamed[rows[:, None], old_slot])
        new_values, _, _ = run.apply_commands(rename_inputs, rename_commands)
        _, _, _, rename_out = run.binding.residues(state, renamed, rename_inputs.query, new_values.long())
        permuted = task._replace(names=task.names.flip(1), register_roles=task.register_roles.flip(1))
        perm_values, _, _ = run.apply_commands(permuted, commands)
        _, _, _, perm_out = run.binding.residues(state, permuted.names, task.query, perm_values.long())
        result["renaming_bitwise"] = same_bytes(output, rename_out)
        result["row_permutation_bitwise"] = same_bytes(output, perm_out)
    return result, raw


def panel_book(split, seed, names, length, collision=False):
    tokens, targets, _ = panel(split, 30, seed)
    return book(tokens, targets, np.random.default_rng(seed+1), names, length, True, collision)


def frozen(run):
    s = run.binding.snapshot()
    return fingerprint((preserved_paths(s["parent"]), s["router"], s["optimizer"]))


def investigate():
    start, cpu = time.perf_counter(), time.process_time()
    data = panel_book("dev", 200010, range(16, 24), 5)
    report, matched = {}, None
    for mode in MODES:
        run = MutableRun(mode)
        initial = frozen(run)
        before, _ = evaluate(run, *data)
        steps = [run.update() for _ in range(25)]
        batches = [step["batch_sha256"] for step in steps]
        if matched is None:
            matched = batches
        assert matched == batches and frozen(run) == initial
        after, raw = evaluate(run, *data)
        for key in ("forecast_sha256", "read_only_sha256"):
            assert before[key] == after[key]
        report[mode] = {"initial": before, "trained": after, "updates": steps, "preserved": initial}
        run.save(ART / f"step200_{mode}.pt")
        np.savez_compressed(ART / f"step200_{mode}_dev.npz", **raw)
        print(mode, {k: after[k] for k in ("role_accuracy", "residue_accuracy", "write_accuracy")}, flush=True)
    save_json("step200_controls", {"arms": report, "optimizer_examples": 25*len(MODES)*BATCH,
              "optimizer_command_rows": 25*len(MODES)*BATCH*5,
              "dev_recurrent_examples": 2*len(MODES)*len(data[0].tokens),
              "cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-start})


def challenge(selected):
    start, cpu = time.perf_counter(), time.process_time()
    report = {}
    ref = MutableRun("overwrite")
    panels = {name: panel_book(split, seed, names, length)
              for name, split, seed, names, length in PANELS}
    prior = {name: evaluate(ref, *data)[0] for name, data in panels.items()}
    for mode in MODES:
        run = MutableRun(mode)
        run.restore(ART / f"step200_{mode}.pt")
        report[mode] = {}
        for name, data in panels.items():
            result, raw = evaluate(run, *data, audit=mode == selected)
            for key in ("forecast_sha256", "read_only_sha256"):
                assert prior[name][key] == result[key]
            report[mode][name] = result
            np.savez_compressed(ART / f"step200_{mode}_{name}.npz", **raw)
        print(mode, {k: (v["role_accuracy"], v["residue_accuracy"])
                     for k, v in report[mode].items()}, flush=True)
    run = MutableRun(selected)
    run.restore(ART / f"step200_{selected}.pt")
    task, commands, labels = panel_book("test", 200055, None, 3, collision=True)
    rows = torch.arange(len(task.tokens))
    # Query the contested address for every stress example.
    requested = task.register_roles[rows, labels.row[:, 0]]
    task = task._replace(requested_role=requested)
    _, actual = evaluate(run, task, commands, labels)
    _, opposite = evaluate(run, task, commands._replace(source_role=commands.source_role.flip(1)), labels)
    residue_differs = actual["residue_target"] != opposite["residue_target"]
    batch = {"spanning_queries": len(rows), "different_residue_cases": int(residue_differs.sum()),
             "expected_role_reversals": float(((actual["queried_role"] == commands.source_role[:, 2].numpy())
                      & (opposite["queried_role"] == commands.source_role[:, 0].numpy())).mean()),
             "expected_residue_reversals": float(
                ((actual["residue_logits"].argmax(1) == actual["residue_target"])
                 & (opposite["residue_logits"].argmax(1) == opposite["residue_target"]))[residue_differs].mean())}
    np.savez_compressed(ART / "step200_collision.npz",
         **{f"original_{k}": v for k, v in actual.items()}, **{f"reverse_{k}": v for k, v in opposite.items()})
    save_json("step200_sealed", {"selected": selected, "arms": report, "collision": batch,
        "panel_recurrent_examples": (1+len(MODES))*sum(p["queries"] for p in prior.values()),
        "panel_command_rows_including_interventions": (3+len(MODES))*sum(p["commands"] for p in prior.values()),
        "collision_recurrent_examples": 2*len(rows), "collision_command_rows": 2*commands.cue.shape[1]*len(rows),
        "cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-start})
    print(batch)


def rollback(selected):
    run = MutableRun(selected)
    path = ART / f"step200_{selected}.pt"
    run.restore(path)
    parent = fingerprint(run.snapshot())
    record = run.update()
    expected = fingerprint(run.snapshot())
    with torch.no_grad():
        run.gate.weight.mul_(0)
        run.binding.router.key.weight.add_(2)
    run.optimizer.param_groups[0]["lr"] *= 3
    run.update()
    run.restore(path)
    restored = fingerprint(run.snapshot())
    assert restored == parent and record == run.update()
    replay = fingerprint(run.snapshot())
    assert expected == replay
    save_json("step200_rollback", {"parent": parent, "restored": restored,
        "expected": expected, "replayed": replay, "optimizer_examples": 3*BATCH})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("investigate", "challenge", "rollback"))
    parser.add_argument("--arm", choices=MODES)
    args = parser.parse_args()
    configure()
    if args.command == "investigate":
        investigate()
    elif args.arm is None:
        parser.error("Use --arm with the recorded developmental choice")
    elif args.command == "challenge":
        challenge(args.arm)
    else:
        rollback(args.arm)
