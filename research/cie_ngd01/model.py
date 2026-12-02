"""Persistent recurrent learner and explicit transactional training state."""
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

SEED = 6730
SCALE = 8
STEPS = 29
BATCH = 192
WIDTHS = range(5, 13)
TOKEN_COUNT = 5


class CounterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(TOKEN_COUNT, 12)
        self.lower = nn.GRU(12, 32, batch_first=True)
        self.upper = nn.GRU(32, 32, batch_first=True)
        self.remaining = nn.Linear(32, 1)
        self.second = nn.Linear(32, 1)
        self.bridge = None
        self.register_buffer("horizons", torch.arange(1, 31, dtype=torch.float32))

    def encode(self, tokens):
        lower, _ = self.lower(self.embedding(tokens))
        upper, _ = self.upper(lower)
        return lower, upper

    def read(self, state):
        return torch.cat((self.remaining(state), self.second(state)), dim=-1) * SCALE

    def logits(self, outputs):
        offsets = torch.tensor([1, 0])
        return -(outputs[..., None] + offsets[:, None] - self.horizons).square()

    def forecasts(self, prefix, terminal):
        output = self.read(terminal)
        if self.bridge is None:
            return output
        return torch.cat((output[:, :1], output[:, 1:] + SCALE * self.bridge(prefix)), dim=1)

    def forward(self, tokens):
        upper = self.encode(tokens)[1]
        return self.forecasts(upper[:, 15], upper[:, -1])


def cells(split):
    widths = range(13, 15) if split == "ood" else WIDTHS
    folds = {"train": (2, 3, 4), "dev": (0,), "test": (1,), "ood": tuple(range(5))}
    return [(w, c) for w in widths for c in range(w + 1)
            if (3 * w + 2 * c) % 5 in folds[split]]


def oracle(width, count):
    """Count event indices by running a separate reset-on-break simulator."""
    breaks = []
    for event in range(1, 31):
        if count == width:
            breaks.append(event)
            count = 0
            if len(breaks) == 2:
                return breaks[0] - 1, breaks[1]
        else:
            count += 1
    raise ValueError("Horizon does not contain two breaks")


def examples(states, rng):
    # Idle gaps are independently randomized before and after the delimiter.
    tokens = np.zeros((len(states), STEPS + 1), dtype=np.int64)
    tokens[:, 0] = 1
    tokens[:, 15] = 4
    for row, (width, count) in enumerate(states):
        for start, size in ((1, width), (16, count)):
            positions = start + rng.choice(14, size=size, replace=False)
            tokens[row, positions] = rng.integers(2, 4, size=size)
    targets = np.asarray([oracle(w, c) for w, c in states])
    coordinates = np.asarray(states, dtype=np.int64)
    w, c = coordinates.T
    assert np.array_equal(targets.T, np.stack((w - c, 2*w - c + 2)))
    return torch.from_numpy(tokens), torch.from_numpy(targets), coordinates


def panel(split, repeats, seed):
    return examples(cells(split) * repeats, np.random.default_rng(seed))


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class Lineage:
    def __init__(self):
        random.seed(SEED)
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        self.sampler = np.random.default_rng(SEED + 1)
        self.model = CounterNet()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.006, foreach=False)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: 1 / (1 + step / 300))
        self.updates = 0
        self.train_cells = np.asarray(cells("train"))
        self.model.zero_grad(set_to_none=True)

    def draw(self, count=BATCH):
        indices = self.sampler.integers(len(self.train_cells), size=count)
        return examples(self.train_cells[indices], self.sampler)

    def update(self, objectives):
        tokens, targets, _ = self.draw()
        return self.update_batch(tokens, targets, objectives)

    def update_batch(self, tokens, targets, objectives):
        self.optimizer.zero_grad(set_to_none=True)
        before = {name: p.detach().clone() for name, p in self.model.named_parameters()}
        output = self.model(tokens)
        loss = ((output[:, objectives] - targets[:, objectives]) / SCALE).square().mean()
        loss.backward()
        gradients = {name: float(p.grad.norm()) for name, p in self.model.named_parameters()
                     if p.grad is not None}
        self.optimizer.step()
        self.scheduler.step()
        self.updates += 1
        displacement = {name: float((p.detach() - before[name]).norm())
                        for name, p in self.model.named_parameters()}
        self.optimizer.zero_grad(set_to_none=True)
        return {"update": self.updates, "loss": float(loss.detach()), "grad_l2": gradients,
                "delta_l2": displacement, "lr": self.optimizer.param_groups[0]["lr"],
                "batch_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest()}

    def enable_transport(self):
        if self.model.bridge is not None:
            raise RuntimeError("Transport parameters already exist")
        # Register an additive, initially inert path without consuming lineage RNG.
        with torch.random.fork_rng(devices=[]):
            self.model.bridge = nn.Linear(32, 1, bias=False)
        with torch.no_grad():
            self.model.bridge.weight.zero_()
        source = self.optimizer.param_groups[0]
        group = {key: value for key, value in source.items() if key != "params"}
        self.optimizer.add_param_group(dict(group, params=self.model.bridge.parameters()))
        self.scheduler.base_lrs.append(self.scheduler.base_lrs[0])
        self.scheduler.lr_lambdas.append(self.scheduler.lr_lambdas[0])
        self.scheduler._last_lr.append(source["lr"])

    def snapshot(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "schedule": self.scheduler.state_dict(), "updates": self.updates,
                "train_mode": self.model.training, "sampler": self.sampler.bit_generator.state,
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(), "torch_threads": torch.get_num_threads(),
                "deterministic": torch.are_deterministic_algorithms_enabled(),
                "cuda_rng": None}

    def save(self, path):
        path = Path(path)
        temporary = path.with_suffix(".tmp")
        torch.save(self.snapshot(), temporary)
        temporary.replace(path)

    def restore(self, path):
        # Trusted local checkpoint with Python/NumPy RNG state.
        state = torch.load(path, map_location="cpu", weights_only=False)
        torch.set_num_threads(state["torch_threads"])
        torch.use_deterministic_algorithms(state["deterministic"])
        if "bridge.weight" in state["model"] and self.model.bridge is None:
            self.enable_transport()
        if "bridge.weight" not in state["model"] and self.model.bridge is not None:
            # Rebuild the parameter groups before restoring the pre-expansion transaction.
            self.__init__()
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["schedule"])
        self.updates = state["updates"]
        self.model.train(state["train_mode"])
        self.optimizer.zero_grad(set_to_none=True)
        self.sampler.bit_generator.state = state["sampler"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
