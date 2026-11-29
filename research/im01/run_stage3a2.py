"""IM01 Stage 3A-2 (derived from run_stage2cl.py; only example selection changes): learned scheduling with REINFORCE (final-answer reward only). Exploratory; registered in addendum 2C-L-1.
Every arithmetic action is a pass of the IM-P cell (exact), so failures are failures of the learned schedule."""
import json, random, sys, time
from pathlib import Path
import torch
import torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from im01 import bench as BN, cells as CE, machine as MA

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage3"
OPS = ["ADD", "SUB", "SEL", "SHL", "SHR", "HALT"]; NR = 4
M = MA.Machine(CE.ProgrammedCell())


def init_regs(a, b, n):
    W = 2 * n + 2; N = len(a)
    R = torch.zeros(N, NR, W); R[:, 0] = BN.to_bits_fast(a, W); R[:, 1] = BN.to_bits_fast(b, W); return R


def observe(R):
    N = R.shape[0]; zf = []
    for r in range(NR):
        _, eq, _ = M.cmp(R[:, r], torch.zeros(N, 1)); zf.append(eq)
    return torch.cat([torch.stack(zf, 1), R[:, :, 0]], 1)            # (N, 8)


def apply(R, act, alive):
    op, d, s1, s2 = act.T; N, _, W = R.shape; idx = torch.arange(N)
    S1 = R[idx, s1]; S2 = R[idx, s2]; new = R[idx, d].clone()
    for k, name in enumerate(OPS[:-1]):
        sel = (op == k) & alive
        if not sel.any(): continue
        x, y = S1[sel], S2[sel]
        if name == "ADD": v = M.add_w(x, y, W)
        elif name == "SUB": v = M.sub_w(x, y, W)
        elif name == "SEL": v = M.sel(y[:, 0], x, torch.zeros_like(x))
        elif name == "SHL": v = M.shl(x, 1)
        else: v = torch.cat([x[:, 1:], x[:, -1:]], 1)
        new[sel] = v
    R = R.clone(); R[idx, d] = torch.where(alive[:, None], new, R[idx, d]); return R


class Policy(nn.Module):
    def __init__(s, h=64):
        super().__init__(); s.inp = 8 + len(OPS) + 3 * NR; s.gru = nn.GRUCell(s.inp, h)
        s.heads = nn.ModuleList([nn.Linear(h, len(OPS))] + [nn.Linear(h, NR) for _ in range(3)])

    def forward(s, x, hdn): hdn = s.gru(x, hdn); return [hh(hdn) for hh in s.heads], hdn


def episode(pol, a, b, n, greedy=False, scripted=False):
    N = len(a); R = init_regs(a, b, n); hdn = torch.zeros(N, 64); prev = torch.zeros(N, len(OPS) + 3 * NR)
    alive = torch.ones(N, dtype=torch.bool); logp = torch.zeros(N); ent = torch.zeros(N); T = 4 * n + 4
    for t in range(T):
        obs = observe(R)
        if scripted:
            k = t % 4 if t < 4 * n else None
            row = {0: (2, 3, 0, 1), 1: (0, 2, 2, 3), 2: (3, 0, 0, 0), 3: (4, 1, 1, 1), None: (5, 0, 0, 0)}[k]
            act = torch.tensor(row).expand(N, 4)
        else:
            logits, hdn = pol(torch.cat([obs, prev], 1), hdn); dists = [torch.distributions.Categorical(logits=l) for l in logits]
            act = torch.stack([d.probs.argmax(-1) if greedy else d.sample() for d in dists], 1)
            logp = logp + alive.float() * sum(d.log_prob(act[:, i]) for i, d in enumerate(dists))
            ent = ent + alive.float() * sum(d.entropy() for d in dists)
        R = apply(R, act, alive); alive = alive & (act[:, 0] != OPS.index("HALT"))
        prev = torch.cat([nn.functional.one_hot(act[:, 0], len(OPS))] + [nn.functional.one_hot(act[:, i], NR) for i in (1, 2, 3)], 1).float()
        if not alive.any(): break
    got = BN.from_bits(R[:, 2]); W = 2 * n + 2
    reward = torch.tensor([float(g == (x * y)) for g, x, y in zip(got, a, b)])
    return reward, logp, ent


def sample(rng, n, N): return [rng.randrange(1 << n) for _ in range(N)], [rng.randrange(1 << n) for _ in range(N)]


def evaluate(pol, seed):
    out = {}
    for n in (2, 3, 4, 6, 8, 12, 16):
        rng = random.Random(20000 + seed * 100 + n); a, b = sample(rng, n, 256)
        with torch.no_grad(): r, _, _ = episode(pol, a, b, n, greedy=True)
        out[n] = float(r.mean())
    return out


SHORT = {"b": lambda x, y: y, "a": lambda x, y: x, "0": lambda x, y: 0, "a+b": lambda x, y: x + y, "max": lambda x, y: max(x, y)}


def greedy_answers(pol, a, b, n):
    N = len(a); R = init_regs(a, b, n); hdn = torch.zeros(N, 64); prev = torch.zeros(N, len(OPS) + 3 * NR)
    alive = torch.ones(N, dtype=torch.bool)
    with torch.no_grad():
        for t in range(4 * n + 4):
            lg, hdn = pol(torch.cat([observe(R), prev], 1), hdn); act = torch.stack([l.argmax(-1) for l in lg], 1)
            R = apply(R, act, alive); alive = alive & (act[:, 0] != OPS.index("HALT"))
            prev = torch.cat([nn.functional.one_hot(act[:, 0], len(OPS))] + [nn.functional.one_hot(act[:, i], NR) for i in (1, 2, 3)], 1).float()
            if not alive.any(): break
    return BN.from_bits(R[:, 2])


def shortcut_agreement(pol, seed):
    out = {}
    for n in (2, 3, 4, 8):
        rng = random.Random(21000 + seed * 100 + n); a, b = sample(rng, n, 512); g = greedy_answers(pol, a, b, n)
        out[n] = {h: (lambda idx: sum(g[i] == fh(a[i], b[i]) for i in idx) / max(len(idx), 1))([i for i in range(512) if fh(a[i], b[i]) != a[i] * b[i]])
                  for h, fh in SHORT.items()}
    return out


res = {}
rng = random.Random(1); a, b = sample(rng, 8, 64); r, _, _ = episode(None, a, b, 8, scripted=True)
res["scripted_existence_check_n8"] = float(r.mean()); print("scripted", res["scripted_existence_check_n8"], flush=True)
for seed in [int(x) for x in sys.argv[1:]]:
    torch.manual_seed(seed); rng = random.Random(10000 + seed); pol = Policy(); opt = torch.optim.Adam(pol.parameters(), 3e-3)
    curve = []; t0 = time.time()
    for it in range(3000):
        n = rng.choice([2, 3, 4])
        if it % 50 == 0:                       # refresh failure buffer: greedy failures + fixed shortcut-discriminating instances
            buf = {}
            for nn_ in (2, 3, 4):
                ca, cb = sample(rng, nn_, 2048); g = greedy_answers(pol, ca, cb, nn_)
                fail = [(x, y) for x, y, z in zip(ca, cb, g) if z != x * y]
                disc = [(x, y) for x, y in zip(ca, cb) if any(fh(x, y) != x * y for fh in SHORT.values())]
                buf[nn_] = fail + disc
        a, b = sample(rng, n, 128); pick = [buf[n][rng.randrange(len(buf[n]))] for _ in range(128)]
        a = a + [p[0] for p in pick]; b = b + [p[1] for p in pick]
        r, logp, ent = episode(pol, a, b, n)
        loss = -((r - r.mean()) * logp).mean() - 0.01 * ent.mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0:
            curve.append([it, float(r.mean())]); print(seed, it, f"{float(r.mean()):.3f}", f"{time.time()-t0:.0f}s", flush=True)
    res[f"seed{seed}"] = dict(curve=curve, greedy_eval=evaluate(pol, seed), shortcut_agreement=shortcut_agreement(pol, seed), seconds=time.time() - t0)
    torch.save(pol.state_dict(), OUT / f"stage3a2_policy_seed{seed}.pt")
    trace = []                                             # greedy program on 4 instances at n=4 (actions as names)
    with torch.no_grad():
        a, b = [3, 5, 15, 9], [7, 2, 13, 0]; Rg = init_regs(a, b, 4); hdn = torch.zeros(4, 64); prev = torch.zeros(4, len(OPS) + 3 * NR)
        alive = torch.ones(4, dtype=torch.bool)
        for t in range(20):
            lg, hdn = pol(torch.cat([observe(Rg), prev], 1), hdn); act = torch.stack([l.argmax(-1) for l in lg], 1)
            trace.append([f"{OPS[int(x[0])]} R{int(x[1])},R{int(x[2])},R{int(x[3])}" if al else "-" for x, al in zip(act, alive)])
            Rg = apply(Rg, act, alive); alive = alive & (act[:, 0] != OPS.index("HALT"))
            prev = torch.cat([nn.functional.one_hot(act[:, 0], len(OPS))] + [nn.functional.one_hot(act[:, i], NR) for i in (1, 2, 3)], 1).float()
            if not alive.any(): break
    res[f"seed{seed}"]["greedy_trace_n4"] = dict(a=a, b=b, steps=trace, outputs=BN.from_bits(Rg[:, 2]))
    print(seed, res[f"seed{seed}"]["greedy_eval"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"stage3a2_seed{seed}.json").write_text(json.dumps(res, indent=1))
