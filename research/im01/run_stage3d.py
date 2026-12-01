"""IM01 Stage 3D: active-query construction in G+ = G + {GCD, POPC} (discovered procedures as primitives); registration §3D."""
import json, math, random, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import cells as CE, construct as CO, construct3d as C3, project as PJ
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage3"; MOD = Path(__file__).parent / "models"
NSEED, NPROBE, BUDGET, TOPK = 4, 72, 12, 64
P = lambda x: bin(abs(x)).count("1"); G = lambda x, y: math.gcd(abs(x), abs(y))
TARGETS = [("gcd(|a|,|b|)", lambda a, b, m: G(a, b), True), ("popcount(|a|)", lambda a, b, m: P(a), True),
           ("gcd(|a|,|b|) mod m", lambda a, b, m: G(a, b) % m, True), ("popc(a)+popc(b)", lambda a, b, m: P(a) + P(b), True),
           ("gcd(|a|,m)", lambda a, b, m: G(a, m), True), ("popcount(|a*b|)", lambda a, b, m: P(a * b), True),
           ("max(gcd,popc(b))", lambda a, b, m: max(G(a, b), P(b)), True),
           ("a xor b", lambda a, b, m: a ^ b, False), ("isqrt(|a|)", lambda a, b, m: math.isqrt(abs(a)), False),
           ("a//2", lambda a, b, m: a // 2, False), ("collatz(a)", lambda a, b, m: a // 2 if a % 2 == 0 else 3 * a + 1, False)]


def draw(seed, n):
    rng = random.Random(seed); return [(rng.randint(-16, 16), rng.randint(-16, 16), rng.randint(1, 9)) for _ in range(n)]


inp = draw(10102, NSEED) + draw(10101, NPROBE); a, b, m = (list(t) for t in zip(*inp))   # identical inputs to 3A-1 (default)
cell = CE.ProgrammedCell(); eng = C3.Engine3D(cell); t0 = time.time()
idx, pool, gen = CO.enumerate_pool(eng, a, b, m, 5, binops=CO.BINOPS + ["GCD"], unops=["ABS", "POPC"])
items = sorted(((s, o, e, v) for v, (e, s, o) in idx.items()), key=lambda t: (t[0], t[1]))
sizes = [t[0] for t in items]; ords = [t[1] for t in items]; exprs = [t[2] for t in items]; V = torch.tensor([t[3] for t in items], dtype=torch.long)
res = dict(pool=dict(generated=gen, distinct=len(items), cell_evals=eng.m.cell_evals, procedure_cell_evals=eng.proc_evals,
                     seconds=time.time() - t0, gen_at_size=eng.gen_at_size), targets={})
print("pool", res["pool"], flush=True)


CONFIRM = "--confirm" in sys.argv


def active(f, ti=0):
    revealed = list(range(NSEED)); q = []
    while True:
        cons = (V[:, revealed] == torch.tensor([f[i] for i in revealed])).all(1).nonzero().flatten()
        if len(cons) == 0: return None, q, "abstain"
        if len(cons) == 1:
            if not CONFIRM: return int(cons[0]), q, "unique"
            k = int(cons[0]); rng = random.Random(44000 + ti); un = [j for j in range(NSEED, NSEED + NPROBE) if j not in revealed]
            conf = rng.sample(un, min(4, len(un))); q += conf
            return (k, q, "unique+confirmed") if all(int(V[k, j]) == f[j] for j in conf) else (None, q, "abstain: confirmation failed")
        if len(q) >= BUDGET: return int(cons[0]), q, "budget"
        top = V[cons[:TOPK]]; un = [j for j in range(NSEED, NSEED + NPROBE) if j not in revealed]
        sc = [len(set(top[:, j].tolist())) for j in un]; j = un[max(range(len(un)), key=lambda k: (sc[k], -k))]
        revealed.append(j); q.append(j)


def load_t():
    sd3 = torch.load(MOD / "IM-T.v3.pt"); base = RS.make_cell("T1b", (32, 2), 0)
    base.load_state_dict({k[5:]: v for k, v in sd3.items() if k.startswith("base.")}); return PJ.ProjectedCell(base, sd3["codebook"])


CELLS = {"IM-P.v3": CE.ProgrammedCell(), "IM-T.v5": load_t()}
for ti, (name, fn, inside) in enumerate(TARGETS):
    f = [fn(x, y, z) for x, y, z in inp]; k, q, why = active(f, ti); r = dict(reachable_in_Gplus=inside, queries=len(q), stop=why)
    if k is not None:
        e = exprs[k]; r.update(expr=repr(e), size=sizes[k], candidates=ords[k])
        ho = draw(33000 + ti, 256); ha, hb, hm = zip(*ho); r["heldout"] = {}
        for cn, c in CELLS.items():
            got, und, ev = C3.run_program(c, e, ha, hb, hm)
            r["heldout"][cn] = sum(int(u == 0 and g == fn(x, y, z)) for g, u, x, y, z in zip(got, und, ha, hb, hm))
    else: r.update(expr=None, candidates=gen)
    res["targets"][name] = r; print(name, json.dumps(r), flush=True)
(OUT / ("stage3d_confirm.json" if CONFIRM else "stage3d.json")).write_text(json.dumps(res, indent=1, default=str))
