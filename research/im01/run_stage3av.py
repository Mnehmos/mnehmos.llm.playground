"""IM01 Stage 3A-V (3A-1 with confirmation queries; derived from run_stage3a1.py): active queries for construction vs passive control (registration IM01_STAGE3_REGISTRATION.md §3A-1).
Usage: python run_stage3a1.py pool default|nonzero_b   (build + save pool)   |   python run_stage3a1.py run   (targets)"""
import json, pickle, random, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import bench as BN, cells as CE, construct as CO, expr as EX, project as PJ, targets2e as TG
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage3"; OUT.mkdir(parents=True, exist_ok=True); MOD = Path(__file__).parent / "models"
NSEED, NPROBE, BUDGET, TOPK = 4, 72, 12, 64


def draw(seed, n, nzb):
    rng = random.Random(seed); a, b, m = [], [], []
    while len(a) < n:
        x, y, z = rng.randint(-16, 16), rng.randint(-16, 16), rng.randint(1, 9)
        if nzb and y == 0: continue
        a.append(x); b.append(y); m.append(z)
    return a, b, m


def inputs(nzb):
    s = draw(10104 if nzb else 10102, NSEED, nzb); p = draw(10103 if nzb else 10101, NPROBE, nzb)
    return tuple(s[i] + p[i] for i in range(3))          # first NSEED = seeds, rest = probes


if sys.argv[1] == "pool":
    key = sys.argv[2]; a, b, m = inputs(key == "nonzero_b"); eng = CO.Engine(CE.ProgrammedCell()); t0 = time.time()
    idx, pool, gen = CO.enumerate_pool(eng, a, b, m, 7)
    items = sorted(((s, o, e, v) for v, (e, s, o) in idx.items()), key=lambda t: (t[0], t[1]))
    pickle.dump(dict(a=a, b=b, m=m, sizes=[t[0] for t in items], ordinals=[t[1] for t in items], exprs=[t[2] for t in items],
                     values=torch.tensor([t[3] for t in items], dtype=torch.long), generated=gen, gen_at_size=eng.gen_at_size,
                     cell_evals=eng.m.cell_evals, seconds=time.time() - t0), open(OUT / f"pool3a1_{key}.pkl", "wb"))
    print("pool", key, "generated", gen, "distinct", len(items), "cell_evals", eng.m.cell_evals, f"{time.time()-t0:.0f}s", flush=True)
    sys.exit()


def load_t():
    sd3 = torch.load(MOD / "IM-T.v3.pt"); base = RS.make_cell("T1b", (32, 2), 0)
    base.load_state_dict({k[5:]: v for k, v in sd3.items() if k.startswith("base.")}); return PJ.ProjectedCell(base, sd3["codebook"])


MODELS = {"IM-P.v3": CE.ProgrammedCell(), "IM-T.v5": load_t()}


def heldout(expr, fn, seed, nzb):      # identical to run_stage2e.heldout
    rng = random.Random(seed); a, b, m = [], [], []
    while len(a) < 256:
        x, y, z = rng.randint(-16, 16), rng.randint(-16, 16), rng.randint(1, 9)
        if nzb and y == 0: continue
        a.append(x); b.append(y); m.append(z)
    env = {0: BN.to_bits(a, 8), 1: BN.to_bits(b, 8), 2: BN.to_bits(m, 8)}; out = {}
    for name, cell in MODELS.items():
        ex = EX.ExprExecutor(cell); val, und = ex.evaluate(EX.compile_tokens(expr), env)
        got = BN.from_bits(val); und = und.round().long().tolist()
        out[name] = sum(int(u == 0 and g == fn(x, y, z)) for g, u, x, y, z in zip(got, und, a, b, m))
    return out


def active(P, f):
    revealed = list(range(NSEED)); V = P["values"]; queries = []
    while True:
        cons = (V[:, revealed] == torch.tensor([f[i] for i in revealed])).all(1).nonzero().flatten()
        if len(cons) == 0: return None, queries, "abstain"
        if len(cons) == 1:
            k = int(cons[0]); rng = random.Random(44000 + TI[0]); un = [j for j in range(NSEED, NSEED + NPROBE) if j not in revealed]
            conf = rng.sample(un, min(4, len(un))); queries += conf
            return (k, queries, "unique+confirmed") if all(int(V[k, j]) == f[j] for j in conf) else (None, queries, "abstain: confirmation failed")
        if len(queries) >= BUDGET: return int(cons[0]), queries, "budget"
        top = V[cons[:TOPK]]; un = [j for j in range(NSEED, NSEED + NPROBE) if j not in revealed]
        score = [len(set(top[:, j].tolist())) for j in un]; j = un[max(range(len(un)), key=lambda k: (score[k], -k))]
        revealed.append(j); queries.append(j)


def passive(P, f):
    revealed = list(range(NSEED)) + list(range(NSEED, NSEED + BUDGET)); V = P["values"]
    cons = (V[:, revealed] == torch.tensor([f[i] for i in revealed])).all(1).nonzero().flatten()
    return (int(cons[0]) if len(cons) else None), len(cons)


pools = {k: pickle.load(open(OUT / f"pool3a1_{k}.pkl", "rb")) for k in ("default", "nonzero_b")}
res = dict(pools={k: dict(generated=v["generated"], distinct=len(v["exprs"]), cell_evals=v["cell_evals"], seconds=v["seconds"],
                          gen_at_size=v["gen_at_size"]) for k, v in pools.items()}, targets={})
allt = [(n, f, True) for n, f, e in TG.IN] + [(n, f, False) for n, f in TG.OUTSIDE]
TI = [0]
for ti, (name, fn, inside) in enumerate(allt):
    TI[0] = ti
    nzb = name == "a//b"; P = pools["nonzero_b" if nzb else "default"]; f = [fn(x, y, z) for x, y, z in zip(P["a"], P["b"], P["m"])]
    seed = 30000 + ti; r = dict(in_grammar=inside)
    k, q, why = active(P, f)
    r["active"] = dict(expr=repr(P["exprs"][k]) if k is not None else None, size=P["sizes"][k] if k is not None else None, queries=len(q),
                       query_indices=q, stop=why, candidates=(P["ordinals"][k] if k is not None else P["generated"]),
                       heldout=heldout(P["exprs"][k], fn, seed, nzb) if k is not None else None)
    k2, nc = passive(P, f)
    r["passive"] = dict(expr=repr(P["exprs"][k2]) if k2 is not None else None, consistent=nc,
                        heldout=heldout(P["exprs"][k2], fn, seed, nzb) if k2 is not None else None)
    res["targets"][name] = r; print(name, json.dumps(r)[:330], flush=True)
(OUT / "stage3a1_confirm.json").write_text(json.dumps(res, indent=1, default=str))
