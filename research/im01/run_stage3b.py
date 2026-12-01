"""IM01 Stage 3B/3C: recurrence discovery + falsification + native integration (registration IM01_STAGE3_REGISTRATION.md §3B).
Usage: python run_stage3b.py TARGET [TARGET ...]   -> runs/stage3/stage3b_<target>.json"""
import json, math, random, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import bench as BN, cells as CE, construct as CO, discover as DI, project as PJ
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage3"; OUT.mkdir(parents=True, exist_ok=True); MOD = Path(__file__).parent / "models"


def fib(n):
    a, b = 0, 1
    for _ in range(n): a, b = b, a + b
    return a


T = {"mul": lambda a, b, m: a * b, "popcount": lambda a, b, m: bin(b).count("1"), "parity": lambda a, b, m: bin(b).count("1") % 2,
     "ident": lambda a, b, m: b, "mulmod": lambda a, b, m: (a * b) % m, "gcd": lambda a, b, m: math.gcd(a, b),
     "tri": lambda a, b, m: b * (b + 1) // 2, "fact": lambda a, b, m: math.factorial(b), "pow": lambda a, b, m: a ** b,
     "pow2": lambda a, b, m: 2 ** b, "sq": lambda a, b, m: b * b,
     "fib": lambda a, b, m: fib(b), "isqrt": lambda a, b, m: math.isqrt(b), "div3": lambda a, b, m: b // 3}
CONTROLS = {"fib", "isqrt", "div3"}


def draw(schema, rng, n, purpose):
    out = []
    while len(out) < n:
        m = rng.randint(1, 9)
        if schema == "S1": a, b = rng.randint(-16, 16), rng.randint(0, 63 if purpose == "rows" else 127)
        elif schema == "S2": a, b = rng.randint(0, 63 if purpose == "rows" else 127), rng.randint(0, 63 if purpose == "rows" else 127)
        else: a, b = rng.randint(-5, 5) if purpose == "rows" else rng.randint(-16, 16), rng.randint(1, 7) if purpose == "rows" else rng.randint(0, 15)
        if purpose == "rows" and schema != "S1" and b == 0: continue
        out.append((a, b, m))
    return out


def execute(cell, rom, labels, name, schema, inputs, wb):
    a, b, m = zip(*inputs)
    env = {1: BN.to_bits(list(a), 8 if schema != "S2" else wb), 5: BN.to_bits(list(b), wb), 3: BN.to_bits(list(m), 8)}
    ex = DI.ProcExecutor(cell, rom, labels); val, und = ex.run_proc(name, env)
    return BN.from_bits(val), und.round().long().tolist(), ex


def discover(tname, f, schema, seed):
    rng = random.Random(seed); log = []; cand = 0; eng = CO.Engine(CE.ProgrammedCell()); t0 = time.time()
    rec_in = draw(schema, rng, 8, "rows"); base_in = [(a, 0, m) for a, _, m in draw(schema, rng, 4, "rows")]
    cell = CE.ProgrammedCell()
    for rnd in range(1, 5):
        bc, by, bq = DI.base_rows(schema, f, base_in); rc, ry, rq = DI.rows_for(schema, f, rec_in)
        c, g1 = DI.smallest_consistent(eng, bc, by, 3); g, g2 = DI.smallest_consistent(eng, rc, ry, 7, require_x=REQUIRE_X); cand += g1 + g2
        entry = dict(round=rnd, rows=len(ry), base_rows=len(by), c=repr(c), g=repr(g))
        if c is None or g is None:
            entry["result"] = "no consistent (c, g)"; log.append(entry)
            return dict(schema=schema, accepted=False, rounds=log, queries=bq + rq + 32 * (rnd - 1), candidates=cand, cell_evals=eng.m.cell_evals, seconds=time.time() - t0)
        name = f"P_{tname}_{schema}"; rom, labels = DI.build_rom([DI.template(schema, name, c, g)])
        ver = draw(schema, rng, 32, "verify"); wb = 5 if schema == "S3" else 8
        got, und, ex = execute(cell, rom, labels, name, schema, ver, wb); cell_ev = ex.m.cell_evals
        bad = [inp for inp, gg, u in zip(ver, got, und) if u or gg != f(*inp)]
        entry.update(verified_on=32, mismatches=len(bad), verify_cell_evals=cell_ev); log.append(entry)
        if not bad:
            return dict(schema=schema, accepted=True, c=c, g=g, rounds=log, queries=bq + rq + 32 * rnd, candidates=cand,
                        cell_evals=eng.m.cell_evals, seconds=time.time() - t0, rom_added=len(rom) - 339)
        for inp in bad[:4]:                     # counterexamples -> observation rows along the descent chain + base rows
            rec_in += DI.chain(schema, *inp); base_in.append((inp[0], 0, inp[2]))
    return dict(schema=schema, accepted=False, rounds=log, queries=bq + rq + 32 * 4, candidates=cand, cell_evals=eng.m.cell_evals,
                seconds=time.time() - t0, result="not verified after 4 rounds")


def load_t():
    sd3 = torch.load(MOD / "IM-T.v3.pt"); base = RS.make_cell("T1b", (32, 2), 0)
    base.load_state_dict({k[5:]: v for k, v in sd3.items() if k.startswith("base.")}); return PJ.ProjectedCell(base, sd3["codebook"])


def heldout(tname, f, schema, c, g, ti):
    name = f"P_{tname}_{schema}"; rom, labels = DI.build_rom([DI.template(schema, name, c, g)]); out = {}
    widths = (6,) if schema == "S3" else (8, 16, 32)
    for W in widths:
        rng = random.Random(30000 + 100 * ti + W); inp = []
        for _ in range(256):
            m = rng.randint(1, 9)
            if schema == "S1": inp.append((rng.randint(-16, 16), rng.randint(0, (1 << (W - 1)) - 1), m))
            elif schema == "S2": inp.append((rng.randint(0, (1 << (W - 1)) - 1), rng.randint(0, (1 << (W - 1)) - 1), m))
            else: inp.append((rng.randint(-16, 16), rng.randint(0, 31), m))
        for mname, cell in (("IM-P.v3", CE.ProgrammedCell()), ("IM-T.v5", load_t())):
            t0 = time.time(); got, und, ex = execute(cell, rom, labels, name, schema, inp, W)
            out[f"{mname}|{W}"] = dict(correct=sum(int(u == 0 and gg == f(*x)) for gg, u, x in zip(got, und, inp)), n=256,
                                      cell_evals_per_row=ex.m.cell_evals / 256, seconds=time.time() - t0)
            print("  heldout", tname, mname, W, out[f"{mname}|{W}"]["correct"], flush=True)
    return out, len(rom) - 339


REQUIRE_X = "--require-x" in sys.argv
for tname in [t for t in sys.argv[1:] if not t.startswith("--")]:
    f = T[tname]; ti = list(T).index(tname); res = dict(target=tname, control=tname in CONTROLS, require_x=REQUIRE_X, attempts=[])
    for si, schema in enumerate(("S1", "S2", "S3")):
        r = discover(tname, f, schema, 10500 + 10 * ti + si); res["attempts"].append(r)
        print(tname, schema, "accepted" if r["accepted"] else "rejected", r.get("c"), r.get("g"), "rounds", len(r["rounds"]), flush=True)
        if r["accepted"]:
            res["accepted_schema"] = schema; res["c"] = repr(r["c"]); res["g"] = repr(r["g"])
            res["heldout"], res["rom_instructions_added"] = heldout(tname, f, schema, r["c"], r["g"], ti); break
    res["abstained"] = "accepted_schema" not in res
    (OUT / (f"stage3bR_{tname}.json" if REQUIRE_X else f"stage3b_{tname}.json")).write_text(json.dumps(res, indent=1, default=str))
