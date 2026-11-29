"""IM01 Stage 2E: strategy construction from 12 examples (addendum 2E-1). Arms (a) supplied, (b) enumerative,
(c) observation-guided. Constructed programs are executed on held-out examples by IM-P v3 and IM-T v5 (ROM v2 evaluator)."""
import inspect, json, math, random, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import account as AC, bench as BN, cells as CE, construct as CO, expr as EX, project as PJ
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage2"; MOD = Path(__file__).parent / "models"
V = lambda i: ("VAR", i); A, B, Mv = V(0), V(1), V(2); N = lambda c: ("NUM", c)
IN = [  # name, python function, supplied expression
    ("a+b", lambda a, b, m: a + b, ("ADD", A, B)),
    ("a*b", lambda a, b, m: a * b, ("MUL", A, B)),
    ("a-b", lambda a, b, m: a - b, ("SUB", A, B)),
    ("max(a,b)", lambda a, b, m: max(a, b), ("MAX", A, B)),
    ("abs(a-b)", lambda a, b, m: abs(a - b), ("ABS", ("SUB", A, B))),
    ("(a+b) mod m", lambda a, b, m: (a + b) % m, ("MOD", ("ADD", A, B), Mv)),
    ("(a*b) mod m", lambda a, b, m: (a * b) % m, ("MOD", ("MUL", A, B), Mv)),
    ("a*a+b", lambda a, b, m: a * a + b, ("ADD", ("MUL", A, A), B)),
    ("(a+1)*(b+1)", lambda a, b, m: (a + 1) * (b + 1), ("MUL", ("ADD", A, N(1)), ("ADD", B, N(1)))),
    ("min(a,b)*2", lambda a, b, m: min(a, b) * 2, ("MUL", ("MIN", A, B), N(2))),
    ("abs(a)+abs(b)", lambda a, b, m: abs(a) + abs(b), ("ADD", ("ABS", A), ("ABS", B))),
    ("max(a,b)-min(a,b)", lambda a, b, m: max(a, b) - min(a, b), ("SUB", ("MAX", A, B), ("MIN", A, B))),
    ("(a*a) mod m", lambda a, b, m: (a * a) % m, ("MOD", ("MUL", A, A), Mv)),
    ("(a-b)*(a+b)", lambda a, b, m: (a - b) * (a + b), ("MUL", ("SUB", A, B), ("ADD", A, B))),
    ("(a*b+1) mod m", lambda a, b, m: (a * b + 1) % m, ("MOD", ("ADD", ("MUL", A, B), N(1)), Mv)),
    ("max(abs a,abs b) mod m", lambda a, b, m: max(abs(a), abs(b)) % m, ("MOD", ("MAX", ("ABS", A), ("ABS", B)), Mv)),
]
OUTSIDE = [
    ("a//2", lambda a, b, m: a // 2), ("a//b", lambda a, b, m: a // b), ("gcd(|a|,|b|)", lambda a, b, m: math.gcd(abs(a), abs(b))),
    ("a xor b", lambda a, b, m: a ^ b), ("popcount(|a|)", lambda a, b, m: bin(abs(a)).count("1")),
    ("isqrt(|a|)", lambda a, b, m: math.isqrt(abs(a))), ("a and b", lambda a, b, m: a & b),
    ("collatz(a)", lambda a, b, m: a // 2 if a % 2 == 0 else 3 * a + 1),
]


def inputs(seed, n, nonzero_b=False):
    rng = random.Random(seed); a, b, m = [], [], []
    while len(a) < n:
        x, y, z = rng.randint(-16, 16), rng.randint(-16, 16), rng.randint(1, 9)
        if nonzero_b and y == 0: continue
        a.append(x); b.append(y); m.append(z)
    return a, b, m


def load_t():
    sd3 = torch.load(MOD / "IM-T.v3.pt"); base = RS.make_cell("T1b", (32, 2), 0)
    base.load_state_dict({k[5:]: v for k, v in sd3.items() if k.startswith("base.")}); return PJ.ProjectedCell(base, sd3["codebook"])


MODELS = {"IM-P.v3": CE.ProgrammedCell(), "IM-T.v5": load_t()}


def heldout(expr, fn, seed, nzb):
    a, b, m = inputs(seed, 256, nzb); out = {}
    env = {0: BN.to_bits(a, 8), 1: BN.to_bits(b, 8), 2: BN.to_bits(m, 8)}
    for name, cell in MODELS.items():
        ex = EX.ExprExecutor(cell); val, und = ex.evaluate(EX.compile_tokens(expr), env)
        got = BN.from_bits(val); und = und.round().long().tolist()
        out[name] = sum(int(u == 0 and g == fn(x, y, z)) for g, u, x, y, z in zip(got, und, a, b, m))
    return out


res = dict(targets={}, pools={}); t_all = time.time()
pools = {}
for key, nzb in (("default", False), ("nonzero_b", True)):
    a, b, m = inputs(10001 if not nzb else 10002, 12, nzb)
    eng = CO.Engine(CE.ProgrammedCell()); t0 = time.time(); idx, pool, gen = CO.enumerate_pool(eng, a, b, m, 7)
    pools[key] = dict(a=a, b=b, m=m, idx=idx, pool=pool, gen=gen, eng=eng)
    res["pools"][key] = dict(generated=gen, distinct=len(idx), gen_at_size=eng.gen_at_size, cell_evals=eng.m.cell_evals, seconds=time.time() - t0)
    print("pool", key, res["pools"][key], flush=True)
for ti, (name, fn, *sup) in enumerate([(n, f, e) for n, f, e in IN] + [(n, f) for n, f in OUTSIDE]):
    inside = ti < len(IN); nzb = name == "a//b"; P = pools["nonzero_b" if nzb else "default"]; a, b, m = P["a"], P["b"], P["m"]
    f = tuple(fn(x, y, z) for x, y, z in zip(a, b, m)); r = dict(in_grammar=inside); seed = 30000 + ti
    if inside:
        r["a_supplied"] = dict(expr=repr(sup[0]), heldout=heldout(sup[0], fn, seed, nzb))
    # (b)
    hit = P["idx"].get(f)
    if hit and hit[1] <= 7:
        e, s, ordinal = hit; r["b_enumerative"] = dict(expr=repr(e), size=s, candidates=ordinal, heldout=heldout(e, fn, seed, nzb))
    else: r["b_enumerative"] = dict(expr=None, abstain=True, candidates=P["gen"])
    # (c)
    eng = CO.Engine(CE.ProgrammedCell()); small = {s: v for s, v in P["pool"].items() if s <= 5}
    e, extra, s, rule = CO.guided(eng, small, None, f, {0: a, 1: b, 2: m}, 5)
    cand = P["eng"].gen_at_size.get(s, 6) + extra
    r["c_guided"] = dict(expr=repr(e) if e else None, abstain=e is None, rule=rule, pool_size_reached=s, size=CO.size_of(e) if e else None,
                         candidates=cand, inversion_candidates=extra, heldout=heldout(e, fn, seed, nzb) if e else None)
    res["targets"][name] = r; print(name, json.dumps(r)[:400], flush=True)
res["generator_source_bytes"] = AC._minified_bytes(inspect.getsource(CO)); res["seconds"] = time.time() - t_all
OUT.mkdir(parents=True, exist_ok=True); (OUT / "stage2e.json").write_text(json.dumps(res, indent=1, default=str))
