"""UNI01-Q0 post-hoc supplement S1 (NOT a registered criterion).

Separates mechanism from construction generalization: every Q-criterion panel is rebuilt
with TRAINING constructions and UNSEEN names (dev name pool, fresh seeds), and evaluated on
the deterministic replay of the Run-1 Phase-A state and on both Phase-B arms.
"""
import json, os
from episodes import Gen, Names, lexicon
from model import Reader
from run import eval_panel, abl_detail, rev_detail, train, SEED, MAX_A, MAX_B, BATCH
import run

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "supplement_s1")
os.makedirs(OUT, exist_ok=True)
run.say = lambda *a: None


def main():
    lex = lexicon(); names = Names(SEED + 100, lex)

    def panel(kind, fam="A", seed=0, n=200):
        g = Gen(20_000 + seed, names)
        return [g.episode(kind, "dev", fam) for _ in range(n)]

    # identical construction to run.py so Phase A replays the Run-1 state exactly
    def rpanel(kind, split, fam="A", seed=0, n=200):
        g = Gen(10_000 + seed, names); return [g.episode(kind, split, fam) for _ in range(n)]
    devA = rpanel("simple", "dev", seed=1, n=40) + rpanel("comp", "dev", seed=2, n=40) + \
        rpanel("rev", "dev", seed=3, n=40) + rpanel("abl", "dev", seed=4, n=40)
    devB = rpanel("simple", "dev", "B", seed=5, n=40) + rpanel("comp", "dev", "B", seed=6, n=40)
    gateA = lambda r: {"devA": eval_panel(r, devA)[0]["rate"]}
    gateAB = lambda r: {"devA": eval_panel(r, devA)[0]["rate"], "devB": eval_panel(r, devB)[0]["rate"]}
    P = {k: panel(k, seed=i) for i, k in enumerate(("simple", "comp", "rev", "abl", "unk"))}
    P["B"] = panel("simple", "B", seed=10, n=100) + panel("comp", "B", seed=11, n=100)

    reader = Reader(SEED)
    gtrain = Gen(SEED + 1, names)
    train(reader, gtrain, ["A"], MAX_A, gateA, "A")
    import copy
    snapA = copy.deepcopy(reader)

    def measure(r, **kw):
        m = {}
        for k, ep in P.items():
            mm, res = eval_panel(r, ep, **kw)
            m[k] = {"correct": mm["correct"], "episodes": mm["episodes"]}
            if k == "rev": m[k]["detail"] = rev_detail(res)
            if k == "abl": m[k]["detail"] = abl_detail(res)
        return m

    R = {"phaseA": measure(reader), "controls": {}}
    for nm, kw in (("C-noinv", {"invalidate": False}), ("C-snap", {"binding": "snap"})):
        R["controls"][nm] = {k: v for k, v in measure(reader, **kw).items() if k in ("rev", "abl")}
    for arm, rep in (("replay", 0.5), ("plain", None)):
        r = copy.deepcopy(snapA)
        train(r, Gen(SEED + 2, names), ["B"], r.updates + MAX_B, gateAB, arm, rep)
        R["phaseB_" + arm] = measure(r)
    for k, v in R.items():
        print(k, json.dumps(v))
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
