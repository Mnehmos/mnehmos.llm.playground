"""UNI01-ANLU Amendment 9 (revised) runner: one supervised boundary (25 updates) per invocation.

    NLTK_DATA=... python run_a9.py <arm> <t> [--seed s]

Arms are registered in REGISTRATION_A9.md §3 (ARMS below is that table). t = 0 loads the
experimental checkpoint anlu_o_b068 (the Stage O lineage at b68), inserts the arm's parameters
function-preservingly, and measures. Each t >= 1 trains 25 updates and measures. State: .tmp/a9/
<arm>_s<seed>/b<t>.pkl; results: results/a9/<arm>_s<seed>/b<t>.json.
"""
import json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io                                           # noqa: E402
import onto2                                              # noqa: E402
from onto2 import Onto2, nrm                              # noqa: E402
from a9lex import load_lex2                               # noqa: E402
import a9qual                                             # noqa: E402

UPD, PARENT, START = 25, "q1_b100", ("canonical", 68)
PARENT_KEYS = ["E", "W1", "Wi", "Wr", "Wt", "Wv", "Wve", "b1", "bi", "br", "bt", "bv"]
BASE = {"ctx": "wn", "rel": "bilinear", "K": 3, "H2": 0, "factor": False, "keep": False}
ARMS = {
    # screen, tier A: one change to the baseline
    "B": {},
    "I1": {"ctx": "semcor"},
    "I2": {"rel": "concept"},
    "I6": {"keep": True},
    # screen, tier B: one change to B+I1 (representation questions need sense learning under way)
    "I1+I3": {"ctx": "semcor", "K": 6},
    "I1+I4": {"ctx": "semcor", "H2": 64},
    "I1+I5": {"ctx": "semcor", "factor": True},
    # A9.2 (REGISTRATION_A9.md §9): within-word sense contrast, sense-balanced sampling
    "I7": {"wsense": True},
    "I1+I7": {"ctx": "semcor", "wsense": True},
    "I1+I7+bal": {"ctx": "semcor", "wsense": True, "sbal": True},
}
W = {"type": 0.5, "id": 0.5, "def": 1.0, "syn": 0.5, "eq": 0.5, "sense": 1.0,
     "isa": 1.0, "ant": 0.5, "part": 0.5, "attr": 0.5, "keep": 1.0, "orth": 0.1, "conv": 1.0}


def load_proj():
    B = pickle.load(open(os.path.join(HERE, "..", "q2", ".c5_tmp", "blocks.pkl"), "rb"))
    return {k: Q for k, (i, n, Q) in zip(PARENT_KEYS, B) if Q is not None}


def arm_cfg(arm):
    if arm in ARMS:
        return dict(BASE, **ARMS[arm])
    path = os.path.join(HERE, "results", "a9", "lineage_cfg.json")   # phase 2 (registered later)
    L = json.load(open(path))
    return dict(BASE, **L[arm])


def teacher(r, lx, cfg):
    o = Onto2(r, lx, cfg, 0)
    w_idx = sorted(lx.t1w); d_idx = sorted(c for c in lx.t1c if c not in lx.HD and lx.lemmas[c])
    trw = o.words_alone(w_idx); Zw = nrm(o.zh(trw, np.arange(len(w_idx))))[0]
    trd = o.trunk([lx.defs[c] for c in d_idx]); Zd = nrm(o.zdef(trd))[0]
    return {"w_idx": w_idx, "Zw": Zw, "d_idx": d_idx, "Zd": Zd}


def train(r, lx, cs, gen, cfg, proj, seed, upd=UPD):
    o = Onto2(r, lx, cfg, 100000 * seed + 1000 + cs["t"], teacher=cs.get("teacher"))
    w, rho = dict(cs["w"]), cs["rho"]
    cost = {"updates": 0, "items": 0, "replay_sentences": 0, "protection_projections": 0}
    losses = {}

    def add(k, v):
        losses[k] = losses.get(k, 0.0) + v / upd
    for _ in range(upd):
        g = {}
        if cfg.get("conv"):
            add("conv", o.obj_conv(g, w["conv"], n=cs.get("conv_n", 64))); cost["items"] += cs.get("conv_n", 64)
        else:
            add("type_id", o.obj_type_id(g, w["type"], w["id"], rho)); cost["items"] += 192
            for k, f in (("def", o.obj_def), ("syn", o.obj_syn), ("eq", o.obj_eq), ("sense", o.obj_sense)):
                if w.get(k):
                    add(k, f(g, w[k], rho)); cost["items"] += 64
            for rel in ("isa", "ant", "part", "attr"):
                if w.get(rel):
                    add(rel, o.obj_rel(g, w[rel], rho, rel, n=64 if rel == "isa" else 32)); cost["items"] += 64 if rel == "isa" else 32
            if cfg.get("keep") and w.get("keep"):
                add("keep", o.obj_keep(g, w["keep"], rho)); cost["items"] += 128
            if cfg.get("factor") and w.get("orth"):
                add("orth", o.obj_orth(g, w["orth"]))
        b = gen.train_sentences(64, ["A", "B"]); cost["replay_sentences"] += 64
        for k, v in onto2.replay_grad(r, b, set(PARENT_KEYS)).items():
            if cfg.get("frozen") and k in ("E", "W1", "b1"):
                continue
            g[k] = g.get(k, 0) + v
        if cfg.get("frozen"):
            for k in ("E", "W1", "b1", "W1x", "W2", "b2"):
                g.pop(k, None)
        adam(r, g, proj=proj); cost["updates"] += 1; cost["protection_projections"] += 1
    return losses, cost


def adam(r, g, lr=3e-3, proj=None):
    o = r.opt; o["t"] += 1
    b1, b2, eps = 0.9, 0.999, 1e-8
    for k, gk in g.items():
        o["m"][k] = b1 * o["m"][k] + (1 - b1) * gk
        o["v"][k] = b2 * o["v"][k] + (1 - b2) * gk ** 2
        mh = o["m"][k] / (1 - b1 ** o["t"]); vh = o["v"][k] / (1 - b2 ** o["t"])
        d = -lr * mh / (np.sqrt(vh) + eps)
        if proj is not None and k in proj:
            Q = proj[k]; f = d.ravel()
            d = (f - (Q @ (Q.T @ f.astype(np.float32))).astype(np.float64)).reshape(d.shape)
        r.p[k] = r.p[k] + d
    r.updates += 1


def main():
    arm, t = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    T0 = time.time()
    name = f"{arm}_s{seed}"
    tmp = os.path.join(HERE, ".tmp", "a9", name); os.makedirs(tmp, exist_ok=True)
    resd = os.path.join(HERE, "results", "a9", name); os.makedirs(resd, exist_ok=True)
    import c5
    cfg = arm_cfg(arm)
    lx = load_lex2(shuffle=cfg.get("shuffle", False)); lx.rel_sets(cfg.get("rel") == "concept")
    elx = load_lex2() if cfg.get("shuffle") else lx           # evaluation always against the true dictionary
    if elx is not lx:
        elx.rel_sets(cfg.get("rel") == "concept")
    st0 = state_io.load(os.path.join(HERE, "..", "state", PARENT)); d0 = st0.digest()
    meas = c5.Meas(st0.theta)
    proj = load_proj()
    if t == 0:
        src = os.path.join(HERE, ".tmp", START[0], f"b{START[1]}.pkl")
        r, cs68, gen = pickle.load(open(src, "rb"))
        added = onto2.insert(r, cfg)
        cs = {"t": 0, "arm": arm, "seed": seed, "cfg": cfg, "rho": cs68["rho"], "w": dict(W), "added": added,
              "history": [], "cum_cost": {"updates": 0, "items": 0, "replay_sentences": 0}}
        if cfg.get("conv"):
            cs["w"] = {"conv": 1.0}; cs["conv_n"] = 64
        if cfg.get("keep"):
            cs["teacher"] = teacher(r, lx, cfg)
        loss, cost = {}, {}
    else:
        r, cs, gen = pickle.load(open(os.path.join(tmp, f"b{t - 1}.pkl"), "rb"))
        assert cs["t"] == t - 1
        cs["t"] = t
        loss, cost = train(r, lx, cs, gen, cfg, proj, seed)
        for k in cs["cum_cost"]:
            cs["cum_cost"][k] += cost.get(k, 0)
    m = a9qual.measure(r, elx, cfg)
    pm = meas(r)
    res = {"arm": arm, "seed": seed, "boundary": t, "cfg": cfg, "rho": cs["rho"], "weights": cs["w"], "loss": loss,
           "cost": cost, "cum_cost": cs["cum_cost"], "measures": m, "gates": a9qual.gate_summary(m),
           "preservation": {"episodes": pm["episodes"], "incumbent_unchanged": pm["incumbent_unchanged"],
                            "G_by_kind": pm["G_by_kind"]},
           "parent_unmodified": state_io.load(os.path.join(HERE, "..", "state", PARENT)).digest() == d0}
    cs["history"].append({"t": t, "gates": res["gates"], "pres": pm["episodes"]})
    res["cpu_s"] = round(time.time() - T0, 1)
    pickle.dump((r, cs, gen), open(os.path.join(tmp, f"b{t}.pkl"), "wb"))
    json.dump(res, open(os.path.join(resd, f"b{t}.json"), "w"), indent=1, default=float)
    gs = res["gates"]
    print(f"{name} b{t} " + " ".join(f"{k}={v:.3f}" for k, v in gs.items() if isinstance(v, float))
          + f" CDG={pm['episodes']} {res['cpu_s']}s")


if __name__ == "__main__":
    main()
