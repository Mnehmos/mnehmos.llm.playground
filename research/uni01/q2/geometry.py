"""UNI01-Q2 Phase A/B: measure the existing developmental geometry of the canonical state.

python geometry.py   -> results/phase_ab.json   (measurement only; canonical state is never modified)
"""
import copy, itertools, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", "../q0", "../q1"):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io, suite, diagnose as dg, instruments as ins   # noqa: E402
from episodes import Gen, Names, lexicon                    # noqa: E402
from run import eval_panel                                  # noqa: E402
from develop import q0_panels, decisions                    # noqa: E402

OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
PARENT = "q1_b100"
OBJ = {"A": ("role", "type"), "B": ("intent",), "C": ("value", "value_id"), "D": ("pair",)}
NAME = {"A": "binding", "B": "intent", "C": "numerical", "D": "invariance"}
PAIR_SCALE = 0.672


def adapt(r0, terms, seed, updates=25):
    r = copy.deepcopy(r0)
    gen = Gen(seed, Names(100, lexicon()))
    tri_rng, tri_names = np.random.default_rng(seed + 20_000), Names(101, lexicon())
    toks = 0
    for _ in range(updates):
        b = gen.train_sentences(32, ["A", "B"]); kw = {}
        if "pair" in terms:
            tri, pairs = ins.training_triples(tri_rng, tri_names, 8)
            kw = dict(pairs=[(a + len(b), c + len(b), d + len(b)) for a, c, d in pairs], pair_weight=1.0, pair_scale=PAIR_SCALE)
            b = b + tri
        toks += sum(len(s["tokens"]) for s in b)
        r.step(b, lr=3e-3, value_aux=1.0, terms=set(terms), **kw)
    return r, toks


def disp(r, r0):
    return {k: r.p[k] - r0.p[k] for k in r0.p}


def apply(r0, *vs):
    r = copy.deepcopy(r0)
    for v in vs:
        for k in v:
            r.p[k] = r.p[k] + v[k]
    return r


def vec(v):
    return np.concatenate([v[k].ravel() for k in sorted(v)])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


class Evaluator:
    def __init__(self):
        self.panels, _ = suite.build("dev")
        self.S = [s for p in "ABCDEFG" for s in dg.sents_of(self.panels[p])]
        self.CD = [s for p in "CD" for s in dg.sents_of(self.panels[p])]
        names = Names(100, lexicon()); devA, devB = q0_panels(names)
        self.inc = dg.sents_of(self.panels["A"]) + dg.sents_of(devA) + dg.sents_of(devB)

    def logits(self, r):
        _, _, rl, vl, il = dg.run_reader(r, self.S)
        return rl, vl, il

    def metrics(self, r, inc_ref=None, episodes=True):
        _, _, rl, vl, il = dg.run_reader(r, self.CD)
        g = np.array([x for s in self.CD for x in s["roles"]])
        gi = np.array([s["intent"] for s in self.CD])
        _, _, _, vla, _ = dg.run_reader(r, self.S)
        toks = [t for s in self.S for t in s["tokens"]]
        vals = np.array([v for s in self.S for v in s["values"]])
        rls = np.array([x for s in self.S for x in s["roles"]])
        wv = np.isin(rls, (3, 4, 5, 6, 7)) & np.array([not t.isdigit() for t in toks]) & (vals >= 0)
        m = {"A_role_acc_CD": float((rl.argmax(1) == g).mean()),
             "B_intent_acc_CD": float((il.argmax(1) == gi).mean()),
             "C_value_acc": float((vla.argmax(1)[wv] == vals[wv]).mean()),
             "D_ratio_novel": ins.paraphrase_geometry(r, n=60)["ratio_paraphrase_over_meaning_novel"]}
        if inc_ref is not None:
            _, rc, vc, ic = decisions(r, self.inc)
            rp, vp, ip = inc_ref
            m["incumbent_unchanged"] = float(((rp == rc).mean() + (ip == ic).mean()) / 2)
        if episodes:
            m["episodes"] = {p: eval_panel(r, self.panels[p])[0]["correct"] for p in "CDG"}
        return m


def resid(F0, Fi, Fj, Fij):
    num = sum(np.linalg.norm(c - a - b + z) for z, a, b, c in zip(F0, Fi, Fj, Fij))
    den = sum(np.linalg.norm(a - z) + np.linalg.norm(b - z) for z, a, b in zip(F0, Fi, Fj))
    return float(num / (den + 1e-30))


def gain(m, base, comp, key):
    d = m[key] - base[key]
    return None if abs(d) < 1e-9 else float((comp[key] - base[key]) / d)


def main():
    t0 = time.process_time()
    st = state_io.load(os.path.join(HERE, "..", "state", PARENT)); d0 = st.digest(); r0 = st.theta
    E = Evaluator()
    _, rp, vp, ip = decisions(r0, E.inc); ref = (rp, vp, ip)
    # Amendment 1: objective directions are taken relative to the zero-gradient (momentum-only) run
    parent_metrics = E.metrics(r0, ref)
    nulls = {s: adapt(r0, (), s)[0] for s in (720, 721, 722)}
    drift = disp(nulls[720], r0)
    r0 = nulls[720]
    F0 = E.logits(r0); base = E.metrics(r0, ref)
    R = {"parent": PARENT, "parent_digest": d0, "parent_metrics": parent_metrics, "base_null": base,
         "drift_norm": float(np.linalg.norm(vec(drift))), "adapt": {}, "pairs": {}, "consistency": {}}
    V, Vrep, toks = {}, {}, {}
    for k, terms in OBJ.items():
        for seed in (720, 721, 722):
            r, nt = adapt(st.theta, terms, seed)
            Vrep[(k, seed)] = disp(r, nulls[seed]); toks[(k, seed)] = nt
        V[k] = Vrep[(k, 720)]
        rk = apply(r0, V[k])
        R["adapt"][k] = {"objective": NAME[k], "norm": float(np.linalg.norm(vec(V[k]))),
                         "tokens": toks[(k, 720)], "metrics": E.metrics(rk, ref)}
        print(k, R["adapt"][k], flush=True)
    null1 = adapt(st.theta, (), 720, updates=1)[0]
    V1 = {k: disp(adapt(st.theta, t, 720, updates=1)[0], null1) for k, t in OBJ.items()}
    F10 = E.logits(null1)
    rng = np.random.default_rng(0)
    for i, j in itertools.combinations("ABCD", 2):
        Fi, Fj = E.logits(apply(r0, V[i])), E.logits(apply(r0, V[j]))
        rij = apply(r0, V[i], V[j]); Fij = E.logits(rij)
        mi, mj = R["adapt"][i]["metrics"], R["adapt"][j]["metrics"]
        mij = E.metrics(rij, ref)
        ki, kj = [x for x in mi if x.startswith(i + "_")][0], [x for x in mj if x.startswith(j + "_")][0]
        rnd = {kk: rng.standard_normal(V[j][kk].shape) * (np.linalg.norm(V[j][kk]) / np.sqrt(V[j][kk].size) if V[j][kk].size else 0) for kk in V[j]}
        mrand = E.metrics(apply(r0, V[i], rnd), ref, episodes=False)
        joint, jt = adapt(st.theta, OBJ[i] + OBJ[j], 720)
        mjoint = E.metrics(joint, ref)
        F1i, F1j = E.logits(apply(null1, V1[i])), E.logits(apply(null1, V1[j]))
        F1ij = E.logits(apply(null1, V1[i], V1[j]))
        R["pairs"][i + j] = {
            "interaction_residual": resid(F0, Fi, Fj, Fij),
            "interaction_residual_1update": resid(F10, F1i, F1j, F1ij),
            "param_cos": cos(vec(V[i]), vec(V[j])),
            "composed": mij,
            "retention": {ki: gain(mi, base, mij, ki), kj: gain(mj, base, mij, kj)},
            "random_direction_control": {"metrics": mrand, "retention_" + ki: gain(mi, base, mrand, ki)},
            "joint_training": {"metrics": mjoint, "tokens": jt,
                               "gain_vs_component": {ki: gain(mi, base, mjoint, ki), kj: gain(mj, base, mjoint, kj)}},
            "cost_tokens": {"arithmetic": toks[(i, 720)] + toks[(j, 720)], "joint": jt}}
        print(i + j, {k: R["pairs"][i + j][k] for k in ("interaction_residual", "interaction_residual_1update", "param_cos", "retention")}, flush=True)
    rall = apply(r0, *V.values())
    R["all_four"] = {"metrics": E.metrics(rall, ref),
                     "interaction_residual_vs_sum": None}
    for k in OBJ:
        R["consistency"][k] = [cos(vec(Vrep[(k, 720)]), vec(Vrep[(k, s)])) for s in (721, 722)] + \
                              [cos(vec(Vrep[(k, 721)]), vec(Vrep[(k, 722)]))]
    M = np.stack([vec(v) for v in Vrep.values()])
    sv = np.linalg.svd(M, compute_uv=False)
    R["effective_dim_12"] = float(sv.sum() ** 2 / (sv ** 2).sum())
    Mm = np.stack([np.mean([vec(Vrep[(k, s)]) for s in (720, 721, 722)], 0) for k in OBJ])
    sm = np.linalg.svd(Mm, compute_uv=False)
    R["effective_dim_4_means"] = float(sm.sum() ** 2 / (sm ** 2).sum())
    # optimizer-state compatibility: one ordinary update from composed vs component states
    probe = Gen(4242, Names(100, lexicon())).train_sentences(64, ["A", "B"])
    def one_step_gain(r):
        c = copy.deepcopy(r); l0 = c.step(probe, lr=3e-3); l1 = copy.deepcopy(c).step(probe, lr=0.0); return l0 - l1
    R["optimizer_compat"] = {"parent": one_step_gain(r0)}
    for i, j in (("A", "B"), ("B", "C"), ("A", "D")):
        R["optimizer_compat"][i] = one_step_gain(apply(r0, V[i]))
        R["optimizer_compat"][i + j] = one_step_gain(apply(r0, V[i], V[j]))
    assert state_io.load(os.path.join(HERE, "..", "state", PARENT)).digest() == d0
    R["cpu_s"] = round(time.process_time() - t0, 1)
    json.dump(R, open(os.path.join(OUT, "phase_ab.json"), "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("consistency", "effective_dim_12", "effective_dim_4_means", "optimizer_compat", "all_four", "cpu_s")}, indent=1, default=float))


if __name__ == "__main__":
    main()
