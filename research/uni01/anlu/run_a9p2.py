"""UNI01-ANLU Amendment 9 (revised), phase 2: the cumulative lineage L and its controls.

    NLTK_DATA=... python run_a9p2.py <arm> <t>        arm in results/a9/lineage_cfg.json

Implements REGISTRATION_A9.md §6: Stage O' gates (competence), scaffold withdrawal tied to
unscaffolded typing, S3 relation-objective withdrawal, the stall rule, head-refit evaluation every
16th boundary, and the Claim 2 geometric-signature analysis every 8th. Controls follow the
identical procedure; C-conv has no gated objectives and runs the same boundaries.
"""
import copy, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io                                           # noqa: E402
import onto2                                              # noqa: E402
from onto2 import Onto2, nrm                              # noqa: E402
from a9lex import load_lex2                               # noqa: E402
import a9qual                                             # noqa: E402
import run_a9 as R                                        # noqa: E402

# Stage O' gates; the sense, hierarchy-in-context and causal rows follow A9.1 (REGISTRATION_A9.md §8.4):
# coarse minor-sense items, and Q2 accuracy no more than 0.02 below MFS.
CRIT = {"G1a": .95, "G1b": .95, "G1c": .90, "G2a": .80, "Q1_top10": .15, "Q2_coarse_minor_acc": .50,
        "Q6a_coarse_minor_acc": .45, "G3a_dom": .60, "G4a": .85, "G4b": .80, "Q8_token_acc_coarse_minor": .65,
        "Q6c_substitute_follows": .75, "Q2_ablate_flip_correct_coarse_minor": .50}
MFS_MARGIN = -0.02
S3 = {"syn": (("G3a_dom",), ("syn", "eq")), "isa": (("G4a", "G4b", "Q8_token_acc_coarse_minor"), ("isa",)),
      "sense": (("Q2_coarse_minor_acc", "Q6a_coarse_minor_acc", "Q2_beats_mfs"), ("sense",))}


def gate_values(m):
    v = {k: m.get(k) for k in CRIT}
    v["Q2_beats_mfs"] = (m["Q2_acc"] - m["Q2_mfs"]) if m.get("Q2_acc") is not None else None
    return v


def gate_ok(v, k):
    if k == "Q2_beats_mfs":
        return v[k] is not None and v[k] >= MFS_MARGIN
    return v[k] is not None and v[k] >= CRIT[k]


def satisfaction(v):
    s = [min(1.0, max(0.0, v[k] / CRIT[k])) if v[k] is not None else 0.0 for k in CRIT]
    s.append(min(1.0, max(0.0, (v["Q2_beats_mfs"] + 0.4) / (0.4 + MFS_MARGIN))) if v["Q2_beats_mfs"] is not None else 0.0)
    return float(np.mean(s))


def head_refit(r, lx, cfgL, upd=100, seed=77):
    """Copy, freeze the trunk, train only the ontology heads on L's objectives (true dictionary,
    no replay), measure. Registered §6.1."""
    rc = copy.deepcopy(r)
    onto2.insert(rc, cfgL)
    cfg = dict(cfgL, frozen=True)
    o = Onto2(rc, lx, cfg, seed, teacher=None)
    w = dict(R.W)
    trunk = {"E", "W1", "b1", "W1x", "W2", "b2"} | {k for k in rc.p if k in R.PARENT_KEYS}
    for _ in range(upd):
        g = {}
        o.obj_type_id(g, w["type"], w["id"], 0.0)
        for k, f in (("def", o.obj_def), ("syn", o.obj_syn), ("eq", o.obj_eq), ("sense", o.obj_sense)):
            f(g, w[k], 0.0)
        for rel in ("isa", "ant", "part", "attr"):
            o.obj_rel(g, w[rel], 0.0, rel, n=64 if rel == "isa" else 32)
        if cfg.get("factor"):
            o.obj_orth(g, w["orth"])
        for k in list(g):
            if k in trunk:
                g.pop(k)
        R.adam(rc, g)
    return a9qual.measure(rc, lx, cfgL)


def claim2(r, lx, cfg, seed=5):
    """ANLU Claim 2: recall (known dictionary words as one-word texts), novel compositions (dev),
    and incoherent phrases (two random content words that form no compound) have distinct
    signatures: familiarity (max cosine to any concept), softmax entropy over concepts, norm."""
    rng = np.random.default_rng(seed)
    en = a9qual.Enc2(r, lx, cfg)
    co = lx.dev["compositions"]
    content = [w for w in range(len(lx.words)) if lx.wtier[w] != "closed" and "_" not in lx.words[w]]
    known = [[lx.words[w]] for w in rng.choice(content, len(co), replace=False)]
    novel = [x["phrase"] for x in co]
    comp = {tuple(x["phrase"]) for x in co}
    inc = []
    while len(inc) < len(co):
        a, b = rng.choice(content, 2, replace=False)
        if (lx.words[a], lx.words[b]) not in comp:
            inc.append([lx.words[a], lx.words[b]])
    out = {}
    sig = {}
    for nm, ph in (("known", known), ("novel", novel), ("incoherent", inc)):
        Zr = en.o.zdef(en.sents(ph)); nr = np.linalg.norm(Zr, axis=1); Zn = Zr / nr[:, None]
        S = Zn @ en.Zc.T; fam = S.max(1)
        P = np.exp((S - S.max(1, keepdims=True)) / 0.1); P /= P.sum(1, keepdims=True)
        ent = -(P * np.log(P + 1e-12)).sum(1)
        sig[nm] = {"familiarity": fam, "entropy": ent, "norm": nr}
        out[nm] = {k: float(v.mean()) for k, v in sig[nm].items()}
    for k in ("familiarity", "entropy", "norm"):
        out[f"auc_novel_vs_incoherent_{k}"] = a9qual.auc(sig["novel"][k], sig["incoherent"][k])
        out[f"auc_known_vs_novel_{k}"] = a9qual.auc(sig["known"][k], sig["novel"][k])
    return out


def main():
    arm, t = sys.argv[1], int(sys.argv[2])
    T0 = time.time()
    LC = json.load(open(os.path.join(HERE, "results", "a9", "lineage_cfg.json")))
    cfg = dict(R.BASE, **LC["arms"][arm]); cfgL = dict(R.BASE, **LC["arms"]["L"])
    tmp = os.path.join(HERE, ".tmp", "a9p2", arm); os.makedirs(tmp, exist_ok=True)
    resd = os.path.join(HERE, "results", "a9p2", arm); os.makedirs(resd, exist_ok=True)
    import c5
    lx = load_lex2(shuffle=cfg.get("shuffle", False)); lx.rel_sets(cfg.get("rel") == "concept")
    elx = load_lex2() if cfg.get("shuffle") else lx
    if elx is not lx:
        elx.rel_sets(cfg.get("rel") == "concept")
    st0 = state_io.load(os.path.join(HERE, "..", "state", R.PARENT)); d0 = st0.digest()
    meas = c5.Meas(st0.theta)
    proj = R.load_proj()
    if t == 0:
        r, cs68, gen = pickle.load(open(os.path.join(HERE, ".tmp", R.START[0], f"b{R.START[1]}.pkl"), "rb"))
        added = onto2.insert(r, cfg)
        cs = {"t": 0, "arm": arm, "cfg": cfg, "rho": cs68["rho"], "w": dict(R.W), "added": added, "history": [],
              "g1_streak": 0, "halvings": 0, "held": {}, "s3": {}, "all_held": 0, "best": 0.0, "best_t": 0,
              "cum_cost": {"updates": 0, "items": 0, "replay_sentences": 0}}
        if cfg.get("conv"):
            cs["w"] = {"conv": 1.0}; cs["conv_n"] = LC["conv_n"]
        if cfg.get("keep"):
            cs["teacher"] = R.teacher(r, lx, cfg)
        loss, cost = {}, {}
    else:
        r, cs, gen = pickle.load(open(os.path.join(tmp, f"b{t - 1}.pkl"), "rb"))
        assert cs["t"] == t - 1
        if cs.get("stopped"):
            print(f"{arm} stopped at b{t - 1}: {cs['stopped']}"); return
        cs["t"] = t
        loss, cost = R.train(r, lx, cs, gen, cfg, proj, 0)
        for k in cs["cum_cost"]:
            cs["cum_cost"][k] += cost.get(k, 0)
    m = a9qual.measure(r, elx, cfg)
    pm = meas(r)
    v = gate_values(m); sat = satisfaction(v)
    res = {"arm": arm, "boundary": t, "cfg": cfg, "rho": cs["rho"], "weights": dict(cs["w"]), "loss": loss,
           "cost": cost, "cum_cost": dict(cs["cum_cost"]), "measures": m, "gates": v, "satisfaction": sat,
           "preservation": {"episodes": pm["episodes"], "incumbent_unchanged": pm["incumbent_unchanged"],
                            "G_by_kind": pm["G_by_kind"]},
           "parent_unmodified": state_io.load(os.path.join(HERE, "..", "state", R.PARENT)).digest() == d0}
    dec = []
    if t > 0 and not cfg.get("conv"):
        # scaffold withdrawal (§6.3)
        if gate_ok(v, "G1b") and gate_ok(v, "G1c"):
            cs["g1_streak"] += 1
        else:
            cs["g1_streak"] = 0
        if cs["g1_streak"] >= 2 and cs["rho"] > 0:
            cs["halvings"] += 1; cs["rho"] = 0.0 if cs["halvings"] >= 4 else cs["rho"] / 2; cs["g1_streak"] = 0
            dec.append(f"scaffold: rho -> {cs['rho']}")
        # S3 relation-objective withdrawal (§6.4)
        for nm, (gs, objs) in S3.items():
            if all(gate_ok(v, k) for k in gs):
                cs["held"][nm] = cs["held"].get(nm, 0) + 1
            else:
                cs["held"][nm] = 0
            lvl = 2 if cs["held"][nm] >= 6 else 1 if cs["held"][nm] >= 2 else cs["s3"].get(nm, 0)
            if lvl > cs["s3"].get(nm, 0):
                cs["s3"][nm] = lvl
                for ob in objs:
                    cs["w"][ob] = R.W[ob] * (0.25 if lvl == 1 else 0.0)
                dec.append(f"S3 {nm} -> level {lvl}")
        # O' gates (§6.2) and stall (§6.5)
        allok = all(gate_ok(v, k) for k in list(CRIT) + ["Q2_beats_mfs"])
        cs["all_held"] = cs["all_held"] + 1 if allok else 0
        if cs["all_held"] >= 2:
            cs["stopped"] = "O' met"; dec.append("O' MET: stop; register Stage C")
        if sat >= cs["best"] + 0.01:
            cs["best"], cs["best_t"] = sat, t
        elif t - cs["best_t"] >= 8:
            cs["stopped"] = "stall"; dec.append("STALL: stop for diagnosis and amendment")
        if t >= LC.get("max_boundaries", 60):
            cs["stopped"] = "length"; dec.append("registered length reached")
    if t > 0 and cfg.get("conv") and t >= LC.get("max_boundaries", 60):
        cs["stopped"] = "length"
    if t > 0 and t % 8 == 0:
        res["claim2"] = claim2(r, elx, cfg)
    if t > 0 and t % 16 == 0:
        res["head_refit"] = a9qual.gate_summary(head_refit(r, elx, cfgL))
    res["decision"] = dec
    res["next_rho"] = cs["rho"]; res["next_weights"] = dict(cs["w"])
    cs["history"].append({"t": t, "sat": sat, "pres": pm["episodes"]})
    res["cpu_s"] = round(time.time() - T0, 1)
    pickle.dump((r, cs, gen), open(os.path.join(tmp, f"b{t}.pkl"), "wb"))
    json.dump(res, open(os.path.join(resd, f"b{t}.json"), "w"), indent=1, default=float)
    print(f"{arm} b{t} sat={sat:.3f} rho={cs['rho']} " + " ".join(f"{k}={x:.3f}" for k, x in v.items() if isinstance(x, float))
          + f" CDG={pm['episodes']} {dec} {res['cpu_s']}s")


if __name__ == "__main__":
    main()
