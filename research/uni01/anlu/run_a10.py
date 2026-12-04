"""UNI01-ANLU Amendment 10 runner: one supervised boundary (25 updates) per invocation.

    NLTK_DATA=... python run_a10.py <arm> <t>

Arms: REGISTRATION_A10.md §4 (ARMS). Pilot arms 'G-L.h64' / 'G-L.h128' (§5.0) are G-L at a given Hd;
every other arm reads Hd from results/a10/hd.json. t = 0 loads the arm's registered start, inserts D
(function-preserving; tests/a10_init.py) and measures. t >= 1 trains 25 updates and measures.
"""
import copy, hashlib, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io, onto2, a9qual, gen10                    # noqa: E402
from onto2 import Onto2                                   # noqa: E402
from a9lex import load_lex2                               # noqa: E402
from a10tasks import GenTasks                             # noqa: E402
from a10qual import Qual                                  # noqa: E402
import run_a9 as R                                        # noqa: E402

UPD, NGEN, MAXB = 25, 64, 40
CLIP = 5.0          # A10.3: total-norm clip on the generative gradient (inert below 5)
STARTS = {"L": ("a9p2/L", 41), "shuf": ("a9p2/C-shuffle", 11), "orig": ("canonical", 0)}
ARMS = {
    "G-L":      dict(start="L", trainable=True, semantic=True, cond="c"),
    "G-conv":   dict(start="L", trainable=True, semantic=False, cond="c"),
    "G-frozen": dict(start="L", trainable=False, semantic=False, cond="c"),
    "G-orig":   dict(start="orig", trainable=False, semantic=False, cond="c"),
    "G-shuf":   dict(start="shuf", trainable=True, semantic=True, cond="c", shuffle=True),
    "G-noacc":  dict(start="L", trainable=False, semantic=False, cond="prefix"),
    "D-attn":   dict(start="L", trainable=True, semantic=True, cond="attn"),
}
TRUNK = ("E", "W1", "b1", "W1x", "W2", "b2")
# A10.5 (REGISTRATION_A10.md §12): A10_PHASE=5 re-runs the arms with Hd 128, cyclic define coverage and
# the §11 stall signal, in separate directories; the A10 results are untouched.
PHASE = os.environ.get("A10_PHASE", "")
PH = os.environ.get("A10_OUT") or ("a10_5" if PHASE == "5" else "a10")


def arm_spec(arm):
    if arm.startswith("G-L.h"):
        return dict(ARMS["G-L"], hd=int(arm.split(".h")[1]))
    if PHASE == "5":
        return dict(ARMS[arm], hd=128)
    return dict(ARMS[arm], hd=json.load(open(os.path.join(HERE, "results", "a10", "hd.json")))["Hd"])


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def train(r, lx, cs, gen, cfg, spec, T, dec, proj):
    o = Onto2(r, lx, cfg, 7000 + cs["t"], teacher=cs.get("teacher"))
    rng = np.random.default_rng(10007 * cs["t"] + 17)
    w, rho = dict(cs["w"]), cs["rho"]
    cost = {"updates": 0, "items": 0, "gen_items": 0, "replay_sentences": 0}
    losses, gn = {}, {}

    def add(k, v):
        losses[k] = losses.get(k, 0.0) + v / UPD
    for _ in range(UPD):
        g = {}
        if spec["semantic"]:
            add("type_id", o.obj_type_id(g, w["type"], w["id"], rho)); cost["items"] += 192
            for k, f in (("def", o.obj_def), ("syn", o.obj_syn), ("eq", o.obj_eq), ("sense", o.obj_sense)):
                if w.get(k):
                    add(k, f(g, w[k], rho)); cost["items"] += 64
            for rel in ("isa", "ant", "part", "attr"):
                if w.get(rel):
                    add(rel, o.obj_rel(g, w[rel], rho, rel, n=64 if rel == "isa" else 32)); cost["items"] += 64 if rel == "isa" else 32
        gg = {}
        add("gen", gen10.gen_objective(o, dec, T.batch(NGEN, rng), gg, 1.0, train_trunk=spec["trainable"]))
        tn = float(np.sqrt(sum(float((v ** 2).sum()) for v in gg.values())))
        gn["gen_total_max"] = max(gn.get("gen_total_max", 0.0), tn)
        if tn > CLIP:                                     # A10.3
            gg = {k: v * (CLIP / tn) for k, v in gg.items()}; cost["clipped"] = cost.get("clipped", 0) + 1
        cost["gen_items"] += NGEN; cost["items"] += NGEN
        for k, v in gg.items():
            gn["gen/" + k] = gn.get("gen/" + k, 0.0) + float(np.linalg.norm(v)) / UPD
            g[k] = g.get(k, 0) + v
        b = gen.train_sentences(64, ["A", "B"]); cost["replay_sentences"] += 64
        for k, v in onto2.replay_grad(r, b, set(R.PARENT_KEYS)).items():
            if not spec["trainable"] and k in TRUNK:
                continue
            g[k] = g.get(k, 0) + v
        if not spec["trainable"]:
            for k in TRUNK:
                g.pop(k, None)
        for k in ("E", "W1"):
            if k in g:
                gn["all/" + k] = gn.get("all/" + k, 0.0) + float(np.linalg.norm(g[k])) / UPD
        R.adam(r, g, proj=proj); cost["updates"] += 1
    return losses, cost, gn


def main():
    arm, t = sys.argv[1], int(sys.argv[2])
    T0 = time.time()
    spec = arm_spec(arm)
    tmp = os.path.join(HERE, ".tmp", PH, arm); os.makedirs(tmp, exist_ok=True)
    resd = os.path.join(HERE, "results", PH, arm); os.makedirs(resd, exist_ok=True)
    import c5
    lx = load_lex2(shuffle=spec.get("shuffle", False)); lx.rel_sets(False)
    elx = load_lex2() if spec.get("shuffle") else lx
    if elx is not lx:
        elx.rel_sets(False)
    st0 = state_io.load(os.path.join(HERE, "..", "state", R.PARENT)); d0 = st0.digest()
    meas = c5.Meas(st0.theta)
    proj = R.load_proj()
    T = GenTasks(lx)
    if t == 0:
        sd, sb = STARTS[spec["start"]]
        src = os.path.join(HERE, ".tmp", sd, f"b{sb}.pkl")
        r, cs_in, gen = pickle.load(open(src, "rb"))
        if spec["start"] == "orig":
            cfg = dict(pickle.load(open(os.path.join(HERE, ".tmp", "a9p2", "L", "b41.pkl"), "rb"))[1]["cfg"])
            onto2.insert(r, cfg); w0, rho0 = {}, 0.0
        else:
            cfg = dict(cs_in["cfg"]); w0, rho0 = dict(cs_in["w"]), cs_in["rho"]
        vocab, cnt = T.vocab_counts(np.random.default_rng(0), 200000)
        added = gen10.insert_decoder(r, cnt, Hd=spec["hd"], cond=spec["cond"])
        cs = {"t": 0, "arm": arm, "spec": spec, "cfg": cfg, "w": w0, "rho": rho0, "vocab": vocab, "added": added,
              "start": {"path": os.path.relpath(src, HERE), "sha256": sha(src)},
              "history": [], "best": 0.0, "best_t": 0, "gate_streak": {},
              "cum_cost": {"updates": 0, "items": 0, "gen_items": 0, "replay_sentences": 0}}
        loss, cost, gn = {}, {}, {}
    else:
        r, cs, gen = pickle.load(open(os.path.join(tmp, f"b{t - 1}.pkl"), "rb"))
        assert cs["t"] == t - 1
        if cs.get("stopped"):
            print(f"{arm} stopped at b{t - 1}: {cs['stopped']}"); return
        cs["t"] = t
    cfg = cs["cfg"]
    dec = gen10.Decoder(r, cs["vocab"], spec["cond"])
    if PHASE == "5":
        T.cycle = cs.get("def_cycle", 0)
    if t > 0:
        loss, cost, gn = train(r, lx, cs, gen, cfg, spec, T, dec, proj)
        if PHASE == "5":
            cs["def_cycle"] = T.cycle
        for k in cs["cum_cost"]:
            cs["cum_cost"][k] += cost.get(k, 0)
    Q = Qual(elx, None)
    m, logs = Q.measure(Onto2(r, elx, cfg, 0), dec, causal=(t % 4 == 0))
    a9 = a9qual.gate_summary(a9qual.measure(r, elx, cfg))
    from a10qual import nll as _nll                       # A10.4 §11: teacher-forced dev NLL on trained-concept G2
    m["G2_nll"] = float(_nll(Onto2(r, elx, cfg, 0), dec, [dict(it, resp=list(elx.true_defs[it["target"]])) for it in Q.D["G2"]]))
    pm = meas(r)
    if t == 0:
        cs["b0_a9"] = a9
    adam_norm = {"decoder": float(np.sqrt(sum(r.opt["v"][k].sum() for k in gen10.DEC_KEYS if k in r.opt["v"]))),
                 "trunk": float(np.sqrt(sum(r.opt["v"][k].sum() for k in ("E", "W1", "b1"))))}
    # gates (REGISTRATION_A10.md §6; G2u, G3 need other arms and are evaluated in the report)
    b0 = cs["b0_a9"]
    gate = {"G1": m["G1_eos"] >= .95 and m["G1_empty"] <= .05 and m["G1_repeat"] <= .05 and m["G1_distinct2"] >= .5,
            "G2": m["G2_top10"] >= .60 and (m["G2_genus"] or 0) >= .40,
            "G2u_vs_wordalone": m["G2u_mrr"] > m["G2u_word_alone_mrr"],
            "G4": m["G4_head_top10"] >= .30 and m["G4_modifier_influence"] >= .50,
            "G5": m["G5_bal_direct"] >= .75 and m["G5_bal_hop2"] >= .70,
            "G6": m["G6_pass"] >= 18,
            "G7": pm["episodes"]["G"] >= 190 and a9["G2a"] >= b0["G2a"] - .05 and a9["Q1_mrr"] >= b0["Q1_mrr"] - 1e-9}
    for k, v in gate.items():
        cs["gate_streak"][k] = cs["gate_streak"].get(k, 0) + 1 if v else 0
    dec_ = []
    nan = any(not np.all(np.isfinite(v)) for v in r.p.values())
    parent_ok = state_io.load(os.path.join(HERE, "..", "state", R.PARENT)).digest() == d0
    if t > 0 and PHASE == "5":                           # §11 stall signal: all three must fail for 8 boundaries
        b = cs.setdefault("best5", {"mrr": m["G2_mrr"], "nll": m["G2_nll"], "ppl": m["G1_ppl_G2u"], "t": 0})
        if m["G2_mrr"] >= b["mrr"] + 0.005 or m["G2_nll"] <= b["nll"] - 0.02 or m["G1_ppl_G2u"] <= b["ppl"] * 0.98:
            b.update(mrr=max(b["mrr"], m["G2_mrr"]), nll=min(b["nll"], m["G2_nll"]), ppl=min(b["ppl"], m["G1_ppl_G2u"]), t=t)
        elif t - b["t"] >= 8:
            cs["stopped"] = "stall"; dec_.append("STALL")
        cs["best"] = max(cs["best"], m["gen_satisfaction"])
        if pm["episodes"]["G"] < 190 or pm["incumbent_unchanged"] < 0.95 or not parent_ok or nan:
            cs["stopped"] = "alarm"; dec_.append(f"ALARM G={pm['episodes']['G']} inc={pm['incumbent_unchanged']} parent={parent_ok} nan={nan}")
        if t >= MAXB:
            cs["stopped"] = "length"; dec_.append("length")
    elif t > 0:
        sat = m["gen_satisfaction"]
        if sat >= cs["best"] + 0.01:
            cs["best"], cs["best_t"] = sat, t
        elif t - cs["best_t"] >= 8:
            cs["stopped"] = "stall"; dec_.append("STALL")
        if pm["episodes"]["G"] < 190 or pm["incumbent_unchanged"] < 0.95 or not parent_ok or nan:
            cs["stopped"] = "alarm"; dec_.append(f"ALARM G={pm['episodes']['G']} inc={pm['incumbent_unchanged']} parent={parent_ok} nan={nan}")
        if t >= MAXB:
            cs["stopped"] = "length"; dec_.append("length")
    else:
        cs["best"] = m["gen_satisfaction"]
        if PHASE == "5":
            cs["best5"] = {"mrr": m["G2_mrr"], "nll": m["G2_nll"], "ppl": m["G1_ppl_G2u"], "t": 0}
    res = {"arm": arm, "boundary": t, "spec": spec, "start": cs["start"], "loss": loss, "cost": cost,
           "cum_cost": dict(cs["cum_cost"]), "gen": m, "a9": a9, "gates": gate, "gate_streak": dict(cs["gate_streak"]),
           "preservation": {"episodes": pm["episodes"], "incumbent_unchanged": pm["incumbent_unchanged"],
                            "G_by_kind": pm["G_by_kind"]},
           "parent_unmodified": parent_ok, "grad_norms": gn, "adam_norm": adam_norm, "decision": dec_,
           "samples": logs["samples"], "probes": logs["probes"]}
    cs["history"].append({"t": t, "sat": m["gen_satisfaction"], "pres": pm["episodes"]})
    res["cpu_s"] = round(time.time() - T0, 1)
    pickle.dump((r, cs, gen), open(os.path.join(tmp, f"b{t}.pkl"), "wb"))
    json.dump(res, open(os.path.join(resd, f"b{t}.json"), "w"), indent=1, default=float)
    ks = ["G1_eos", "G1_len", "G1_repeat", "G2_mrr", "G2_top10", "G2_genus", "G2u_mrr", "G3_acc", "G3_samepos_minor_acc",
          "G4_head_top10", "G4_head_hit", "G5_bal_direct", "G5_bal_hop2", "G5_kind_parent_hit", "G6_pass", "gen_satisfaction", "G2_nll"]
    print(f"{arm} b{t} " + " ".join(f"{k}={m[k]:.3f}" if isinstance(m[k], float) else f"{k}={m[k]}" for k in ks)
          + f" gen_loss={loss.get('gen', float('nan')):.3f} G2a={a9['G2a']:.3f} CDG={pm['episodes']} {dec_} {res['cpu_s']}s")
    print("   probes:", " | ".join(f"{p['prompt'][:30]} -> {p['output'][:50]}" for p in res["probes"][:6]))


if __name__ == "__main__":
    main()
