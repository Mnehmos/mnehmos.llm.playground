"""UNI01-Q1 supervised development: one 25-update sprint from a parent state.

python develop.py <parent_state> <sprint_id> <spec.json> [--light]
Writes candidate state to ../state/<sprint_id>_candidate and q1/boundaries/<sprint_id>.json.
Promotion or rejection is a separate, researcher-recorded decision (promote.py).

Amendment 5 additions: insertion-preservation assertion, incumbent-decision preservation,
transactional reload check, deterministic reconstruction check, gradient interference,
extended instruments (instruments.py) and diagnostic CPU accounting. --light skips the
extended instruments (used for factorial arms whose question is episodes only).
"""
import copy, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io                                    # noqa: E402
from episodes import Gen, Names, lexicon           # noqa: E402
from run import eval_panel                         # noqa: E402
import diagnose, suite, extended                   # noqa: E402
import instruments as ins                          # noqa: E402

STATE = os.path.join(HERE, "..", "state")
OUT = os.path.join(HERE, "boundaries"); os.makedirs(OUT, exist_ok=True)


def flat(g, keys):
    return np.concatenate([g[k].ravel() for k in keys])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def q0_panels(names):
    def panel(kind, split, fam="A", seed=0, n=40):
        g = Gen(10_000 + seed, names); return [g.episode(kind, split, fam) for _ in range(n)]
    devA = panel("simple", "dev", seed=1) + panel("comp", "dev", seed=2) + panel("rev", "dev", seed=3) + panel("abl", "dev", seed=4)
    devB = panel("simple", "dev", "B", seed=5) + panel("comp", "dev", "B", seed=6)
    return devA, devB


def q0_gate(r, names):
    devA, devB = q0_panels(names)
    return {"q0_devA": eval_panel(r, devA)[0]["rate"], "q0_devB": eval_panel(r, devB)[0]["rate"]}


def step_kwargs(spec):
    return dict(lr=spec.get("lr", 3e-3), train_only=spec.get("train_only"), type_aux=spec.get("type_aux", 1.0),
                ctx_drop=spec.get("ctx_drop", 0.0), id_drop=spec.get("id_drop", 0.0), lr_mult=spec.get("lr_mult"),
                value_aux=spec.get("value_aux", 0.0), operand_aux=spec.get("operand_aux", 0.0),
                pair_weight=spec.get("pair_weight", 0.0), pair_scale=spec.get("pair_scale", 1.0))


def instruments(r, batch, keys):
    """Gradient alignment between identity tokens (NEW/REF) and semantic tokens (other roles)."""
    roles = np.array([x for s in batch for x in s["roles"]])
    ident = np.isin(roles, (1, 2)).astype(float)
    c = copy.deepcopy(r); c.step(batch, lr=0.0, role_weight=ident, roles_only=True); gi = c._last_grads
    c = copy.deepcopy(r); c.step(batch, lr=0.0, role_weight=1 - ident, roles_only=True); gs = c._last_grads
    k = [x for x in keys if x in gi and x in gs]
    return {"grad_cos_identity_vs_semantic": cos(flat(gi, k), flat(gs, k)),
            "grad_norm_identity": float(np.linalg.norm(flat(gi, k))),
            "grad_norm_semantic": float(np.linalg.norm(flat(gs, k)))}


def interference(r, batch, spec, cf_rng):
    """Cosine between the sprint objective's gradient and plain incumbent training's gradient
    on the same batch (negative = the intervention pulls against incumbent training)."""
    b = instruments_cf(batch, spec, cf_rng)
    c = copy.deepcopy(r); c.step(b, lr=0.0, **{k: v for k, v in step_kwargs(spec).items() if k not in ("lr", "train_only", "pair_weight", "pair_scale")}); gx = c._last_grads
    c = copy.deepcopy(r); c.step(batch, lr=0.0); gp = c._last_grads
    k = [x for x in gx if x in gp]
    return {"cos_sprint_vs_plain": cos(flat(gx, k), flat(gp, k)),
            "norm_sprint": float(np.linalg.norm(flat(gx, k))), "norm_plain": float(np.linalg.norm(flat(gp, k)))}


def instruments_cf(batch, spec, cf_rng):
    p = spec.get("cf_membership_p", 0.0)
    return ins.counterfactual_membership(batch, cf_rng, p) if p else batch


def outputs(r, sents):
    (rl, vl, il), _ = r.forward(sents)
    return rl, vl, il


def insert(r, spec):
    done = []
    if spec.get("add_kbit") and not r.kbit:
        r.add_kbit(); done.append("kbit")
    if spec.get("add_type_head") and not r.typed:
        r.add_type_head(); done.append("type")
    if spec.get("add_value_identity_head") and "Wve" not in r.p:
        r.add_value_identity_head(); done.append("value_identity")
    if spec.get("quarantine_kbit") and r.kbit:   # function-changing: zero and freeze K-bit rows
        W = r.p["W1"].reshape(2 * diagnose.CTX + 1, r.F, -1); W[:, r.F - 1, :] = 0
        r.p["W1"] = W.reshape(-1, W.shape[2]); r._kbit_frozen = True; done.append("kbit_quarantine")
    if spec.get("scale_type_head"):   # S10 direct edit: t -> alpha * t (function-changing)
        a = float(spec["scale_type_head"]); r.p["Wt"] = r.p["Wt"] * a; r.p["bt"] = r.p["bt"] * a
        done.append(f"type_scale_{a}")
    if spec.get("add_token_intent_head") and "Wit" not in r.p:
        r.add_token_intent_head(); done.append("token_intent")
    if spec.get("add_operand_head") and "Wo" not in r.p:
        r.add_operand_head(); done.append("operand")
    return done


def train(st, spec):
    """The sprint itself. Deterministic given (parent state, spec): the stream uses its own
    fresh name pool, so nothing measured before training can shift it."""
    r = st.theta
    gen = Gen(spec.get("stream_seed", 777), Names(100, lexicon()))
    cf_rng = np.random.default_rng(spec.get("stream_seed", 777) + 10_000)
    losses = []
    tri_rng, tri_names = np.random.default_rng(spec.get("stream_seed", 777) + 20_000), Names(101, lexicon())
    for _ in range(spec.get("updates", 25)):
        batch = instruments_cf(gen.train_sentences(32, spec.get("families", ["A", "B"])), spec, cf_rng)
        kw = step_kwargs(spec)
        if spec.get("pair_weight"):
            tri, pairs = ins.training_triples(tri_rng, tri_names, spec.get("triples", 8))
            kw["pairs"] = [(a + len(batch), b + len(batch), c + len(batch)) for a, b, c in pairs]
            batch = batch + tri
        losses.append(r.step(batch, **kw))
        if spec.get("quarantine_kbit"):
            W = r.p["W1"].reshape(2 * diagnose.CTX + 1, r.F, -1); W[:, r.F - 1, :] = 0
            r.p["W1"] = W.reshape(-1, W.shape[2])
    return losses


def decisions(r, sents):
    rl, vl, il = outputs(r, sents)
    return rl, rl.argmax(1), vl.argmax(1), il.argmax(1)


def main(parent, sid, spec_path, light=False):
    spec = json.load(open(spec_path))
    names = Names(100, lexicon())
    panels, nm = suite.build("dev")
    devA, devB = q0_panels(names)
    incumbent = diagnose.sents_of(panels["A"]) + diagnose.sents_of(devA) + diagnose.sents_of(devB)
    every = [s for p in panels.values() for s in diagnose.sents_of(p)]

    st = state_io.load(os.path.join(STATE, parent))
    d0 = st.digest()
    r = st.theta
    parent_r = copy.deepcopy(r)

    # (1) insertion preservation: exact equality of every output on every dev sentence
    before = outputs(r, every)
    inserted = insert(r, spec)
    after = outputs(r, every)
    ins_exact = all(np.array_equal(a, b) for a, b in zip(before, after))
    ins_decisions = all(np.array_equal(a.argmax(1), b.argmax(1)) for a, b in zip(before, after))
    ins_drift = {n: float(np.abs(a - b).max()) for n, a, b in zip(("role", "value", "intent"), before, after)}
    # recorded, not asserted: Amendment 6 found the type head is not exactly function-preserving
    # on digit tokens (programmed t = +20 shifts their compat terms)

    keys = spec.get("train_only") or list(r.p)
    probe_batch = Gen(4242, names).train_sentences(64, ["A", "B"])
    inst0 = instruments(r, probe_batch, keys)
    intf0 = interference(r, probe_batch, spec, np.random.default_rng(1))
    pbefore = {k: v.copy() for k, v in r.p.items()}
    t0 = time.process_time()
    losses = train(st, spec)
    cpu = time.process_time() - t0
    disp = {k: float(np.linalg.norm(r.p[k] - pbefore[k])) for k in keys}
    st.log("sprint", id=sid, parent=parent, parent_digest=d0, spec=spec)
    cand = f"{sid}_candidate"
    digest = state_io.save(st, os.path.join(STATE, cand), note=f"Q1 sprint {sid} candidate (not promoted)")

    t1 = time.process_time()
    # (3) transactional: the parent on disk is untouched and restores bitwise
    assert state_io.load(os.path.join(STATE, parent)).digest() == d0
    # deterministic reconstruction: the candidate is regenerable from (parent, spec)
    st2 = state_io.load(os.path.join(STATE, parent)); insert(st2.theta, spec); train(st2, spec)
    st2.log("sprint", id=sid, parent=parent, parent_digest=d0, spec=spec)
    recon = st2.digest() == digest
    # (2) optimization preservation of incumbent decisions
    lp, rp, vp, ip = decisions(parent_r, incumbent)
    lc, rc, vc, ic = decisions(r, incumbent)
    vm = np.array([ro in (3, 4, 5, 6, 7) and not t.isdigit() for s in incumbent for t, ro in zip(s["tokens"], s["roles"])])
    pres = {"role_decisions_unchanged": round(float((rp == rc).mean()), 5),
            "value_decisions_unchanged": round(float((vp[vm] == vc[vm]).mean()), 5),
            "intent_decisions_unchanged": round(float((ip == ic).mean()), 5),
            "max_role_logit_drift": round(float(np.abs(lp - lc).max()), 3),
            "sentences": len(incumbent)}

    diagnose.consistency_check(r, panels)
    R = {"sprint": sid, "parent": parent, "parent_digest": d0, "candidate": cand, "candidate_digest": digest,
         "spec": spec, "inserted": inserted, "params": r.n_params(),
         "cpu_train_s": round(cpu, 2), "loss_first_last": [losses[0], losses[-1]] if losses else None,
         "preservation": {"insertion_exact": bool(ins_exact) if inserted else None,
                          "insertion_decisions_exact": bool(ins_decisions) if inserted else None,
                          "insertion_max_logit_change": ins_drift if inserted else None, "transactional_parent_restore": True,
                          "reconstruction_bitwise": bool(recon), "incumbent": pres},
         "instruments_before": inst0, "instruments_after": instruments(r, probe_batch, keys),
         "interference_before": intf0, "interference_after": interference(r, probe_batch, spec, np.random.default_rng(1)),
         "displacement_norm": disp,
         "adam_moment_norms": {k: [float(np.linalg.norm(r.opt["m"][k])), float(np.linalg.norm(np.sqrt(r.opt["v"][k])))] for k in keys},
         "q0_gate": q0_gate(r, names),
         "dev": diagnose.measure(r, panels, nm.pools["dev"][-2000:], detail=not light)}
    if not light:
        R["extended"] = extended.measure(r, panels)
    R["cpu_diagnostic_s"] = round(time.process_time() - t1, 1)
    if r.typed:
        R["type_head"] = {"Wt_norm": float(np.linalg.norm(r.p["Wt"])), "bt": float(r.p["bt"][0])}
    json.dump(R, open(os.path.join(OUT, f"{sid}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k not in ("dev", "extended", "adam_moment_norms", "displacement_norm")}, indent=1))
    for p, m in R["dev"].items():
        print(f'{p}: ep {m["episodes"]} intent {m["intent_acc"]:.3f} prog {m["program_exact"]:.3f} roles {m["role_acc"]}')
    if not light:
        X = R["extended"]
        print("membership role-inv", {p: (v or {}).get("role_invariance") for p, v in X["cf_membership"].items()})
        print("xcons h", X["cross_construction"]["xcons_probe_h"], "loco", X["cross_construction"]["loco_probe_h"])
        print("ablation", X["causal_ablation"])


if __name__ == "__main__":
    main(*sys.argv[1:4], light="--light" in sys.argv)
