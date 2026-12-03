"""UNI01-Q1 supervised development: one 25-update sprint from a parent state.

python develop.py <parent_state> <sprint_id> <spec.json>
Writes candidate state to ../state/<sprint_id>_candidate and q1/boundaries/<sprint_id>.json.
Promotion or rejection is a separate, researcher-recorded decision (promote.py).
"""
import copy, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io                                    # noqa: E402
from episodes import Gen, Names, lexicon           # noqa: E402
from run import eval_panel                         # noqa: E402
import diagnose, suite                             # noqa: E402

STATE = os.path.join(HERE, "..", "state")
OUT = os.path.join(HERE, "boundaries"); os.makedirs(OUT, exist_ok=True)


def flat(g, keys):
    return np.concatenate([g[k].ravel() for k in keys])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def q0_gate(r, names):
    def panel(kind, split, fam="A", seed=0, n=40):
        g = Gen(10_000 + seed, names); return [g.episode(kind, split, fam) for _ in range(n)]
    devA = panel("simple", "dev", seed=1) + panel("comp", "dev", seed=2) + panel("rev", "dev", seed=3) + panel("abl", "dev", seed=4)
    devB = panel("simple", "dev", "B", seed=5) + panel("comp", "dev", "B", seed=6)
    return {"q0_devA": eval_panel(r, devA)[0]["rate"], "q0_devB": eval_panel(r, devB)[0]["rate"]}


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


def main(parent, sid, spec_path):
    spec = json.load(open(spec_path))
    st = state_io.load(os.path.join(STATE, parent))
    d0 = st.digest()
    r = st.theta
    names = Names(100, lexicon())
    if spec.get("add_kbit") and not r.kbit:
        r.add_kbit()
    if spec.get("add_type_head") and not r.typed:
        r.add_type_head()
    if spec.get("add_value_identity_head") and "Wve" not in r.p:
        r.add_value_identity_head()
    keys = spec.get("train_only") or list(r.p)
    gen = Gen(spec.get("stream_seed", 777), names)
    probe_batch = Gen(4242, names).train_sentences(64, ["A", "B"])
    before = {k: v.copy() for k, v in r.p.items()}
    inst0 = instruments(r, probe_batch, keys)
    t0 = time.process_time(); losses = []
    for _ in range(spec.get("updates", 25)):
        fam = spec.get("families", ["A", "B"])
        batch = gen.train_sentences(32, fam)
        losses.append(r.step(batch, lr=spec.get("lr", 3e-3), train_only=spec.get("train_only"),
                             type_aux=spec.get("type_aux", 1.0), ctx_drop=spec.get("ctx_drop", 0.0), id_drop=spec.get("id_drop", 0.0),
                             lr_mult=spec.get("lr_mult"), value_aux=spec.get("value_aux", 0.0)))
    cpu = time.process_time() - t0
    disp = {k: float(np.linalg.norm(r.p[k] - before[k])) for k in keys}
    st.log("sprint", id=sid, parent=parent, parent_digest=d0, spec=spec)
    cand = f"{sid}_candidate"
    digest = state_io.save(st, os.path.join(STATE, cand), note=f"Q1 sprint {sid} candidate (not promoted)")
    panels, nm = suite.build("dev")
    diagnose.consistency_check(r, panels)
    R = {"sprint": sid, "parent": parent, "parent_digest": d0, "candidate": cand, "candidate_digest": digest,
         "spec": spec, "cpu_train_s": round(cpu, 2), "loss_first_last": [losses[0], losses[-1]],
         "instruments_before": inst0, "instruments_after": instruments(r, probe_batch, keys),
         "displacement_norm": disp,
         "adam_moment_norms": {k: [float(np.linalg.norm(r.opt["m"][k])), float(np.linalg.norm(np.sqrt(r.opt["v"][k])))] for k in keys},
         "q0_gate": q0_gate(r, names),
         "dev": diagnose.measure(r, panels, nm.pools["dev"][-2000:], detail=True)}
    if r.typed:
        R["type_head"] = {"Wt_norm": float(np.linalg.norm(r.p["Wt"])), "bt": float(r.p["bt"][0])}
    json.dump(R, open(os.path.join(OUT, f"{sid}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "dev"}, indent=1))
    for p, m in R["dev"].items():
        print(f'{p}: ep {m["episodes"]} intent {m["intent_acc"]:.3f} prog {m["program_exact"]:.3f} inv {m["identifier_invariance"]:.3f} '
              f'native {m["native_role_acc"]} probe_h {m["probe_h"]} roles {m["role_acc"]}')


if __name__ == "__main__":
    main(*sys.argv[1:4])
