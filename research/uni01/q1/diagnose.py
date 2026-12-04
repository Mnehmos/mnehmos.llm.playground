"""UNI01-Q1 factorization diagnostics (measurements 1-7 of REGISTRATION.md).

Never alters the measured state: probes are fitted on copies of hidden activations.
Usage: python diagnose.py <state_dir> <suite: dev|test> <out.json>
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io                                   # noqa: E402
from lang import ROLES, INTENTS                  # noqa: E402
from model import K as CTX                       # noqa: E402
from system import State                         # noqa: E402
from run import eval_panel                        # noqa: E402
import suite                                      # noqa: E402

NAMEROLES = (1, 2)  # NEW, REF


def sents_of(panel):
    out = []
    for ei, ep in enumerate(panel):
        for s, _ in ep:
            out.append(dict(s, ep=ei))
    return out


def run_reader(r, sents, zero_offset=None):
    """Forward in batches; optionally zero one context offset (causal ablation)."""
    H, Em, RL, VL, IL = [], [], [], [], []
    p = r.p
    for i in range(0, len(sents), 256):
        b = sents[i:i + 256]
        toks, A, src, sid = r._batch(b)
        e = A @ p["E"]
        if r.kbit:
            kb = np.array([k for s in b for k in s.get("known", [0] * len(s["tokens"]))], float)
            e = np.hstack([e, kb[:, None]])
        e_pad = np.vstack([e, np.zeros((1, e.shape[1]))])
        C = e_pad[src]
        if zero_offset is not None:
            C[:, zero_offset + CTX, :] = 0
        C = C.reshape(len(toks), -1)
        h = np.tanh(C @ p["W1"] + p["b1"])
        roles = h @ p["Wr"] + p["br"]
        if "Wo" in p:
            roles[:, r.OPERAND_ROLES] += r._operand(h)[:, None]
        if getattr(r, "typed", False):   # must match Reader.forward exactly
            t, _ = r._type(toks, e)
            roles = roles + r._compat(t)
        cnt = np.bincount(sid, minlength=len(b))[:, None]
        pooled = np.zeros((len(b), h.shape[1])); np.add.at(pooled, sid, h); pooled /= cnt
        H.append(h); Em.append(e[:, :48])
        RL.append(roles); VL.append(h @ p["Wv"] + p["bv"])
        il = pooled @ p["Wi"] + p["bi"]
        if "Wit" in p:
            il = il + r._tok_intent(h, sid, len(b))[0]
        IL.append(il)
    return np.vstack(H), np.vstack(Em), np.vstack(RL), np.vstack(VL), np.vstack(IL)


def probe(X, y, groups, classes=len(ROLES), iters=300, lam=1e-3):
    """2-fold (by episode parity) multinomial logistic regression; returns held-fold accuracy."""
    acc = []
    for fold in (0, 1):
        tr, te = groups % 2 != fold, groups % 2 == fold
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xt, Xe = (X[tr] - mu) / sd, (X[te] - mu) / sd
        W = np.zeros((X.shape[1], classes)); b = np.zeros(classes)
        m = {k: 0 for k in ("W", "b")}; v = dict(m)
        Y = np.eye(classes)[y[tr]]
        for t in range(1, iters + 1):
            z = Xt @ W + b; z -= z.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
            gW = Xt.T @ (P - Y) / len(Xt) + lam * W; gb = (P - Y).mean(0)
            for k, g in (("W", gW), ("b", gb)):
                m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
                upd = 0.05 * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
                if k == "W": W -= upd
                else: b -= upd
        acc.append(((Xe @ W + b).argmax(1) == y[te]).mean())
    return float(np.mean(acc))


def part_ratio(X):
    ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def fisher(X, y, a, b):
    Xa, Xb = X[y == a], X[y == b]
    if len(Xa) < 2 or len(Xb) < 2:
        return None
    return float(((Xa.mean(0) - Xb.mean(0)) ** 2).sum() / (Xa.var(0).sum() + Xb.var(0).sum()))


def substitute_names(sents, pool, rng):
    out = []
    for s in sents:
        names = sorted({t for t, r in zip(s["tokens"], s["roles"]) if r in NAMEROLES})  # sorted: set order is hash-seeded
        mp = {n: str(rng.choice(pool)) for n in names}
        out.append(dict(s, tokens=[mp.get(t, t) for t in s["tokens"]]))
    return out


def measure(r, panels, name_pool, detail=True):
    res = {}
    for pname, panel in panels.items():
        m = {}
        em, epres = eval_panel(r, panel)
        m["episodes"] = f'{em["correct"]}/{em["episodes"]}'
        m["episode_acc"] = em["rate"]
        S = sents_of(panel)
        h, e, rl, vl, il = run_reader(r, S)
        gold = np.array([x for s in S for x in s["roles"]])
        pred = rl.argmax(1)
        m["intent_acc"] = float((il.argmax(1) == np.array([s["intent"] for s in S])).mean())
        m["role_acc"] = {ROLES[k]: round(float((pred[gold == k] == k).mean()), 4)
                         for k in range(len(ROLES)) if (gold == k).any()}
        # program exactness on DEF/REV sentences
        ok = tot = 0; off = 0
        vals = vl.argmax(1)
        for i, s in enumerate(S):
            L = len(s["tokens"])
            if s["intent"] in (0, 1):
                pr = [ROLES[k] for k in pred[off:off + L]]
                pv = [int(t) if t.isdigit() else int(v) for t, v in zip(s["tokens"], vals[off:off + L])]
                gr = [ROLES[k] for k in s["roles"]]
                same_name = [t for t, x in zip(s["tokens"], pr) if x == "NEW"] == \
                            [t for t, x in zip(s["tokens"], gr) if x == "NEW"]
                ok += int(il[i].argmax() == s["intent"] and same_name and
                          State.compile_steps(s["tokens"], pr, pv) == State.compile_steps(s["tokens"], gr, s["values"]))
                tot += 1
            off += L
        m["program_exact"] = ok / max(tot, 1)
        if detail:
            groups = np.array([s["ep"] for s in S for _ in s["tokens"]])
            m["probe_h"] = round(probe(h, gold, groups), 4)
            m["probe_e"] = round(probe(e, gold, groups), 4)
            m["native_role_acc"] = round(float((pred == gold).mean()), 4)
            m["eff_rank_h"] = round(part_ratio(h), 2)
            m["fisher_NEW_O"] = fisher(h, gold, 1, 0)
            m["fisher_REF_O"] = fisher(h, gold, 2, 0)
            S2 = substitute_names(S, name_pool, np.random.default_rng(0))
            _, _, rl2, _, il2 = run_reader(r, S2)
            p2, off, inv = rl2.argmax(1), 0, 0
            for i, s in enumerate(S):
                L = len(s["tokens"])
                inv += int((p2[off:off + L] == pred[off:off + L]).all() and il2[i].argmax() == il[i].argmax())
                off += L
            m["identifier_invariance"] = inv / len(S)
            m["context_ablation_role_acc"] = {}
            for o in range(-CTX, CTX + 1):
                _, _, rlo, _, _ = run_reader(r, S, zero_offset=o)
                m["context_ablation_role_acc"][str(o)] = round(float((rlo.argmax(1) == gold).mean()), 4)
        res[pname] = m
    return res


def consistency_check(r, panels):
    """run_reader must reproduce Reader.forward role logits (guards against instrument drift)."""
    S = sents_of(next(iter(panels.values())))[:64]
    a = run_reader(r, S)[2]; b = r.forward(S)[0][0]
    assert np.allclose(a, b), "diagnostic forward diverges from Reader.forward"


def main(state_dir, which, out):
    st = state_io.load(state_dir)
    panels, names = suite.build(which)
    pool = names.pools["dev"][-2000:]   # substitution names: never trained, unused by Q1 suites
    detail = which == "dev"
    consistency_check(st.theta, panels)
    R = {"state": state_dir, "digest": st.digest(), "suite": which,
         "results": measure(st.theta, panels, pool, detail=detail)}
    assert st.digest() == R["digest"], "measurement altered the state"
    json.dump(R, open(out, "w"), indent=1)
    for p, m in R["results"].items():
        line = f'{p}: ep {m["episodes"]}  intent {m["intent_acc"]:.3f}  prog {m["program_exact"]:.3f}  roles {m["role_acc"]}'
        if detail:
            line += (f'\n    native {m["native_role_acc"]} probe_h {m["probe_h"]} probe_e {m["probe_e"]} '
                     f'rank {m["eff_rank_h"]} F(NEW,O) {m["fisher_NEW_O"] and round(m["fisher_NEW_O"],3)} '
                     f'F(REF,O) {m["fisher_REF_O"] and round(m["fisher_REF_O"],3)} inv {m["identifier_invariance"]:.3f}'
                     f'\n    ctx-ablation {m["context_ablation_role_acc"]}')
        print(line)


if __name__ == "__main__":
    main(*sys.argv[1:4])
