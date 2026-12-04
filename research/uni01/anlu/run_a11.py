"""UNI01-ANLU Amendment 11.2 runner: directed sense transport arms. One supervised boundary (25 updates)
per invocation. REGISTRATION_A11.md §4, §A11.2-amend-3.

    python run_a11.py <arm> <t>

Every arm continues G-L b40 (A10.5) with the A10.5 G-L recipe: A9 semantic objectives, the generative
objective, replay, and the 5.0 generative clip. The contextual-definition share is fixed at 25% in every arm.
  T-ctl       no addition
  T-edu       + same-POS sense-contrast objective on the trunk (train sentences only)
  T-edu-shuf  + the same objective with sense labels permuted within each word (fixed permutation)
  T-ws        + focus-queried workspace read added to c's focus half (Wv = 0 at insertion)
  T-edu+ws    both
t = 0 loads G-L b40 (and inserts WS for ws arms), checks function preservation, and measures.
"""
import json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io, onto2, a9qual, gen10, a10tasks, s_sense   # noqa: E402
from onto2 import Onto2                                    # noqa: E402
from a9lex import load_lex2                                # noqa: E402
from a10tasks import GenTasks                              # noqa: E402
from a10qual import Qual, FastJudge                        # noqa: E402
import run_a9 as R                                         # noqa: E402

UPD, NGEN, NEDU, MAXB, CLIP = 25, 64, 64, 20, 5.0
TAU, EMA, WS_D = 0.1, 0.9, 32
START = os.path.join(".tmp", "a10_5", "G-L", "b40.pkl")
ARMS = {"T-ctl": dict(edu=None, ws=False), "T-edu": dict(edu="real", ws=False), "T-edu-shuf": dict(edu="shuf", ws=False),
        "T-ws": dict(edu=None, ws=True), "T-edu+ws": dict(edu="real", ws=True)}
WS_KEYS = ("WS_q", "WS_k", "WS_v")

# contextual definitions fixed at 25% in every arm (others rescaled proportionally)
_m = dict(a10tasks.MIX); _o = 1 - _m["define_ctx"]
a10tasks.MIX = tuple((k, .25 if k == "define_ctx" else v * .75 / _o) for k, v in a10tasks.MIX)


# ---- T-ws: focus-queried associative read over the prompt's trunk states ---------------------------
def softmax(e):
    e = e - e.max(); a = np.exp(e); return a / a.sum()


def ws_forward(p, trh, starts, lens, focus):
    Wq, Wk, Wv = p["WS_q"], p["WS_k"], p["WS_v"]
    Rr, cache = [], []
    for s, l, f in zip(starts, lens, focus):
        M = trh[s:s + l]; hf = M[f]
        q = hf @ Wq; K = M @ Wk; a = softmax(K @ q / np.sqrt(WS_D)); u = a @ M
        sc = np.linalg.norm(hf) / (np.linalg.norm(u) + 1e-8)          # GLM01 norm alignment (scale detached)
        Rr.append(sc * (u @ Wv)); cache.append((s, l, f, M, hf, q, K, a, u, sc))
    return np.stack(Rr), cache


def ws_backward(p, cache, dR, T, H, g):
    Wq, Wk, Wv = p["WS_q"], p["WS_k"], p["WS_v"]
    dh = np.zeros((T, H)); dWq = np.zeros_like(Wq); dWk = np.zeros_like(Wk); dWv = np.zeros_like(Wv)
    for b, (s, l, f, M, hf, q, K, a, u, sc) in enumerate(cache):
        d = dR[b]
        dWv += sc * np.outer(u, d); du = sc * (Wv @ d)
        dM = np.outer(a, du); da = M @ du
        de = a * (da - (a * da).sum()) / np.sqrt(WS_D)
        dq = K.T @ de; dK = np.outer(de, q)
        dWk += M.T @ dK; dM += dK @ Wk.T
        dWq += np.outer(hf, dq); dM[f] += Wq @ dq
        dh[s:s + l] += dM
    for k, v in (("WS_q", dWq), ("WS_k", dWk), ("WS_v", dWv)):
        g[k] = g.get(k, 0) + v
    return dh


WS = {"p": None}
_cond0 = gen10.Decoder.condition


def _cond_ws(trh, starts, lens, focus):
    C = _cond0(trh, starts, lens, focus)
    if WS["p"] is not None:
        Ht = trh.shape[1]; Rr, _ = ws_forward(WS["p"], trh, starts, lens, focus); C = C.copy(); C[:, Ht:] += Rr
    return C


gen10.Decoder.condition = staticmethod(_cond_ws)


def ws_insert(r, seed=1111):
    rng = np.random.default_rng(seed); H = r.p["W2"].shape[1] if "W2" in r.p else 128
    H = 128
    for k, v in (("WS_q", rng.standard_normal((H, WS_D)) / np.sqrt(H)), ("WS_k", rng.standard_normal((H, WS_D)) / np.sqrt(H)),
                 ("WS_v", np.zeros((H, H)))):
        r.p[k] = v; r.opt["m"][k] = np.zeros_like(v); r.opt["v"][k] = np.zeros_like(v)


def gen_obj(o, dec, items, g, ws):
    """gen10.gen_objective (trainable trunk) with the WS path's backward added."""
    ins, tgs, mks = gen10.seqs(dec, items)
    tr, C, Mpad, Mmask = gen10.encode_prompts(o, items)          # C includes the WS read (patched condition)
    loss, cache = dec.forward(C, Mpad, Mmask, ins, tgs, mks)
    gd = {}
    dC, dM = dec.backward(cache, gd)
    Ht = tr.h.shape[1]; foc = [it["focus"] for it in items]
    dh = gen10.Decoder.condition_back(dC, Ht, tr.starts, tr.lens, foc, tr.T)
    if ws:
        _, wc = ws_forward(o.r.p, tr.h, tr.starts, tr.lens, foc)
        dh += ws_backward(o.r.p, wc, dC[:, Ht:], tr.T, Ht, gd)
    return loss, gd, tr, dh


# ---- T-edu: same-POS sense contrast on the trunk ---------------------------------------------------
class SenseEdu:
    def __init__(self, lx, shuffle):
        pool = s_sense.pool(lx, "tr")
        by = {}
        for x in pool:
            by.setdefault((x["word"], lx.cpos[lx.ci[x["concept"]]]), {}).setdefault(x["concept"], []).append(x)
        self.groups = []
        for key, d in sorted(by.items()):
            cs = sorted(c for c in d if len(d[c]) >= s_sense.MINTR)
            if len(cs) >= 2:
                self.groups.append((key[0], cs, {c: d[c] for c in cs}))
        self.shuffle = shuffle
        if shuffle:
            # amend-7: a per-class label permutation is a consistent renaming (prototypes are keyed by the same
            # label), so it is identical to T-edu. Instead reassign examples to senses at random within each word,
            # preserving class sizes: the context-sense correspondence is destroyed, the objective's form is kept.
            rng = np.random.default_rng(31339)
            for gi, (w, cs, d) in enumerate(self.groups):
                xs = [x for c in cs for x in d[c]]
                lab = np.array([j for j, c in enumerate(cs) for _ in d[c]])
                lab = lab[rng.permutation(len(lab))]
                self.groups[gi] = (w, cs, {c: [x for x, l in zip(xs, lab) if l == j] for j, c in enumerate(cs)})

    def label(self, gi, ci):
        return ci

    def prompt(self, x):
        return ["define", x["word"], "in", ":"] + list(x["tokens"]), 4 + x["pos"]

    def init_protos(self, o, cap=20, seed=0):
        rng = np.random.default_rng(seed); P = {}
        items, keys = [], []
        for gi, (w, cs, d) in enumerate(self.groups):
            for ci, c in enumerate(cs):
                xs = d[c]; idx = rng.permutation(len(xs))[:cap]
                for j in idx:
                    items.append(xs[j]); keys.append((gi, self.label(gi, ci)))
        H = []
        for i in range(0, len(items), 512):
            pr = [self.prompt(x) for x in items[i:i + 512]]
            tr = o.trunk([q[0] for q in pr]); H.append(tr.h[np.asarray(tr.starts) + np.array([q[1] for q in pr])])
        H = np.vstack(H); H = H / np.linalg.norm(H, axis=1, keepdims=True)
        for k, h in zip(keys, H):
            P.setdefault(k, []).append(h)
        return {k: np.mean(v, 0) for k, v in P.items()}

    def objective(self, o, g, protos, rng, n=NEDU):
        sel = []
        for _ in range(n):
            gi = int(rng.integers(len(self.groups))); w, cs, d = self.groups[gi]
            ci = int(rng.integers(len(cs))); xs = d[cs[ci]]; sel.append((gi, ci, xs[int(rng.integers(len(xs)))]))
        pr = [self.prompt(x) for _, _, x in sel]
        tr = o.trunk([q[0] for q in pr]); idx = np.asarray(tr.starts) + np.array([q[1] for q in pr])
        X = tr.h[idx]; dX = np.zeros_like(X); loss = 0.0; acc = 0
        for b, (gi, ci, _) in enumerate(sel):
            k = len(self.groups[gi][1]); y = self.label(gi, ci)
            P = np.stack([protos[(gi, j)] for j in range(k)]); P = P / np.linalg.norm(P, axis=1, keepdims=True)
            x = X[b]; nx = np.linalg.norm(x) + 1e-8; xu = x / nx
            lg = P @ xu / TAU; pr_ = softmax(lg); loss -= np.log(pr_[y] + 1e-12); acc += int(lg.argmax() == y)
            dl = pr_.copy(); dl[y] -= 1; dxu = P.T @ dl / TAU
            dX[b] = (dxu - xu * (xu @ dxu)) / nx / n
            protos[(gi, y)] = EMA * protos[(gi, y)] + (1 - EMA) * xu
        dh = np.zeros_like(tr.h); np.add.at(dh, idx, dX)
        gg = {}
        o.bw(tr, dh, gg)
        return loss / n, acc / n, gg


# ---- R6 sense endpoint (A11.1 contrast set, generated text) ------------------------------------------
def sense_endpoint(r, cs, lx, sets, J, ws_on):
    import a11_loc
    L = a11_loc.Ladder(r, cs, lx)
    test = [x for s in sets for x in s["test"]]
    yt = np.array([s["senses"].index(x["concept"]) for s in sets for x in s["test"]])
    sid = np.array([si for si, s in enumerate(sets) for _ in s["test"]])
    out = {}
    for mode in (None, "lex"):
        outs = L.generate(L.states(test, mode)["c"])
        pk = np.array([a11_loc.pick(J, lx, o_, sets[i]["senses"]) for o_, i in zip(outs, sid)])
        out[f"R6_{mode or 'real'}"] = float((pk == yt).mean()); out[f"R6_{mode or 'real'}_nocontent"] = float((pk < 0).mean())
        if mode is None:
            cont = pk >= 0
            out["R6_acc_given_content"] = float((pk[cont] == yt[cont]).mean()) if cont.any() else None
    if ws_on:                                                     # pathway ablation: WS read off
        keep = WS["p"]; WS["p"] = None
        outs = L.generate(L.states(test, None)["c"]); WS["p"] = keep
        pk = np.array([a11_loc.pick(J, lx, o_, sets[i]["senses"]) for o_, i in zip(outs, sid)])
        out["R6_ws_ablated"] = float((pk == yt).mean())
    return out


def main():
    arm, t = sys.argv[1], int(sys.argv[2]); spec = ARMS[arm]; T0 = time.time()
    tmp = os.path.join(HERE, ".tmp", "a11", arm); os.makedirs(tmp, exist_ok=True)
    resd = os.path.join(HERE, "results", "a11", arm); os.makedirs(resd, exist_ok=True)
    import c5
    lx = load_lex2(); lx.rel_sets(False)
    st0 = state_io.load(os.path.join(HERE, "..", "state", R.PARENT)); d0 = st0.digest(); meas = c5.Meas(st0.theta)
    proj = R.load_proj(); T = GenTasks(lx)
    edu = SenseEdu(lx, spec["edu"] == "shuf") if spec["edu"] else None
    if t == 0:
        r, cs, gen = pickle.load(open(os.path.join(HERE, START), "rb"))
        cs = dict(cs, t=0, arm=arm, a11spec=spec, history=[], start11=START, cum_cost={"updates": 0, "items": 0})
        cs.pop("stopped", None)                                # A10.5 stopped G-L at its length cap; A11 starts fresh
        T.cycle = cs.get("def_cycle", 0)
        if spec["ws"]:
            o = Onto2(r, lx, cs["cfg"], 0); probe = T.batch(64, np.random.default_rng(5))
            WS["p"] = None; _, C0, _, _ = gen10.encode_prompts(o, probe)
            ws_insert(r); WS["p"] = r.p; _, C1, _, _ = gen10.encode_prompts(o, probe)
            cs["ws_insert_maxdiff"] = float(np.abs(C1 - C0).max())
            assert cs["ws_insert_maxdiff"] == 0.0, cs["ws_insert_maxdiff"]
        if edu:
            cs["protos"] = edu.init_protos(Onto2(r, lx, cs["cfg"], 0))
        loss, cost, gn = {}, {}, {}
    else:
        r, cs, gen = pickle.load(open(os.path.join(tmp, f"b{t - 1}.pkl"), "rb"))
        assert cs["t"] == t - 1
        if cs.get("stopped"):
            print(f"{arm} stopped at b{t - 1}: {cs['stopped']}"); return
        cs["t"] = t; T.cycle = cs.get("def_cycle", 0)
        WS["p"] = r.p if spec["ws"] else None
        loss, cost, gn = train(r, lx, cs, gen, T, edu, spec, proj)
        cs["def_cycle"] = T.cycle
        for k in cs["cum_cost"]:
            cs["cum_cost"][k] += cost.get(k, 0)
    cfg = cs["cfg"]; dec = gen10.Decoder(r, cs["vocab"], "c")
    Q = Qual(lx, None)
    m, logs = Q.measure(Onto2(r, lx, cfg, 0), dec, causal=(t % 4 == 0))
    a9 = a9qual.gate_summary(a9qual.measure(r, lx, cfg))
    pm = meas(r)
    sets = s_sense.build(lx, np.random.default_rng(2026))
    se = sense_endpoint(r, cs, lx, sets, Q.J, spec["ws"])
    dec_ = []
    nan = any(not np.all(np.isfinite(v)) for v in r.p.values())
    parent_ok = state_io.load(os.path.join(HERE, "..", "state", R.PARENT)).digest() == d0
    if t > 0 and a9["G2a"] < 0.958 - 0.02:
        cs["stopped"] = "preservation"; dec_.append(f"PRESERVE_FAIL G2a={a9['G2a']:.3f}")
    if pm["episodes"]["G"] < 190 or pm["incumbent_unchanged"] < 0.95 or not parent_ok or nan:
        cs["stopped"] = "alarm"; dec_.append(f"ALARM G={pm['episodes']['G']} inc={pm['incumbent_unchanged']} parent={parent_ok} nan={nan}")
    if t >= MAXB:
        cs["stopped"] = "length"; dec_.append("length")
    res = {"arm": arm, "boundary": t, "spec": spec, "loss": loss, "cost": cost, "cum_cost": dict(cs["cum_cost"]), "gen": m,
           "a9": a9, "sense": se, "preservation": {"episodes": pm["episodes"], "incumbent_unchanged": pm["incumbent_unchanged"]},
           "parent_unmodified": parent_ok, "grad_norms": gn, "decision": dec_, "samples": logs["samples"], "probes": logs["probes"],
           "ws_insert_maxdiff": cs.get("ws_insert_maxdiff")}
    res["cpu_s"] = round(time.time() - T0, 1)
    cs["history"].append({"t": t, "R6": se["R6_real"], "G2a": a9["G2a"]})
    pickle.dump((r, cs, gen), open(os.path.join(tmp, f"b{t}.pkl"), "wb"))
    json.dump(res, open(os.path.join(resd, f"b{t}.json"), "w"), indent=1, default=float)
    print(f"{arm} b{t} R6={se['R6_real']:.3f} R6lex={se['R6_lex']:.3f} R6|content={se['R6_acc_given_content']} "
          f"G3={m['G3_acc']:.3f} G3spm={m['G3_samepos_minor_acc']:.3f} G2_mrr={m['G2_mrr']:.3f} G2u={m['G2u_mrr']:.3f} "
          f"G2a={a9['G2a']:.3f} edu_acc={loss.get('edu_acc', float('nan')):.3f} gen={loss.get('gen', float('nan')):.3f} "
          f"wsabl={se.get('R6_ws_ablated')} {dec_} {res['cpu_s']}s", flush=True)
    print("   probes:", " | ".join(f"{p['prompt'][:30]} -> {p['output'][:50]}" for p in res["probes"][:5]), flush=True)


def train(r, lx, cs, gen, T, edu, spec, proj):
    o = Onto2(r, lx, cs["cfg"], 11000 + cs["t"])
    rng = np.random.default_rng(10007 * cs["t"] + 1117)
    w, rho = dict(cs["w"]), cs["rho"]
    cost = {"updates": 0, "items": 0}; losses, gn = {}, {}

    def add(k, v):
        losses[k] = losses.get(k, 0.0) + v / UPD
    for _ in range(UPD):
        g = {}
        add("type_id", o.obj_type_id(g, w["type"], w["id"], rho)); cost["items"] += 192
        for k, f in (("def", o.obj_def), ("syn", o.obj_syn), ("eq", o.obj_eq), ("sense", o.obj_sense)):
            if w.get(k):
                add(k, f(g, w[k], rho)); cost["items"] += 64
        for rel in ("isa", "ant", "part", "attr"):
            if w.get(rel):
                add(rel, o.obj_rel(g, w[rel], rho, rel, n=64 if rel == "isa" else 32)); cost["items"] += 64 if rel == "isa" else 32
        loss, gg, tr, dh = gen_obj(o, gen10.Decoder(r, cs["vocab"], "c"), T.batch(NGEN, rng), {}, spec["ws"])
        o.bw(tr, dh, gg); add("gen", loss); cost["items"] += NGEN
        tn = float(np.sqrt(sum(float((v ** 2).sum()) for v in gg.values())))
        gn["gen_total_max"] = max(gn.get("gen_total_max", 0.0), tn)
        if tn > CLIP:
            gg = {k: v * (CLIP / tn) for k, v in gg.items()}; cost["clipped"] = cost.get("clipped", 0) + 1
        for k, v in gg.items():
            g[k] = g.get(k, 0) + v
        if edu:
            el, ea, ge = edu.objective(o, g, cs["protos"], rng)
            en = float(np.sqrt(sum(float((v ** 2).sum()) for v in ge.values())))
            gn["edu_total_max"] = max(gn.get("edu_total_max", 0.0), en)
            if en > CLIP:
                ge = {k: v * (CLIP / en) for k, v in ge.items()}; cost["edu_clipped"] = cost.get("edu_clipped", 0) + 1
            for k, v in ge.items():
                g[k] = g.get(k, 0) + v
            add("edu", el); add("edu_acc", ea); cost["items"] += NEDU
        b = gen.train_sentences(64, ["A", "B"])
        for k, v in onto2.replay_grad(r, b, set(R.PARENT_KEYS)).items():
            g[k] = g.get(k, 0) + v
        R.adam(r, g, proj=proj); cost["updates"] += 1
    return losses, cost, gn


if __name__ == "__main__":
    main()
