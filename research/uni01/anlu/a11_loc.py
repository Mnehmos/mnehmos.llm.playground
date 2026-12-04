"""A11.1 localization ladder: where is contextual sense lost?  REGISTRATION_A11.md §3 (+ amend-1).

    python a11_loc.py <label> <state.pkl>

Reads a state and never writes it. On the ANLU-S-1 balanced same-POS contrast sets it measures sense
decodability at R1 (trunk focus state; sentence alone and under the define prompt), R2 (mean M), R3 (c),
R4 (decoder s0), R5 (decoder state emitting the first token), and R6 (free-running generated text),
each against shortcut floors F-lex (context zeroed) and F-frame (context content words zeroed).
Then oracle conditioning (O-cent, O-ex) and causal sense transfer (donor sense; O-real, O-rand controls).
Output: results/a11/loc/<label>.json
"""
import json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import gen10, s_sense                          # noqa: E402
from onto2 import Onto2                        # noqa: E402
from a9lex import load_lex2                    # noqa: E402
from a10tasks import STOP                      # noqa: E402
from a10qual import FastJudge                  # noqa: E402
from gen10 import BOS                          # noqa: E402

CH = 256


def unit(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def is_frame(t):
    return t in STOP or not any(ch.isalnum() for ch in t)


class Ladder:
    def __init__(self, r, cs, lx):
        self.r, self.lx = r, lx
        self.o = Onto2(r, lx, cs["cfg"], 0)
        self.dec = gen10.Decoder(r, cs["vocab"], cs["spec"]["cond"])
        self.p = r.p

    def prompt(self, x, define=True):
        if define:
            return ["define", x["word"], "in", ":"] + list(x["tokens"]), 4 + x["pos"], 4
        return list(x["tokens"]), x["pos"], 0

    def zero_idx(self, x, off, mode):
        if mode is None:
            return []
        idx = []
        for k, t in enumerate(x["tokens"]):
            if k == x["pos"]:
                continue
            if mode == "lex" or (mode == "frame" and not is_frame(t)):
                idx.append(off + k)
        return idx

    def states(self, xs, mode=None, define=True):
        """Returns dict of read points for items xs under zeroing mode (None / 'lex' / 'frame')."""
        out = {k: [] for k in ("h", "mean", "c", "s0", "s1")}
        for i in range(0, len(xs), CH):
            ch = xs[i:i + CH]
            pr = [self.prompt(x, define) for x in ch]
            st = np.concatenate([[0], np.cumsum([len(q[0]) for q in pr])[:-1]])
            zero = [int(s + j) for s, x, q in zip(st, ch, pr) for j in self.zero_idx(x, q[2], mode)] or None
            tr = self.o.trunk([q[0] for q in pr], zero=zero)
            foc = [q[1] for q in pr]
            C = gen10.Decoder.condition(tr.h, tr.starts, tr.lens, foc)
            Ht = tr.h.shape[1]
            out["h"].append(C[:, Ht:]); out["mean"].append(C[:, :Ht]); out["c"].append(C)
            if define:
                s0, s1 = self.dec_states(C)
                out["s0"].append(s0); out["s1"].append(s1)
        return {k: np.vstack(v) for k, v in out.items() if v}

    def dec_states(self, C):
        p, Hd, d = self.p, self.dec.Hd, self.dec
        s0 = np.tanh(C @ p["G_Wc0"] + p["G_b0"])
        x = d.emb([BOS] * C.shape[0])
        gg = np.hstack([x, C]) @ p["G_Wu"] + p["G_b"]
        zr = gen10.sig(gg[:, :2 * Hd] + s0 @ p["G_Wszr"]); z, r_ = zr[:, :Hd], zr[:, Hd:]
        n = np.tanh(gg[:, 2 * Hd:] + (r_ * s0) @ p["G_Wsn"])
        return s0, (1 - z) * n + z * s0

    def generate(self, C):
        outs = []
        for i in range(0, len(C), CH):
            o, _ = self.dec.generate(C[i:i + CH], max_len=24)
            outs += o
        return outs


# ---- probes ------------------------------------------------------------------------------------
def lin_probe(Xm, ym, Xt, k, iters=200, lr=0.5):
    Xm, Xt = unit(Xm), unit(Xt)
    n, d = Xm.shape
    W = np.zeros((d, k)); b = np.zeros(k); Y = np.eye(k)[ym]
    for _ in range(iters):
        L = Xm @ W + b; L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        W -= lr * (Xm.T @ G + W / n); b -= lr * G.sum(0)
    return (Xt @ W + b).argmax(1)


def probes(sets, M, T):
    """M, T: read-point arrays over memory / test items in set order. Returns accuracy per probe."""
    hits = {"centroid": 0, "lin": 0, "knn": 0}; n = 0; im = it = 0
    for s in sets:
        k = len(s["senses"])
        ym = np.array([j for j, c in enumerate(s["senses"]) for _ in s["mem"][c]])
        Xm = M[im:im + len(ym)]; im += len(ym)
        nt = len(s["test"]); Xt = T[it:it + nt]; it += nt
        yt = np.array([s["senses"].index(x["concept"]) for x in s["test"]])
        Cn = unit(np.stack([Xm[ym == j].mean(0) for j in range(k)]))
        hits["centroid"] += int((unit(Xt) @ Cn.T).argmax(1).__eq__(yt).sum())
        hits["lin"] += int((lin_probe(Xm, ym, Xt, k) == yt).sum())
        S = unit(Xt) @ unit(Xm).T
        nn = np.argsort(-S, 1)[:, :5]
        pred = np.array([np.bincount(ym[r], minlength=k).argmax() for r in nn])
        hits["knn"] += int((pred == yt).sum()); n += nt
    return {k: v / n for k, v in hits.items()}


def pick(J, lx, out, senses):
    s = J.sims(out, [lx.ci[c] for c in senses])
    return int(np.argmax(s)) if s.max() > 0 else -1


def main():
    label, path = sys.argv[1], sys.argv[2]
    od = os.path.join(HERE, "results", "a11", "loc"); os.makedirs(od, exist_ok=True)
    t0 = time.time()
    r, cs, _ = pickle.load(open(path, "rb"))
    lx = load_lex2(); lx.rel_sets(False)
    sets = s_sense.build(lx, np.random.default_rng(2026))
    test = [x for s in sets for x in s["test"]]
    mem = [x for s in sets for c in s["senses"] for x in s["mem"][c]]
    L = Ladder(r, cs, lx); J = FastJudge(lx)
    yt = np.array([s["senses"].index(x["concept"]) for s in sets for x in s["test"]])
    sid = np.array([si for si, s in enumerate(sets) for _ in s["test"]])
    chance = float(np.mean([1 / len(sets[i]["senses"]) for i in sid]))
    res = {"label": label, "state": os.path.relpath(path, HERE), "n_test": len(test), "n_mem": len(mem),
           "n_sets": len(sets), "chance": chance, "ladder": {}}
    print(label, "sets", len(sets), "test", len(test), "mem", len(mem), "chance", round(chance, 3), flush=True)

    # R1 under the sentence-alone prompt (as S-2)
    for mode in (None, "lex", "frame"):
        Sm, St = L.states(mem, mode, define=False), L.states(test, mode, define=False)
        res["ladder"][f"R1sent|{mode or 'real'}"] = probes(sets, Sm["h"], St["h"])
    # R1..R5 under the define prompt
    keep = {}
    for mode in (None, "lex", "frame"):
        Sm, St = L.states(mem, mode), L.states(test, mode)
        for rp, key in (("R1", "h"), ("R2", "mean"), ("R3", "c"), ("R4", "s0"), ("R5", "s1")):
            res["ladder"][f"{rp}|{mode or 'real'}"] = probes(sets, Sm[key], St[key])
        keep[mode] = (Sm, St)
        print(label, mode, {k: {a: round(b, 3) for a, b in v.items()} for k, v in res["ladder"].items() if k.endswith(mode or "real")}, flush=True)

    # R6 generated text, real and floors
    gen = {}
    for mode in (None, "lex", "frame"):
        outs = L.generate(keep[mode][1]["c"])
        pk = np.array([pick(J, lx, o, sets[i]["senses"]) for o, i in zip(outs, sid)])
        res["ladder"][f"R6|{mode or 'real'}"] = {"acc": float((pk == yt).mean()), "no_content": float((pk < 0).mean())}
        gen[mode] = outs
    res["samples"] = [" ".join(L.prompt(x)[0]) + " -> " + " ".join(o) for x, o in zip(test[:12], gen[None][:12])]
    print(label, "R6", {k: v for k, v in res["ladder"].items() if k.startswith("R6")}, flush=True)

    # oracles: replace the focus half of c
    Sm, St = keep[None]; Ht = St["h"].shape[1]
    hm = Sm["h"]; mi = 0; cent = {}; ex = {}
    rng = np.random.default_rng(1101)
    for si, s in enumerate(sets):
        for c in s["senses"]:
            m = len(s["mem"][c]); cent[(si, c)] = hm[mi:mi + m].mean(0); ex[(si, c)] = hm[mi + rng.integers(m)]; mi += m
    Creal = St["c"]; nrm = np.linalg.norm(Creal[:, Ht:], axis=1, keepdims=True)
    real_out = gen[None]

    def with_focus(F):
        C = Creal.copy(); C[:, Ht:] = unit(F) * nrm; return C

    def run(F, tag, target_idx):
        outs = L.generate(with_focus(F))
        pk = np.array([pick(J, lx, o, sets[i]["senses"]) for o, i in zip(outs, sid)])
        changed = np.array([o != q for o, q in zip(outs, real_out)])
        rr = {"pick_target": float((pk == target_idx).mean()), "pick_gold": float((pk == yt).mean()),
              "changed": float(changed.mean()), "no_content": float((pk < 0).mean())}
        return rr, outs, pk

    items = [(si, x) for si, s in enumerate(sets) for x in s["test"]]
    Fc = np.stack([cent[(si, x["concept"])] for si, x in items])
    Fe = np.stack([ex[(si, x["concept"])] for si, x in items])
    res["oracle"] = {}
    res["oracle"]["O-cent"], _, _ = run(Fc, "O-cent", yt)
    res["oracle"]["O-ex"], _, _ = run(Fe, "O-ex", yt)
    # causal transfer: donor = a different sense of the same word
    donor = np.array([(yt[j] + 1 + rng.integers(len(sets[si]["senses"]) - 1)) % len(sets[si]["senses"])
                      for j, (si, _) in enumerate(items)])
    Fd = np.stack([cent[(si, sets[si]["senses"][d])] for (si, _), d in zip(items, donor)])
    tr_res, d_out, d_pk = run(Fd, "donor", donor)
    dids = [lx.ci[sets[si]["senses"][d]] for (si, _), d in zip(items, donor)]
    s_new = np.array([J.sims(o, [c])[0] for o, c in zip(d_out, dids)])
    s_old = np.array([J.sims(o, [c])[0] for o, c in zip(real_out, dids)])
    tr_res["follows"] = tr_res.pop("pick_target")
    tr_res["follows_meaningful"] = float(((d_pk == donor) & (s_new - s_old >= 0.05)).mean())
    tr_res["donor_chance"] = chance
    res["transfer"] = {"donor": tr_res}
    # controls: O-real (another real state of the gold sense) and O-rand (unrelated same-POS concept)
    res["transfer"]["O-real"], _, _ = run(Fe, "O-real", yt)
    pos_keys = {}
    for (si, c) in cent:
        pos_keys.setdefault(sets[si]["pos"], []).append((si, c))
    Fr = []
    for si, x in items:
        cand = [k for k in pos_keys[sets[si]["pos"]] if k[0] != si]
        Fr.append(cent[cand[rng.integers(len(cand))]])
    res["transfer"]["O-rand"], _, _ = run(np.stack(Fr), "O-rand", yt)
    res["sec"] = time.time() - t0
    print(label, "oracle", res["oracle"], "transfer", res["transfer"], flush=True)
    json.dump(res, open(os.path.join(od, f"{label}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
