"""UNI01-Q3 execution (Amendment 2). One boundary, one seed per invocation:

    python run_q3.py <boundary 0..4> <seed 810|811|812>

b0 builds arm states (and measures E after its edit). b1..b4 run 25 updates per arm and measure.
Temporary states: $Q3_TMP (default q3/.q3_tmp, not committed). Results: results/b<t>_s<seed>.json.
Development probes only; q3test, the sealed probes and q2test are never built or read here.
"""
import copy, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", "../q0", "../q1", "../q2", "."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io, diagnose as dg, instruments as ins           # noqa: E402
from episodes import Gen, Names, lexicon                      # noqa: E402
from lang import R as RID, INTENTS                            # noqa: E402
from model import Reader                                      # noqa: E402
from phase_c import Flat, grad, B1, B2, EPS, LR               # noqa: E402
import c5                                                     # noqa: E402
import q3suite as qs                                          # noqa: E402

PARENT, ARMS, UPD, NADD = "q1_b100", "ABCDEF", 25, 8
TMP = os.environ.get("Q3_TMP", os.path.join(HERE, ".q3_tmp")); OUT = os.path.join(HERE, "results")
os.makedirs(TMP, exist_ok=True); os.makedirs(OUT, exist_ok=True)
NEW, REF, ARG = RID["NEW"], RID["REF"], RID["ARG"]
DEF, REV, QRY, FORGET = (INTENTS.index(x) for x in ("DEF", "REV", "QRY", "FORGET"))


class NowMasked(Reader):
    """Arm E compiled input rule: the token "now" contributes no input features."""
    def _batch(self, sents):
        toks, A, src, sid = super()._batch(sents)
        for i, t in enumerate(toks):
            if t == "now":
                A[i] = 0.0
        return toks, A, src, sid


def kbit_rows(F, r):
    """Flat indices of the W1 weights fed by the K bit (one input column per context offset)."""
    W = np.zeros(r.p["W1"].shape); Wv = W.reshape(2 * dg.CTX + 1, r.F, -1); Wv[:, r.F - 1, :] = 1
    full = {k: np.zeros(v.shape) for k, v in r.p.items()}; full["W1"] = W
    return np.flatnonzero(F.vec(full))


# ---- data sources ---------------------------------------------------------------------------
def pairs_flat(pairs):
    return [x for pr in pairs for x in pr]


class Source:
    def __init__(self, arm, seed):
        self.arm, self.seed = arm, seed
        self.gen = Gen(seed + 100, Names(100, lexicon()))
        if arm == "B":
            pool = Gen(seed + 200, Names(100, lexicon())).train_sentences(6000, ["A", "B"])
            self.byint = {i: [s for s in pool if s["intent"] == i] for i in range(len(INTENTS))}
            self.rng = np.random.default_rng(seed + 300)
        if arm == "C":
            cur = qs.curriculum_pairs(66_000 + seed, 58, qs.PROBES_ALL, offset=3000)
            allp = [pr for k in qs.PROBES_ALL for pr in cur[k]]
            self.rng = np.random.default_rng(seed + 400); self.queue = [allp[i] for i in self.rng.permutation(len(allp))]
        self.selected = []

    def take(self, t, u):
        """The 8 arm-specific sentences for update u (0..24) of boundary t."""
        if self.arm in ("A", "E"):
            return self.gen.train_sentences(NADD, ["A", "B"])
        if self.arm == "B":
            return [self.byint[i][int(self.rng.integers(len(self.byint[i])))] for i in range(4) for _ in range(2)]
        if self.arm == "C":
            k = ((t - 1) * UPD + u) * 4
            return pairs_flat(self.queue[k:k + 4])
        return pairs_flat(self.selected[u * 4:(u + 1) * 4])     # D, F


def pair_scores(r, pairs):
    """Loss of the current learner on the targeted decisions (name/arg roles, intent), per pair."""
    S = pairs_flat(pairs)
    _, _, rl, _, il = dg.run_reader(r, S)
    lsm = lambda z: z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
    lr_, li = lsm(rl), lsm(il)
    roles = np.array([x for s in S for x in s["roles"]]); tgt = np.isin(roles, (NEW, REF, ARG))
    tok_loss = -lr_[np.arange(len(roles)), roles] * tgt
    off, per = 0, []
    for j, s in enumerate(S):
        L = len(s["tokens"]); per.append(tok_loss[off:off + L].sum() - li[j, s["intent"]]); off += L
    per = np.array(per)
    return per[0::2] + per[1::2], len(S), sum(len(s["tokens"]) for s in S)


# ---- measurement ------------------------------------------------------------------------------
def score_probes(r, probes):
    out = {}
    for key, S in probes.items():
        kind = key.split("/")[0]
        _, _, rl, _, il = dg.run_reader(r, S)
        pr, pi = rl.argmax(1), il.argmax(1)
        off, ok, wrong = 0, [], []
        for j, s in enumerate(S):
            L = len(s["tokens"]); ro = np.array(s["roles"]); p = pr[off:off + L]; off += L
            nm = int(np.flatnonzero(np.isin(ro, (NEW, REF)))[0]); arg = np.flatnonzero(ro == ARG)
            it = pi[j]
            if kind == "HK_def_known":
                ok.append(p[nm] == NEW and it == DEF); wrong.append(p[nm] == REF)
            elif kind == "HK_rev_unknown":
                ok.append(p[nm] == NEW and it == REV); wrong.append(it == DEF)
            elif kind == "HK_forget_unknown":
                ok.append(p[nm] == REF and it == FORGET); wrong.append(p[nm] == NEW)
            elif kind == "HN_now_nonrev":
                ok.append(it == s["intent"]); wrong.append(it == REV)
            elif kind == "HN_rev_without_now":
                ok.append(it == REV and p[nm] == NEW); wrong.append(it != REV)
            elif kind == "HT_numword_arg":
                ok.append(bool((p[arg] == ARG).all())); wrong.append(not (p[arg] == ARG).all())
            elif kind == "HT_order":
                good = bool((p[arg] == ARG).all()) and p[nm] == REF and it == QRY
                ok.append(good); wrong.append(not good)
        out[key] = {"intended": round(float(np.mean(ok)), 4), "wrong_rule": round(float(np.mean(wrong)), 4)}
    return out


def control_of(key, s, rng):
    """Amendment 3 control item: the same probe item with the cue set as training would set it
    (membership consistent, "now" removed/added, digit argument, name-first order), same labels."""
    kind, fr = key.split("/")
    b = {k: (list(v) if isinstance(v, list) else v) for k, v in s.items()}
    ro = s["roles"]; nm = int(np.flatnonzero(np.isin(ro, (NEW, REF)))[0])
    if kind.startswith("HK"):
        b["known"] = [1 - k if i == nm else k for i, k in enumerate(s["known"])]
    elif kind == "HN_now_nonrev":
        for key_ in ("tokens", "roles", "values", "known"):
            b[key_] = b[key_][1:]
    elif kind == "HN_rev_without_now":
        b["tokens"] = ["now"] + b["tokens"]; b["roles"] = [0] + b["roles"]; b["values"] = [-1] + b["values"]; b["known"] = [0] + b["known"]
    elif kind == "HT_numword_arg":
        b["tokens"] = [str(v) if r == ARG else t for t, r, v in zip(s["tokens"], ro, s["values"])]
    elif kind == "HT_order":
        x = [(t, "ARG", v) for t, r, v in zip(s["tokens"], ro, s["values"]) if r == ARG]
        frames = qs.frame_sets()[0 if fr == "familiar" else 1]["qry"]
        b = qs._known(qs.finish(frames[int(rng.integers(len(frames)))](rng, s["tokens"][nm], x), "QRY"), {s["tokens"][nm]})
    return b


def geometry(r, sents):
    H, _, _, _, _ = dg.run_reader(r, sents)
    H = np.asarray(H); off, pooled = 0, []
    for s in sents:
        L = len(s["tokens"]); pooled.append(H[off:off + L].mean(0)); off += L
    P = np.array(pooled); ev = np.clip(np.linalg.eigvalsh(np.cov(P.T)), 0, None)
    return {"scale_mean_norm": round(float(np.linalg.norm(P, axis=1).mean()), 4),
            "effective_rank": round(float(ev.sum() ** 2 / (ev ** 2).sum()), 3)}


class Meas:
    def __init__(self, r0):
        self.m = c5.Meas(r0); self.dev, _ = qs.build_dev_probes()
        self.CD = self.m.E.CD; self.C = self.m.E.panels["C"]
        rng = np.random.default_rng(68_000)
        self.ctrl = {k: [control_of(k, x, rng) for x in v] for k, v in self.dev.items()}   # Amendment 3
        self.probe_tokens = sum(len(s["tokens"]) for v in self.dev.values() for s in v)

    def __call__(self, r, prev=None):
        m = self.m(r, prev)
        m["probes"] = score_probes(r, self.dev)
        m["controls"] = score_probes(r, self.ctrl)
        m["geometry"] = geometry(r, self.CD)
        cf = ins.cf_membership(r, self.C)
        m["cf_membership"] = {k: cf[k] for k in ("intent_invariance", "role_invariance")} if cf else None
        return m


# ---- training ---------------------------------------------------------------------------------
def train(x, F, src, base, t, proj=None, frozen=None):
    r = x["r"]; theta = F.vec(r.p); nt = 0
    for u in range(UPD):
        b = base.train_sentences(32, ["A", "B"]) + src.take(t, u)
        nt += sum(len(s["tokens"]) for s in b)
        g = F.vec(grad(r, b, {"value_aux": 1.0}))
        x["m"] = B1 * x["m"] + (1 - B1) * g; x["v"] = B2 * x["v"] + (1 - B2) * g * g; x["t"] += 1
        d = -LR * (x["m"] / (1 - B1 ** x["t"])) / (np.sqrt(x["v"] / (1 - B2 ** x["t"])) + EPS)
        if proj is not None:
            d = proj(d)
        if frozen is not None:
            d[frozen] = 0.0
        theta = theta + d
        r.p = {k: v.copy() for k, v in F.unvec(theta).items()}
    x["r"] = r
    return nt


def block_bases(r0, F):
    """C5's block-local bases (parent sketch, cotangent seed 0). Loaded from the C5 run if present,
    otherwise recomputed deterministically and cached."""
    for d in (os.path.join(HERE, "..", "q2", ".c5_tmp"), TMP):
        f = os.path.join(d, "blocks.pkl")
        if os.path.exists(f):
            return pickle.load(open(f, "rb"))
    U, s = c5.sketch(r0, F, c5.prot_set(), c5.K, seed=0)
    B = c5.blocks(F, U.astype(np.float32), s)[0]
    pickle.dump(B, open(os.path.join(TMP, "blocks.pkl"), "wb"), protocol=4)
    return B


def path(seed):
    return os.path.join(TMP, f"arms_{seed}.pkl")


def main(t, seed):
    t0 = time.process_time()
    st = state_io.load(os.path.join(HERE, "..", "state", PARENT)); d0 = st.digest(); r0 = st.theta
    F = Flat(r0); M = Meas(r0); n = sum(F.sizes)
    R = {"boundary": t, "seed": seed, "arms": {}}
    if t == 0:
        arms = {}
        for a in ARMS:
            arms[a] = {"r": copy.deepcopy(r0), "m": np.zeros(n), "v": np.zeros(n), "t": 0, "stopped": False,
                       "src": Source(a, seed), "base": Gen(seed, Names(100, lexicon())), "cost": {"added_sentences": 0, "updates": 0, "train_tokens": 0,
                                                        "selection_passes": 0, "protection_passes": 0, "edited_params": 0,
                                                        "compiled_rules": 0, "eval_measurements": 0}}
        e = arms["E"]; e["r"].__class__ = NowMasked
        idx = kbit_rows(F, e["r"]); th = F.vec(e["r"].p); th[idx] = 0.0
        e["r"].p = {k: v.copy() for k, v in F.unvec(th).items()}
        e["frozen"] = idx; e["cost"]["edited_params"] = int(len(idx)); e["cost"]["compiled_rules"] = 1
        arms["F"]["cost"]["protection_passes"] = c5.K * c5.toks(c5.prot_set())
        R["parent"] = M(r0)
        R["arms"]["E_after_edit"] = M(e["r"])
        R["kbit_params"] = int(len(idx))
        pickle.dump({"arms": arms}, open(path(seed), "wb"), protocol=4)
    else:
        arms = pickle.load(open(path(seed), "rb"))["arms"]
        blocks = c5.blockproj(block_bases(r0, F))
        for a in ARMS:
            x = arms[a]
            if x["stopped"]:
                R["arms"][a] = {"stopped": True}; continue
            ts = time.process_time()
            if a in ("D", "F"):
                pool = qs.curriculum_pairs(67_000 + 10 * seed + t + (100 if a == "F" else 0), 200, qs.PROBES_ALL, offset=3000)
                allp = [pr for k in qs.PROBES_ALL for pr in pool[k]]
                sc, _, ntok = pair_scores(x["r"], allp)
                top = np.argsort(-sc)[:UPD * 4]
                x["src"].selected = [allp[i] for i in top]
                x["cost"]["selection_passes"] += ntok
                sel_kinds = {}
                for i in top:
                    k = qs.PROBES_ALL[i // 200]; sel_kinds[k] = sel_kinds.get(k, 0) + 1
            prev = x.get("dec"); th0 = F.vec(x["r"].p)
            nt = train(x, F, x["src"], x["base"], t, proj=blocks if a == "F" else None, frozen=x.get("frozen"))
            x["cost"]["train_tokens"] += nt; x["cost"]["updates"] += UPD; x["cost"]["added_sentences"] += UPD * NADD
            th = F.vec(x["r"].p)
            if not np.all(np.isfinite(th)):
                x["stopped"] = True; R["arms"][a] = {"stopped": True, "reason": "non-finite"}; continue
            m = M(x["r"], prev); x["cost"]["eval_measurements"] += 1
            x["dec"] = M.m.dec(x["r"])
            if m["incumbent_unchanged"] < 0.90:
                x["stopped"] = True; m["stopped_after"] = "incumbent_unchanged < 0.90"
            m["step_norm"] = float(np.linalg.norm(th - th0)); m["cost_to_date"] = dict(x["cost"])
            if a in ("D", "F"):
                m["selected_kinds"] = sel_kinds
            m["cpu_s"] = round(time.process_time() - ts, 1)
            R["arms"][a] = m
            pv = m["probes"]
            print(t, seed, a, m["episodes"], round(m["incumbent_unchanged"], 4),
                  {k.replace("/novel", ""): v["intended"] for k, v in pv.items() if k.endswith("novel")}, flush=True)
        pickle.dump({"arms": arms}, open(path(seed), "wb"), protocol=4)
    assert state_io.load(os.path.join(HERE, "..", "state", PARENT)).digest() == d0
    R["cpu_s"] = round(time.process_time() - t0, 1)
    json.dump(R, open(os.path.join(OUT, f"b{t}_s{seed}.json"), "w"), indent=1, default=float)
    print("done", t, seed, R["cpu_s"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
