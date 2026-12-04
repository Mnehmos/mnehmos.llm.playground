"""UNI01-ANLU Amendment 10 qualification instruments (REGISTRATION_A10.md §3), dev only.

Every reading is computed from free-running greedy output (decoding from <s>; no answer prefix,
template or forced token), scored by the fixed learner-free TF-IDF judge (a10tasks.Judge).
"""
import math
from collections import Counter
import numpy as np
import gen10
from gen10 import EOS
from a10tasks import Judge, STOP, dev_items


class FastJudge(Judge):
    """The same TF-IDF judge with an inverted index over the gold definitions (identical scores)."""

    def __init__(self, lx):
        super().__init__(lx)
        N = len(lx.concepts); self.N = N
        self.norm = np.array([math.sqrt(sum(x * x for x in d.values())) or 1.0 for d in self.D])
        inv = {}
        for c, d in enumerate(self.D):
            for t, x in d.items():
                inv.setdefault(t, []).append((c, x))
        self.inv = {t: (np.array([c for c, _ in v]), np.array([x for _, x in v])) for t, v in inv.items()}
        self.empty = np.array([not d for d in self.D])

    def all_sims(self, toks):
        v = self.vec(toks); nv = math.sqrt(sum(x * x for x in v.values())) or 1.0
        s = np.zeros(self.N)
        for t, x in v.items():
            if t in self.inv:
                ci, w = self.inv[t]; s[ci] += x * w
        return s / (nv * self.norm)

    def rank(self, toks, target):
        s = self.all_sims(toks)
        return int((s > s[target]).sum() + (s == s[target]).sum())

    def sims(self, toks, cands):
        s = self.all_sims(toks)
        return s[np.asarray(list(cands), int)]


def content(toks):
    return [t for t in toks if t not in STOP]


def f1(pred, gold):
    p, g = Counter(content(pred)), Counter(content(gold))
    ov = sum((p & g).values())
    if not ov:
        return 0.0
    pr, rc = ov / sum(p.values()), ov / sum(g.values())
    return 2 * pr * rc / (pr + rc)


def has_any(out, words):
    s = set(out) | {t.rstrip("s") for t in out}
    return any(w in s or w.replace("_", " ") in s for w in words) or \
        any("_" in w and all(p in s for p in w.split("_")) for w in words)


def repeated(out):
    return bool(out) and Counter(out).most_common(1)[0][1] >= 3


class Qual:
    def __init__(self, lx, gt):
        self.lx, self.gt = lx, gt
        self.D = dev_items(lx)
        self.J = FastJudge(lx)
        # learner-free baseline for G2u: the judge applied to the prompt word alone
        rk = np.array([self.J.rank([it["word"]], it["target"]) for it in self.D["G2u"]])
        self.word_alone_mrr = float((1 / rk).mean())

    def lemmas(self, c):
        return [self.lx.words[w] for w in self.lx.lemmas[c]]

    def parent_words(self, c):
        return [w for p in self.lx.parents.get(c, ()) for w in self.lemmas(p)]

    def defs_block(self, items, outs, pre):
        J, r = self.J, {}
        rk = np.array([J.rank(o, it["target"]) for it, o in zip(items, outs)])
        r[pre + "_mrr"] = float((1 / rk).mean()); r[pre + "_top1"] = float((rk == 1).mean())
        r[pre + "_top10"] = float((rk <= 10).mean())
        r[pre + "_f1"] = float(np.mean([f1(o, self.lx.true_defs[it["target"]]) for it, o in zip(items, outs)]))
        gen = [has_any(o, self.parent_words(it["target"])) for it, o in zip(items, outs) if self.parent_words(it["target"])]
        r[pre + "_genus"] = float(np.mean(gen)) if gen else None; r[pre + "_genus_n"] = len(gen)
        return r, rk

    def g3_pick(self, it, out):
        s = self.J.sims(out, it["senses"])
        return it["senses"][int(np.argmax(s))] if s.max() > 0 else None     # A10.1: no content, no pick

    def measure(self, o, dec, causal=False, seed=0):
        D, lx, J = self.D, self.lx, self.J
        resp = lambda items, **kw: gen10.respond(o, dec, items, **kw)
        outs = {k: resp(D[k]) for k in ("G2", "G2u", "G3", "G4", "G5", "kind", "synonym", "G6")}
        m = {}
        # G1 fluency over every output
        allo = [x for k in outs for x in outs[k]]
        L = np.array([len(x) for x in allo])
        m["G1_eos"] = float(np.mean((L < 24) & (L > 0)))   # non-empty and ended with </s> before the 24-token cap (A10.1)
        m["G1_len"] = float(L.mean()); m["G1_empty"] = float((L == 0).mean())
        bg = [tuple(x[i:i + 2]) for x in allo for i in range(len(x) - 1)]
        m["G1_distinct2"] = float(len(set(bg)) / max(1, len(bg)))
        m["G1_repeat"] = float(np.mean([repeated(x) for x in allo]))
        m["G1_ppl_G2u"] = float(np.exp(nll(o, dec, [dict(it, resp=list(lx.true_defs[it["target"]])) for it in D["G2u"]])))
        # G2 / G2u
        r2, rk2 = self.defs_block(D["G2"], outs["G2"], "G2"); m.update(r2)
        r2u, _ = self.defs_block(D["G2u"], outs["G2u"], "G2u"); m.update(r2u)
        m["G2u_word_alone_mrr"] = self.word_alone_mrr
        # G3 contextual concepts, with context ablation (prompt without the sentence)
        picks = [self.g3_pick(it, x) for it, x in zip(D["G3"], outs["G3"])]
        abl_items = [{"prompt": ["define", it["word"]], "focus": 1} for it in D["G3"]]
        abl = [self.g3_pick(it, x) for it, x in zip(D["G3"], resp(abl_items))]
        cor = np.array([p == it["target"] for p, it in zip(picks, D["G3"])])
        mfs = np.array([it["target"] == it["mfs"] for it in D["G3"]])
        minor = ~mfs; sp = np.array([it["samepos"] for it in D["G3"]])
        m["G3_acc"] = float(cor.mean()); m["G3_mfs_baseline"] = float(mfs.mean())
        m["G3_pred_mfs_rate"] = float(np.mean([p == it["mfs"] for p, it in zip(picks, D["G3"])]))
        m["G3_minor_acc"] = float(cor[minor].mean())
        m["G3_samepos_minor_acc"] = float(cor[minor & sp].mean()); m["G3_samepos_minor_n"] = int((minor & sp).sum())
        m["G3_samepos_acc"] = float(cor[sp].mean()); m["G3_samepos_n"] = int(sp.sum())
        flips = np.array([a != p for a, p in zip(abl, picks)])
        m["G3_ablate_flip_correct"] = float(flips[cor].mean()) if cor.any() else None
        m["G3_ablate_flip_correct_minor"] = float(flips[cor & minor].mean()) if (cor & minor).any() else None
        # G4 compositions
        head_items = [{"prompt": ["define", it["head_word"]], "focus": 1} for it in D["G4"]]
        hout = resp(head_items)
        rk4 = np.array([J.rank(x, it["target"]) for it, x in zip(D["G4"], outs["G4"])])
        m["G4_head_mrr"] = float((1 / rk4).mean()); m["G4_head_top10"] = float((rk4 <= 10).mean())
        m["G4_head_hit"] = float(np.mean([has_any(x, [it["head_word"]] + self.parent_words(it["target"]))
                                          for it, x in zip(D["G4"], outs["G4"])]))
        m["G4_modifier_influence"] = float(np.mean([x != h for x, h in zip(outs["G4"], hout)]))
        m["G4_mod_mention"] = float(np.mean([it["mod"] in x for it, x in zip(D["G4"], outs["G4"])]))
        # G5 inference in language (first generated token)
        first = [x[0] if x else "" for x in outs["G5"]]
        ok = np.array([f == it["ans"] for f, it in zip(first, D["G5"])])
        kind = np.array([it["kind"] for it in D["G5"]])
        neg = (kind == "reversed") | (kind == "random")
        for k in ("direct", "hop2", "reversed", "random"):
            m[f"G5_acc_{k}"] = float(ok[kind == k].mean())
        m["G5_bal_direct"] = float((ok[kind == "direct"].mean() + ok[neg].mean()) / 2)
        m["G5_bal_hop2"] = float((ok[kind == "hop2"].mean() + ok[neg].mean()) / 2)
        m["G5_yes_rate"] = float(np.mean([f == "yes" for f in first]))
        m["G5_wellformed"] = float(np.mean([f in ("yes", "no") for f in first]))
        m["G5_kind_parent_hit"] = float(np.mean([has_any(x, it["parents"]) for it, x in zip(D["kind"], outs["kind"])]))
        m["G5_synonym_hit"] = float(np.mean([has_any(x, it["ok"]) for it, x in zip(D["synonym"], outs["synonym"])]))
        # G6 probes: the reading of each probe's own task
        probes = []
        for it, x in zip(D["G6"], outs["G6"]):
            wf = len(x) > 0 and len(x) < 24 and not repeated(x)
            probes.append({"prompt": " ".join(it["prompt"]), "split": it["split"], "task": it["task"],
                           "output": " ".join(x), "wellformed": wf, "on_topic": self.probe_ok(it, x)})
        m["G6_pass"] = int(sum(p["wellformed"] and p["on_topic"] for p in probes))
        m["gen_satisfaction"] = float(np.mean([m["G2_top10"], m["G3_acc"], m["G4_head_hit"], m["G5_bal_direct"], m["G1_eos"]]))
        # causal tests of concept access
        if causal and dec.cond != "prefix":
            n = len(D["G2"]); sw = np.roll(np.arange(n), 1)
            so = resp(D["G2"], swap=sw)
            tow = [J.sims(x, [D["G2"][sw[b]]["target"], D["G2"][b]["target"]]) for b, x in enumerate(so)]
            m["C_subst_follows"] = float(np.mean([a > b for a, b in tow]))
            po = resp(D["G2"], patch_focus=sw)          # A10.2: focus-only activation patch
            tp = [J.sims(x, [D["G2"][sw[b]]["target"], D["G2"][b]["target"]]) for b, x in enumerate(po)]
            m["C_patch_focus_follows"] = float(np.mean([a > b for a, b in tp]))
            m["C_patch_focus_changed"] = float(np.mean([x != y for x, y in zip(po, outs["G2"])]))
            zo = resp(D["G2"], zero_c=True)
            rz = np.array([J.rank(x, it["target"]) for it, x in zip(D["G2"], zo)])
            m["C_zero_c_mrr_drop"] = m["G2_mrr"] - float((1 / rz).mean())
            fo = resp(D["G2"], zero_focus=True)
            rf = np.array([J.rank(x, it["target"]) for it, x in zip(D["G2"], fo)])
            m["C_focus_ablate_G2_mrr_drop"] = m["G2_mrr"] - float((1 / rf).mean())
            f3 = [self.g3_pick(it, x) for it, x in zip(D["G3"], resp(D["G3"], zero_focus=True))]
            m["C_focus_ablate_G3_acc_drop"] = m["G3_acc"] - float(np.mean([p == it["target"] for p, it in zip(f3, D["G3"])]))
        # samples: 8 per task, fixed indices
        rng = np.random.default_rng(seed)
        samples = {}
        for k in ("G2", "G2u", "G3", "G4", "G5", "kind", "synonym"):
            idx = np.random.default_rng(7).choice(len(D[k]), 8, replace=False)
            samples[k] = [{"prompt": " ".join(D[k][i]["prompt"][:40]), "output": " ".join(outs[k][i]),
                           **({"gold": " ".join(lx.true_defs[D[k][i]["target"]])} if "target" in D[k][i] else {})}
                          for i in idx]
        return m, {"samples": samples, "probes": probes}

    def probe_ok(self, it, x):
        lx, J = self.lx, self.J
        t = it["task"]
        if it["split"] == "train":
            if t in ("yesno",):
                return bool(x) and x[0] == it["gold"][0]
            return f1(x, it["gold"]) >= 0.5 or (t in ("synonym", "opposite") and bool(x) and x[0] == it["gold"][0])
        src = next(d for d in self.D[t] if d["prompt"] == it["prompt"])
        if t in ("G2", "G2u"):
            return J.rank(x, src["target"]) <= 10
        if t == "G3":
            return self.g3_pick(src, x) == src["target"]
        if t == "G4":
            return has_any(x, [src["head_word"]] + self.parent_words(src["target"]))
        if t == "G5":
            return bool(x) and x[0] == src["ans"]
        if t == "kind":
            return has_any(x, src["parents"])
        if t == "synonym":
            return has_any(x, src["ok"])
        return False


def nll(o, dec, items):
    """Teacher-forced mean NLL of gold responses (reported only)."""
    ins, tgs, mks = gen10.seqs(dec, items)
    if dec.cond == "prefix":
        loss, _ = dec.forward(None, None, None, ins, tgs, mks)
    else:
        tr, C, Mpad, Mmask = gen10.encode_prompts(o, items)
        loss, _ = dec.forward(C, Mpad, Mmask, ins, tgs, mks)
    return loss
