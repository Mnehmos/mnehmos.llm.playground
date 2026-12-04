"""UNI01-Q3 preparation: sealed suite, sealed disagreement probes, active-curriculum candidates.

python q3suite.py  -> SEALED.json (digests and mechanical audits only; no learner is evaluated here)

Hypotheses (enumerated mechanically from training co-occurrence, see REGISTRATION.md Amendment 1):
  HK  role/intent from K membership     vs from syntax   (DEF names always unknown, REV/FORGET always known)
  HN  REV intent from the token "now"   vs from syntax   ("now" occurs only in REV sentences)
  HT  ARG role from token type (digit)  vs from slot     (number words are 11% of ARG tokens)
Probes are sentence-level, labelled by the intended semantics, and sealed: they are measured once,
at Q3 qualification. The curriculum uses training frames, training vocabulary and training-pool
names only, and is checked mechanically for disjointness from every sealed item.
"""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("../q0", "../q1"):
    sys.path.insert(0, os.path.join(HERE, p))
from lang import P, NOVAL, FRAMES, NUMW, steps_phrase, finish, name_pool, R as RID   # noqa: E402
from episodes import Names, lexicon, affine_steps                           # noqa: E402
import suite                                                                # noqa: E402

N = lambda n, role="NEW": [(n, role, NOVAL)]

# ---- Q3 sealed constructions (training vocabulary only; disjoint from train/held/held2/dev/test/q2test)
suite.CFRAMES["q3test"] = {
    "def": [lambda r, n, s: P("an operation") + N(n) + P("that") + steps_phrase(r, s),
            lambda r, n, s: P("define") + N(n) + P("so it") + steps_phrase(r, s)],
    "rev": [lambda r, n, s: P("change") + N(n) + P(": it") + steps_phrase(r, s),
            lambda r, n, s: P("change the operation") + N(n) + P(": now it") + steps_phrase(r, s)],
    "qry": [lambda r, n, x: P("what is the result of") + N(n, "REF") + P("(") + x + P(")"),
            lambda r, n, x: P("compute") + N(n, "REF") + P("(") + x + P(") ?")],
    "forget": [lambda r, n, _: P("forget") + N(n, "REF") + P("operation"),
               lambda r, n, _: P("delete the operation") + N(n, "REF") + P("now")],
    "comp": [(lambda n: N(n) + P("is an operation that applies"), ["and"]),
             (lambda n: P("define") + N(n) + P("so it applies"), ["then"])],
}
suite.VMAP["q3test"] = {"operation": "mapping", "define": "introduce", "change": "amend", "compute": "figure",
                        "what": "wot", "forget": "unlearn", "delete": "expunge", "applies": "executes",
                        "followed": "chased", "now": "nowadays", "then": "subsequently", "so": "accordingly"}
OFFSETS = {"train": 500, "held": 0, "probe_held": 6000, "curriculum_train": 3000}


def q3_names():
    """Known identifiers come from the shared training pool (as in every suite). Novel identifiers come
    from a fresh pool, disjoint from every name of the Q0 Names(100) pools: the held pool of seed 100
    is exhausted (dev, test and q2test use 14,000-23,894; test and q2test overlap on 897 names)."""
    names = Names(100, lexicon())
    used = set(lexicon()) | {n for p in names.pools.values() for n in p}
    names.pools["held"] = name_pool(np.random.default_rng(300), 12000, used)
    return names


def build_q3test(n_per_kind=40):
    names = q3_names(); names.i["train"], names.i["held"] = OFFSETS["train"], OFFSETS["held"]
    out = {}
    for pi, (p, (v, c, i, x)) in enumerate(suite.DESIGN.items()):
        g = suite.SuiteGen(58_000 + 10 * pi, names, "q3test", c, suite.VMAP["q3test"] if v else None)
        split = "held" if i else "train"
        kinds = ("simple6", "comp5") if x else suite.KINDS
        n = n_per_kind * len(suite.KINDS) // len(kinds)
        out[p] = [g.episode(k, split) for k in kinds for _ in range(n)]
    return out, names


# ---- sealed disagreement probes --------------------------------------------------------
def _arg(rng, word):
    x = int(rng.integers(0, 11))
    return [(NUMW[x], "ARG", x)] if word else [(str(int(rng.integers(0, 1000))), "ARG", -1)]


def _known(s, names_known):
    s["known"] = [int(t in names_known) for t in s["tokens"]]; return s


def probe_items(rng, frames, take, kind, n):
    """kind: HK_def_known | HK_rev_unknown | HK_forget_unknown | HN_now_nonrev | HN_rev_without_now | HT_numword_arg.
    frames: dict kind -> list of builders (training FRAMES or q3test CFRAMES)."""
    out = []
    while len(out) < n:
        name = take()
        steps = affine_steps(rng, "A")
        pick = lambda k: frames[k][int(rng.integers(len(frames[k])))]
        if kind == "HK_def_known":                  # DEF of a name already in K: NEW / DEF
            s = _known(finish(pick("def")(rng, name, steps), "DEF"), {name})
        elif kind == "HK_rev_unknown":              # REV of a name not in K: NEW / REV
            s = _known(finish(pick("rev")(rng, name, steps), "REV"), set())
        elif kind == "HK_forget_unknown":           # FORGET of a name not in K: REF / FORGET
            s = _known(finish(pick("forget")(rng, name, None), "FORGET"), set())
        elif kind == "HN_now_nonrev":               # "now" prefixed to a non-REV sentence: intent unchanged
            k = ["def", "qry", "forget"][int(rng.integers(3))]
            body = pick(k)(rng, name, steps if k == "def" else _arg(rng, False) if k == "qry" else None)
            s = finish(P("now") + body, {"def": "DEF", "qry": "QRY", "forget": "FORGET"}[k])
            s = _known(s, set() if k == "def" else {name})
        elif kind == "HN_rev_without_now":          # REV sentence with no "now"
            fs = [f for f in frames["rev"] if "now" not in finish(f(np.random.default_rng(0), "x", [("add", 1)]), "REV")["tokens"]]
            s = _known(finish(fs[int(rng.integers(len(fs)))](rng, name, steps), "REV"), {name})
        elif kind == "HT_numword_arg":              # number word in the ARG slot
            s = _known(finish(pick("qry")(rng, name, _arg(rng, True)), "QRY"), {name})
        elif kind == "HT_order":                    # argument before the operation name (Amendment 2)
            s = _known(finish(pick("order")(rng, name, _arg(rng, bool(rng.random() < 0.5))), "QRY"), {name})
        if kind.startswith("HN") or "now" not in s["tokens"]:   # HK/HT items stay free of the "now" cue
            out.append(s)
    return out


PROBES = ("HK_def_known", "HK_rev_unknown", "HK_forget_unknown", "HN_now_nonrev", "HN_rev_without_now", "HT_numword_arg")
PROBES_ALL = PROBES + ("HT_order",)   # Amendment 2
# argument-first query frames (training vocabulary): familiar = curriculum + familiar probes; novel = probes only
ORDER = {"familiar": [lambda r, n, x: P("of") + x + P("what is") + N(n, "REF") + P("?"),
                      lambda r, n, x: P("(") + x + P(") compute") + N(n, "REF")],
         "novel": [lambda r, n, x: x + P(": what is the result of") + N(n, "REF") + P("?"),
                   lambda r, n, x: P("from") + x + P("compute the result of") + N(n, "REF")]}


def frame_sets():
    fam = {k: FRAMES[(k, "train")] for k in ("def", "rev", "qry", "forget")}
    nov = {k: suite.CFRAMES["q3test"][k] for k in ("def", "rev", "qry", "forget")}
    fam["order"], nov["order"] = ORDER["familiar"], ORDER["novel"]
    return fam, nov


def build_order_probes(n=100):
    """Sealed HT_order probes (Amendment 2): own name range and seeds; earlier digests unchanged."""
    names = q3_names(); names.i["held"] = 7500
    take = lambda: names.take("held")[0]; fam, nov = frame_sets()
    return {"HT_order/familiar": probe_items(np.random.default_rng(61_100), fam, take, "HT_order", n),
            "HT_order/novel": probe_items(np.random.default_rng(62_100), nov, take, "HT_order", n)}, names


def build_dev_probes(n=60):
    """Development probes (inspectable): Q3 fresh pool from offset 9000, seeds 63,000+ / 64,000+."""
    names = q3_names(); names.i["held"] = 9000
    take = lambda: names.take("held")[0]; fam, nov = frame_sets(); out = {}
    for j, kind in enumerate(PROBES_ALL):
        out[f"{kind}/familiar"] = probe_items(np.random.default_rng(63_000 + j), fam, take, kind, n)
        out[f"{kind}/novel"] = probe_items(np.random.default_rng(64_000 + j), nov, take, kind, n)
    return out, names


def build_probes(n=100):
    names = q3_names(); names.i["held"] = OFFSETS["probe_held"]
    take = lambda: names.take("held")[0]
    fam = {k: FRAMES[(k, "train")] for k in ("def", "rev", "qry", "forget")}
    nov = {k: suite.CFRAMES["q3test"][k] for k in ("def", "rev", "qry", "forget")}
    out = {}
    for j, kind in enumerate(PROBES):
        out[f"{kind}/familiar"] = probe_items(np.random.default_rng(61_000 + j), fam, take, kind, n)
        out[f"{kind}/novel"] = probe_items(np.random.default_rng(62_000 + j), nov, take, kind, n)
    return out, names


# ---- active-curriculum candidates (training frames, training names; not sealed) ---------------
def curriculum_pairs(seed, n_per_kind, kinds=PROBES, offset=None):
    """Minimal counterfactual pairs (x, x') changing exactly one factor, both sides labelled."""
    rng = np.random.default_rng(seed); names = Names(100, lexicon())
    names.i["train"] = OFFSETS["curriculum_train"] if offset is None else offset
    take = lambda: names.take("train")[0]
    fam = frame_sets()[0]
    out = {k: [] for k in kinds}
    for kind in kinds:
        items = probe_items(rng, fam, take, kind, n_per_kind)
        for s in items:
            a = dict(s); b = {k: (list(v) if isinstance(v, list) else v) for k, v in s.items()}
            if kind.startswith("HK"):        # partner: same tokens, membership as training would have it
                b["known"] = [1 - k if t == s["tokens"][[i for i, r in enumerate(s["roles"]) if r in (RID["NEW"], RID["REF"])][0]] else k
                              for t, k in zip(s["tokens"], s["known"])]
            elif kind == "HN_now_nonrev":    # partner: without the leading "now"
                for key in ("tokens", "roles", "values", "known"):
                    b[key] = b[key][1:]
            elif kind == "HN_rev_without_now":   # partner: "now" prefixed (REV either way)
                b["tokens"] = ["now"] + b["tokens"]; b["roles"] = [0] + b["roles"]
                b["values"] = [-1] + b["values"]; b["known"] = [0] + b["known"]
            elif kind == "HT_order":         # partner: same name and argument in a training (name-first) query frame
                x = [(t, "ARG", v) for t, r, v in zip(s["tokens"], s["roles"], s["values"]) if r == RID["ARG"]]
                nm = s["tokens"][s["roles"].index(RID["REF"])]
                b = _known(finish(FRAMES[("qry", "train")][int(rng.integers(3))](rng, nm, x), "QRY"), {nm})
            elif kind == "HT_numword_arg":   # partner: the same value as a digit
                b["tokens"] = [str(v) if r == RID["ARG"] else t for t, r, v in zip(b["tokens"], b["roles"], b["values"])]
            out[kind].append((a, b))
    return out


def skeleton(s):
    nm = {RID["NEW"], RID["REF"]}
    return " ".join("<N>" if r in nm else "<V>" if (t.isdigit() or t in NUMW) else t for t, r in zip(s["tokens"], s["roles"]))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=int).encode()).hexdigest()


def main():
    vocab = suite.training_vocabulary()
    q3, n3 = build_q3test()
    pr, npr = build_probes()
    assert n3.i["held"] <= OFFSETS["probe_held"] and npr.i["held"] < len(npr.pools["held"]), (n3.i, npr.i)
    cur = curriculum_pairs(64_000, 200)
    seal_sents = [s for eps in q3.values() for ep in eps for s, _ in ep] + [s for v in pr.values() for s in v]
    seal_names = {t for s in seal_sents for t, r in zip(s["tokens"], s["roles"]) if r in (RID["NEW"], RID["REF"])}
    cur_sents = [x for v in cur.values() for pair in v for x in pair]
    cur_names = {t for s in cur_sents for t, r in zip(s["tokens"], s["roles"]) if r in (RID["NEW"], RID["REF"])}
    # disjointness from earlier sealed suites: names and novel-construction skeletons (counts only)
    other = {}
    for name in ("test", "q2test"):
        ps, _ = suite.build(name)
        ss = [s for eps in ps.values() for ep in eps for s, _ in ep]
        other[name] = ({t for s in ss for t, r in zip(s["tokens"], s["roles"]) if r in (RID["NEW"], RID["REF"])},
                       {skeleton(s) for p in "CDF" for ep in ps[p] for s, _ in ep})
    q3_novel_skel = {skeleton(s) for p in "CDF" for ep in q3[p] for s, _ in ep}
    train_skel = {skeleton(s) for s in suite.Gen(7, Names(100, lexicon())).train_sentences(20000, ["A", "B"])}
    cur_tok = {" ".join(s["tokens"]) for s in cur_sents}
    audit = {
        "q3test_design": suite.audit(q3, vocab),
        "probe_counts": {k: len(v) for k, v in pr.items()},
        "probe_unseen_function_words": sorted({t for v in pr.values() for s in v for t, r in zip(s["tokens"], s["roles"])
                                               if r == 0 and not t.isdigit() and t not in vocab}),
        "curriculum_pairs": {k: len(v) for k, v in cur.items()},
        "curriculum_unseen_function_words": sorted({t for s in cur_sents for t, r in zip(s["tokens"], s["roles"])
                                                    if r == 0 and not t.isdigit() and t not in vocab}),
        "curriculum_sealed_identical_sentences": sum(" ".join(s["tokens"]) in cur_tok for s in seal_sents),
        "curriculum_sealed_shared_names": len(cur_names & seal_names),
        "q3_names_shared_with": {k: len(seal_names & v[0]) for k, v in other.items()},
        "q3_novel_skeletons": len(q3_novel_skel),
        "q3_novel_skeletons_in_training": len(q3_novel_skel & train_skel),
        "q3_novel_skeletons_shared_with": {k: len(q3_novel_skel & v[1]) for k, v in other.items()},
    }
    assert audit["curriculum_sealed_identical_sentences"] == 0 and audit["curriculum_sealed_shared_names"] == 0
    assert not audit["curriculum_unseen_function_words"] and not audit["probe_unseen_function_words"]
    assert all(v == 0 for v in audit["q3_names_shared_with"].values())
    assert all(v == 0 for v in audit["q3_novel_skeletons_shared_with"].values())
    assert audit["q3_novel_skeletons_in_training"] == 0
    rec = {"q3test_digest": digest({p: [[s for s, _ in ep] for ep in eps] for p, eps in q3.items()}),
           "probes_digest": digest(pr), "curriculum_digest": digest(cur), "audit": audit,
           "note": "Digests and aggregate audits only. q3test and the probes are sealed until Q3 qualification."}
    json.dump(rec, open(os.path.join(HERE, "SEALED.json"), "w"), indent=1, default=int)
    print(json.dumps({k: rec[k] for k in ("q3test_digest", "probes_digest", "curriculum_digest")}, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "q3test_design"}, indent=1, default=int))


def seal_order():
    """Amendment 2: verify the Amendment-1 digests reproduce, then add the sealed HT_order probes."""
    rec = json.load(open(os.path.join(HERE, "SEALED.json")))
    pr, _ = build_probes(); cur = curriculum_pairs(64_000, 200)
    assert digest(pr) == rec["probes_digest"] and digest(cur) == rec["curriculum_digest"]
    q3, _ = build_q3test()
    assert digest({p: [[s for s, _ in ep] for ep in eps] for p, eps in q3.items()}) == rec["q3test_digest"]
    po, npo = build_order_probes(); dev, ndev = build_dev_probes()
    vocab = suite.training_vocabulary()
    names = lambda S: {t for s in S for t, r in zip(s["tokens"], s["roles"]) if r in (RID["NEW"], RID["REF"])}
    sealed = [s for v in list(pr.values()) + list(po.values()) for s in v]
    devS = [s for v in dev.values() for s in v]
    cur2 = curriculum_pairs(65_000, 300, PROBES_ALL, offset=3000)
    curS = [x for v in cur2.values() for pair in v for x in pair]
    tok = lambda S: {" ".join(s["tokens"]) for s in S}
    audit = {"order_counts": {k: len(v) for k, v in po.items()},
             "order_unseen_function_words": sorted({t for v in po.values() for s in v for t, r in zip(s["tokens"], s["roles"])
                                                    if r == 0 and not t.isdigit() and t not in vocab}),
             "dev_probe_names_shared_with_sealed": len(names(devS) & names(sealed)),
             "dev_probe_sentences_identical_to_sealed": len(tok(devS) & tok(sealed)),
             "curriculum_v2_names_shared_with_sealed_or_dev": len(names(curS) & (names(sealed) | names(devS))),
             "curriculum_v2_sentences_identical_to_sealed_or_dev": len(tok(curS) & (tok(sealed) | tok(devS)))}
    assert not audit["order_unseen_function_words"] and all(v == 0 for k, v in audit.items() if k.startswith(("dev_", "curriculum_")))
    rec["probes_order_digest"] = digest(po); rec["audit_amendment2"] = audit
    json.dump(rec, open(os.path.join(HERE, "SEALED.json"), "w"), indent=1, default=int)
    print(rec["probes_order_digest"], audit)


if __name__ == "__main__":
    seal_order() if sys.argv[1:] == ["order"] else main()
