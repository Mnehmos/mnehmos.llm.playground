"""Diagnostic (not a qualification reading): does the token's context evidence add to the sense
prior? Decision = argmax_s cos(z_tok, z_def(s))/tau + log p(s|w); tau = 0.1 (the training
temperature), p(s|w) from SemCor-train counts, add-one. Fixed in advance: no tuning on dev."""
import os, sys, pickle
import numpy as np
from collections import Counter, defaultdict
H = "/home/user/mnehmos.llm.playground/research/uni01/anlu"
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(H, p))
import a9qual
from a9lex import load_lex2
lx = load_lex2(); lx.rel_sets(False)
cnt = defaultdict(Counter)
for s in lx.semtr:
    for t in s["targets"]:
        cnt[lx.wi[t["word"]]][lx.ci[t["concept"]]] += 1
mfs = a9qual.mfs_table(lx)
items = a9qual.sense_items(lx, lx.dev["semcor"], np.random.default_rng(11))
gold = np.array([x["c"] for x in items]); m = np.array([mfs[x["w"]] for x in items]); minor = gold != m
cz = np.array([bool(mi) and a9qual.is_coarse(lx, g, mm) for mi, g, mm in zip(minor, gold, m)])
def rep(nm, pred):
    a = lambda s: (pred[s] == gold[s]).mean()
    return f"{nm:9s} acc={a(np.ones_like(minor)):.3f} minor={a(minor):.3f} coarse={a(cz):.3f} fine={a(minor & ~cz):.3f}"
print(f"n={len(items)} minor={minor.sum()} coarse={cz.sum()} MFS acc={(m == gold).mean():.3f}")
for path in sys.argv[1:]:
    r, cs, _ = pickle.load(open(f"{H}/.tmp/a9/{path}.pkl", "rb"))
    en = a9qual.Enc2(r, lx, cs["cfg"])
    Zt = en.tokz([x["tokens"] for x in items], [x["pos"] for x in items])
    pc, pp = [], []
    for i, x in enumerate(items):
        ss = lx.senses_nh[x["w"]]; sc = en.Zd[ss] @ Zt[i] / 0.1
        n = cnt[x["w"]]; lp = np.log(np.array([n[s] + 1 for s in ss]) / (sum(n[s] for s in ss) + len(ss)))
        pc.append(ss[int(np.argmax(sc))]); pp.append(ss[int(np.argmax(sc + lp))])
    print(path); print("  " + rep("context", np.array(pc))); print("  " + rep("ctx+prior", np.array(pp)))
