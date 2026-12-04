"""REGISTRATION_A10.md §1 initialization checks (run from anlu/):
(1) inserting D leaves every Amendment 9 measure of the continuation checkpoint bitwise unchanged;
(2) b0 CE on training items equals the training-target unigram entropy within 0.05 nats;
(3) G-orig's start (canonical b0) carries q1_b100's trunk exactly."""
import os, sys, pickle, json
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io, onto2, a9qual, gen10
from onto2 import Onto2
from a9lex import load_lex2
from a10tasks import GenTasks

lx = load_lex2(); lx.rel_sets(False)
T = GenTasks(lx); vocab, cnt = T.vocab_counts(np.random.default_rng(0), 200000)
r, cs, gen = pickle.load(open(os.path.join(HERE, ".tmp", "a9p2", "L", "b41.pkl"), "rb"))
cfg = cs["cfg"]
m0 = a9qual.measure(r, lx, cfg)
out = {}
for Hd in (64, 128):
    for cond in ("c", "attn", "prefix"):
        rr = pickle.loads(pickle.dumps(r))
        gen10.insert_decoder(rr, cnt, Hd=Hd, cond=cond)
        m1 = a9qual.measure(rr, lx, cfg) if (Hd, cond) == (128, "c") else m0
        same = json.dumps(m0, sort_keys=True, default=float) == json.dumps(m1, sort_keys=True, default=float)
        dec = gen10.Decoder(rr, vocab, cond)
        items = T.batch(4000, np.random.default_rng(11))
        ins, tgs, mks = gen10.seqs(dec, items)
        tg = np.array([t for tt, mk in zip(tgs, mks) for t, k in zip(tt, mk) if k])
        P = np.bincount(tg, minlength=len(vocab)) / len(tg); H = float(-(P[P > 0] * np.log(P[P > 0])).sum())
        ce = sum(gen10.gen_objective(Onto2(rr, lx, cfg, 1), dec, items[i:i + 500], {}, 1.0, False) * len(items[i:i + 500])
                 for i in range(0, len(items), 500)) / len(items)
        n = sum(rr.p[k].size for k in gen10.DEC_KEYS if k in rr.p)
        beta = rr.p["G_beta"]; ce_prior = float(-(P * beta).sum())     # A10.1 reference
        out[f"Hd{Hd}_{cond}"] = {"a9_measures_bitwise_equal": same, "ce_b0": ce, "ce_prior_same_items": ce_prior,
                                 "gap_vs_prior": ce - ce_prior, "pass": bool(same and abs(ce - ce_prior) <= 0.05),
                                 "sample_unigram_entropy": H, "params": int(n)}
        print(Hd, cond, out[f"Hd{Hd}_{cond}"])
st = state_io.load(os.path.join(HERE, "..", "state", "q1_b100"))
r0 = pickle.load(open(os.path.join(HERE, ".tmp", "canonical", "b0.pkl"), "rb"))[0]
out["G_orig_trunk_equals_q1_b100"] = all(np.array_equal(st.theta.p[k], r0.p[k]) for k in ("E", "W1", "b1"))
print("G-orig trunk == q1_b100:", out["G_orig_trunk_equals_q1_b100"])
os.makedirs(os.path.join(HERE, "results", "a10"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "a10", "init_checks.json"), "w"), indent=1)
