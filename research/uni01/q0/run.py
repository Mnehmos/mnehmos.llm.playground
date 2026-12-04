"""UNI01-Q0 execution. `python run.py` from this directory writes results/results.json."""
import json, os, sys, time, copy
import numpy as np
import arith
from episodes import Gen, Names, lexicon, ABSTAIN
from model import Reader
from system import State

SEED = 0
BATCH, MAX_A, MAX_B, EVAL_EVERY, N_EP = 32, 4000, 1500, 250, 200
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", os.environ.get("UNI_RUN", "run1_registered"))
os.makedirs(OUT, exist_ok=True)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def text(sent):
    return " ".join(sent["tokens"])


def run_episode(state, ep):
    ok, turns = True, []
    for sent, expect in ep:
        resp, val = state.turn(text(sent))
        good = expect is None or val == expect
        ok &= good
        turns.append({"in": text(sent), "out": resp, "expect": expect, "ok": good})
    return ok, turns


def eval_panel(reader, panel, **kw):
    """Measurement runs on a disposable fork; canonical K is never touched."""
    st = State(reader, **kw)
    res = [run_episode(st, ep) for ep in panel]
    fails = [t for ok, t in res if not ok][:5]
    return {"episodes": len(res), "correct": sum(ok for ok, _ in res),
            "rate": sum(ok for ok, _ in res) / len(res), "failures": fails}, res


def abl_detail(res):
    dep = ind = rem = 0
    for _, turns in res:
        q = [t for t in turns if t["expect"] is not None]
        # queries: wug, blick, [forget], wug->ABSTAIN, blick, dax->ABSTAIN
        dep += q[2]["ok"]; ind += q[3]["ok"]; rem += q[4]["ok"]
    n = len(res)
    return {"dependent_abstain": dep / n, "independent_unchanged": ind / n, "removed_abstain": rem / n}


def rev_detail(res):
    # queries in order: wug(x) before revision, wug(x) after revision, dax(y)
    q = [[t for t in turns if t["expect"] is not None] for _, turns in res]
    return {"pre_revision_dependent_correct": sum(x[0]["ok"] for x in q) / len(q),
            "post_revision_dependent_correct": sum(x[1]["ok"] for x in q) / len(q)}


def train(reader, gen, fam_mix, max_updates, gate, tag, replay=None):
    hist, t0 = [], time.process_time()
    while reader.updates < max_updates:
        if replay is not None:
            k = int(BATCH * replay)
            batch = gen.train_sentences(BATCH - k, fam_mix) + gen.train_sentences(k, ["A"])
        else:
            batch = gen.train_sentences(BATCH, fam_mix)
        loss = reader.step(batch)
        if reader.updates % EVAL_EVERY == 0:
            g = gate(reader)
            hist.append({"update": reader.updates, "loss": round(loss, 4), **g})
            say(f"  [{tag}] update {reader.updates} loss {loss:.4f} gate {g}")
            if all(v >= 0.99 for v in g.values()) and len(hist) >= 2 and \
                    all(v >= 0.99 for k, v in hist[-2].items() if k not in ("update", "loss")):
                break
    return hist, time.process_time() - t0


def main():
    R = {"seed": SEED}
    say("Q10 constructed arithmetic self-test")
    R["Q10"] = arith.self_test(10000); say(" ", R["Q10"])

    lex = lexicon()
    names = Names(SEED + 100, lex)
    R["lexicon_size"] = len(lex)
    gtrain = Gen(SEED + 1, names)

    def panel(kind, split, fam="A", seed=0, n=N_EP):
        g = Gen(10_000 + seed, names)
        return [g.episode(kind, split, fam) for _ in range(n)]

    devA = panel("simple", "dev", seed=1, n=40) + panel("comp", "dev", seed=2, n=40) + \
        panel("rev", "dev", seed=3, n=40) + panel("abl", "dev", seed=4, n=40)
    devB = panel("simple", "dev", "B", seed=5, n=40) + panel("comp", "dev", "B", seed=6, n=40)
    gateA = lambda r: {"devA": eval_panel(r, devA)[0]["rate"]}
    gateAB = lambda r: {"devA": eval_panel(r, devA)[0]["rate"], "devB": eval_panel(r, devB)[0]["rate"]}

    P = {"P-train": [e for k in ("simple", "comp", "rev", "abl") for e in panel(k, "train", seed=20, n=50)],
         "P-G1": panel("simple", "held", seed=21), "P-G2": panel("comp", "held", seed=22),
         "P-REV": panel("rev", "held", seed=23), "P-ABL": panel("abl", "held", seed=24),
         "P-UNK": panel("unk", "held", seed=25),
         "P-B": panel("simple", "held", "B", seed=26, n=100) + panel("comp", "held", "B", seed=27, n=100)}

    # ---- Phase A: one canonical learner ---------------------------------------------
    reader = Reader(SEED)
    R["theta_params"] = reader.n_params()
    say(f"Phase A: reader with {reader.n_params()} learned parameters")
    histA, cpuA = train(reader, gtrain, ["A"], MAX_A, gateA, "A")
    R["phaseA"] = {"updates": reader.updates, "tokens": reader.tokens_seen, "cpu_s": round(cpuA, 1), "history": histA}

    canon = State(reader)
    canon.log("phaseA", updates=reader.updates, digest=canon.digest())
    evalA = {}
    for k in ("P-train", "P-G1", "P-G2", "P-REV", "P-ABL", "P-UNK"):
        evalA[k], res = eval_panel(reader, P[k])
        if k == "P-ABL": evalA[k]["detail"] = abl_detail(res)
        if k == "P-REV": evalA[k]["detail"] = rev_detail(res)
        say(f"  {k}: {evalA[k]['correct']}/{evalA[k]['episodes']}", evalA[k].get("detail", ""))
    R["evalA"] = evalA

    # ---- controls ---------------------------------------------------------------------
    C = {}
    for nm, kw in (("C-noinv", {"invalidate": False}), ("C-snap", {"binding": "snap"})):
        C[nm] = {}
        for k in ("P-REV", "P-ABL"):
            m, res = eval_panel(reader, P[k], **kw)
            m["detail"] = rev_detail(res) if k == "P-REV" else abl_detail(res)
            C[nm][k] = m
            say(f"  {nm} {k}: {m['correct']}/{m['episodes']}", m["detail"])
    rid = Reader(SEED, encoder="id")
    hid, _ = train(rid, Gen(SEED + 1, Names(SEED + 100, lex)), ["A"], reader.updates,
                   lambda r: {"devA": 0.0}, "C-id")   # same update budget, no early stop
    C["C-id"] = {"updates": rid.updates}
    for k in ("P-train", "P-G1", "P-G2"):
        m, _ = eval_panel(rid, P[k]); C["C-id"][k] = m
        say(f"  C-id {k}: {m['correct']}/{m['episodes']}")
    R["controls"] = C

    # ---- canonical dialogue (the charter's dax/wug interaction) -----------------------
    # expected (charter): dax(7)=15, wug(7)=31; after revision wug(7)=67, dax(7)=22
    demo = ["A dax operation doubles a number and adds one.", "What is dax(7)?",
            "A wug operation applies dax twice.", "Wug applies dax twice.", "What is wug(7)?",
            "Change dax so it triples a number and adds one.", "What is wug(7) now?",
            "What is wug(7)?", "What is dax(7)?"]
    R["demo_phaseA"] = []
    for line in demo:
        resp, val = canon.turn(line)
        R["demo_phaseA"].append({"in": line, "out": resp}); say(f"  > {line}\n    {resp}")

    # ---- Phase B: cumulative acquisition as a transaction, two matched arms -----------
    snapA = canon.snapshot(); dA = canon.digest()
    arms = {}
    for arm, replay in (("replay", 0.5), ("plain", None)):
        canon.restore(snapA)
        assert canon.digest() == dA
        r = canon.theta; start = r.updates
        h, cpu = train(r, Gen(SEED + 2, names), ["B"], start + MAX_B, gateAB, "B-" + arm, replay)
        m = {"updates": r.updates - start, "cpu_s": round(cpu, 1), "history": h}
        for k in ("P-B", "P-G1", "P-G2", "P-REV", "P-ABL", "P-UNK"):
            m[k], res = eval_panel(r, P[k])
            if k == "P-REV": m[k]["detail"] = rev_detail(res)
            if k == "P-ABL": m[k]["detail"] = abl_detail(res)
            say(f"  [{arm}] {k}: {m[k]['correct']}/{m[k]['episodes']}")
        g = gateAB(r)
        m["gate"], m["commit"] = g, all(v >= 0.99 for v in g.values())
        m["snapshot"], m["digest"] = canon.snapshot(), canon.digest()
        arms[arm] = m
    chosen = "replay" if arms["replay"]["commit"] else ("plain" if arms["plain"]["commit"] else None)
    if chosen:
        canon.restore(arms[chosen]["snapshot"])
        canon.log("phaseB_commit", arm=chosen, digest=canon.digest())
    else:
        canon.restore(snapA); canon.log("phaseB_rollback", digest=canon.digest())
    R["phaseB"] = {a: {k: v for k, v in m.items() if k != "snapshot"} for a, m in arms.items()}
    R["phaseB"]["committed_arm"] = chosen
    say(f"  Phase B committed arm: {chosen}")

    # ---- Q9: rejected speculative event must leave no trace --------------------------
    before = canon.digest()
    pre = canon.snapshot()
    bad = Gen(SEED + 3, names).train_sentences(BATCH * 50, ["A"])
    rng = np.random.default_rng(7)
    for s in bad:
        s["roles"] = list(rng.permutation(s["roles"]))  # corrupted supervision
    for i in range(50):
        canon.theta.step(bad[i * BATCH:(i + 1) * BATCH])
    g = gateA(canon.theta)
    during = canon.digest()
    canon.restore(pre)
    after = canon.digest()
    R["Q9"] = {"gate_after_corrupt_event": g, "digest_before": before, "digest_during": during,
               "digest_after_rollback": after, "bitwise_restored": before == after and during != before}
    canon.log("rollback", why="corrupted supervision", gate=g, restored=before == after)
    say("  Q9", R["Q9"]["bitwise_restored"], g)

    # ---- canonical knowledge retained through Phase B and rollback --------------------
    R["demo_retention"] = []
    for line in ["What is wug(7)?", "What is dax(10)?", "Forget dax.", "What is wug(7)?"]:
        resp, val = canon.turn(line); R["demo_retention"].append({"in": line, "out": resp})
        say(f"  > {line}\n    {resp}")

    # ---- expenditure --------------------------------------------------------------
    r = canon.theta
    R["expenditure"] = {"learned_updates_total": r.updates, "tokens_trained_total": r.tokens_seen,
                        "train_macs_approx": 3 * r.tokens_seen * r.macs_per_token(),
                        "constructed_relu_activations_total": arith.Counter.relu}
    R["ledger"] = canon.M
    if os.environ.get("UNI_SAVE"):  # persist the canonical state (added for Q1; does not alter Run 1)
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import state_io
        R["saved_digest"] = state_io.save(canon, os.environ["UNI_SAVE"], note="UNI01 canonical after Q0 Run 1")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)
    with open(os.path.join(OUT, "run.log"), "w") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
