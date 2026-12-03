"""UNI01-Q0 Amendment 1: matched arms I0-I3 from the same initialization (see REGISTRATION.md)."""
import json, os, time
import numpy as np
from episodes import Gen, Names, lexicon
from lang import ROLES, FRAMES, tokenize
from model import Reader
from run import eval_panel, abl_detail, rev_detail, BATCH, N_EP

SEED, BUDGET = 0, 1500
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "amend1")
os.makedirs(OUT, exist_ok=True)
ARMS = {"I0": dict(noise=0.0, kbit=False), "I1": dict(noise=0.5, kbit=False),
        "I2": dict(noise=0.0, kbit=True), "I3": dict(noise=0.5, kbit=True)}


def role_accuracy(reader, panel):
    """Token-level role accuracy on every sentence of a panel, split by gold role, using
    the gold K-membership annotation (isolates reading from upstream parse errors)."""
    hit, tot = np.zeros(len(ROLES)), np.zeros(len(ROLES))
    for ep in panel:
        for s, _ in ep:
            _, roles, _ = reader.read(s["tokens"], known={t for t, k in zip(s["tokens"], s["known"]) if k})
            for p, g in zip(roles, s["roles"]):
                tot[g] += 1; hit[g] += ROLES[g] == p
    return {ROLES[i]: round(hit[i] / tot[i], 4) for i in range(len(ROLES)) if tot[i]}


def main():
    lex = lexicon()
    names = Names(SEED + 100, lex)
    R = {"budget": BUDGET, "arms": {}}

    def panel(kind, split, fam="A", seed=0, n=N_EP):
        g = Gen(10_000 + seed, names)
        return [g.episode(kind, split, fam) for _ in range(n)]

    P = {"P-train": [e for k in ("simple", "comp", "rev", "abl") for e in panel(k, "train", seed=20, n=50)]}
    for split, off in (("held", 0), ("held2", 100)):
        tag = "H1" if split == "held" else "H2"
        for i, k in enumerate(("simple", "comp", "rev", "abl", "unk")):
            P[f"{tag}:{k}"] = panel(k, split, seed=121 + off + i)

    func_words = {t for k in P if k.startswith("H2") for ep in P[k] for s, _ in ep
                  for t, ro in zip(s["tokens"], s["roles"]) if ro == 0 and t.isalpha()}
    R["h2_function_words_unseen_in_training"] = sorted(func_words - lex)
    R["h2_name_collisions"] = sorted(func_words & {n for p in names.pools.values() for n in p})
    print("H2 unseen function words:", R["h2_function_words_unseen_in_training"], "collisions:", R["h2_name_collisions"])
    for arm, cfg in ARMS.items():
        r = Reader(SEED, kbit=cfg["kbit"])
        g = Gen(SEED + 1, names, noise=cfg["noise"])
        t0 = time.process_time()
        while r.updates < BUDGET:
            loss = r.step(g.train_sentences(BATCH, ["A"]))
        m = {"params": r.n_params(), "cpu_s": round(time.process_time() - t0, 1),
             "final_loss": round(loss, 5), "tokens": r.tokens_seen}
        for k, ep in P.items():
            res_m, res = eval_panel(r, ep)
            m[k] = {"correct": res_m["correct"], "episodes": res_m["episodes"]}
            if k.endswith("abl"): m[k]["detail"] = abl_detail(res)
            if k.endswith("rev"): m[k]["detail"] = rev_detail(res)
            if k.startswith("H2"): m[k]["failure_example"] = res_m["failures"][:1]
        m["H2_role_accuracy"] = role_accuracy(r, [e for k in P if k.startswith("H2") for e in P[k]])
        m["H1_role_accuracy"] = role_accuracy(r, [e for k in P if k.startswith("H1") for e in P[k]])
        R["arms"][arm] = m
        print(arm, {k: f'{v["correct"]}/{v["episodes"]}' for k, v in m.items() if isinstance(v, dict) and "correct" in v}, flush=True)
        print("   H2 roles", m["H2_role_accuracy"], flush=True)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)


if __name__ == "__main__":
    main()
