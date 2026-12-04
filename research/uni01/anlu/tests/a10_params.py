"""Complete parameter accounting for every A10 decoder configuration (owner request, A10 checkpoint 1).
Counts the parameters actually inserted, block by block, plus the trunk they read, and the untied/dense
alternatives for comparison. Run from anlu/."""
import os, sys, pickle, json
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import gen10
r0, cs, _ = pickle.load(open(os.path.join(HERE, ".tmp", "a9p2", "L", "b41.pkl"), "rb"))
V = 5701; ED = gen10.ED
trunk_keys = ["E", "W1", "b1", "W1x", "W2", "b2"]
trunk = {k: int(r0.p[k].size) for k in trunk_keys if k in r0.p}
whole = int(sum(v.size for v in r0.p.values()))
out = {"V": V, "lexical_width": ED, "trunk_blocks": trunk, "trunk_total": sum(trunk.values()),
       "A9_learner_total_before_D": whole, "configs": {}}
for Hd in (64, 128):
    for cond in ("c", "attn", "prefix"):
        r = pickle.loads(pickle.dumps(r0))
        gen10.insert_decoder(r, np.ones(V), Hd=Hd, cond=cond)
        Din = r.p["G_Wu"].shape[0]
        blk = {
            "input_gates G_Wu (lexical part, 48 x 3Hd)": ED * 3 * Hd,
            "input_gates G_Wu (conditioning part)": (Din - ED - (128 if cond == "attn" else 0)) * 3 * Hd,
            "input_gates G_Wu (attention-context part)": (128 * 3 * Hd if cond == "attn" else 0),
            "recurrent G_Wszr + G_Wsn": int(r.p["G_Wszr"].size + r.p["G_Wsn"].size),
            "gate biases G_b": int(r.p["G_b"].size),
            "initial state G_Wc0 + G_b0": int(r.p.get("G_Wc0", np.zeros(0)).size + r.p["G_b0"].size),
            "attention G_Wa": int(r.p["G_Wa"].size) if "G_Wa" in r.p else 0,
            "output map G_Wo + G_bo (Hd -> 48, tied to E)": int(r.p["G_Wo"].size + r.p["G_bo"].size),
            "output bias G_beta (one per vocab token)": int(r.p["G_beta"].size),
            "embeddings (E, shared with trunk: input and output)": 0,
        }
        tot = int(sum(r.p[k].size for k in gen10.DEC_KEYS if k in r.p))
        assert tot == sum(blk.values()), (tot, sum(blk.values()))
        out["configs"][f"Hd{Hd}_{cond}"] = {
            "blocks": blk, "decoder_total": tot,
            "output_layer_total_tied": blk["output map G_Wo + G_bo (Hd -> 48, tied to E)"] + blk["output bias G_beta (one per vocab token)"],
            "output_layer_if_untied_dense": V * Hd + V,
            "input_embeddings_if_untied": V * ED,
            "system_total_with_trunk_and_heads": whole + tot}
json.dump(out, open(os.path.join(HERE, "results", "a10", "params.json"), "w"), indent=1)
print("trunk", out["trunk_total"], trunk, "A9 learner total", whole)
for k, c in out["configs"].items():
    print(k, "decoder", c["decoder_total"], "output(tied)", c["output_layer_total_tied"], "output(untied)", c["output_layer_if_untied_dense"], "system", c["system_total_with_trunk_and_heads"])
    for b, n in c["blocks"].items():
        print("    ", f"{n:>8}", b)
