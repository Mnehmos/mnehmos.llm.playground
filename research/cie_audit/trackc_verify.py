"""Independent verification of the Track C decoder claims (protocol: research/nri/docs/62_registration_phase9.md §62.V,
fixed before the package was available). Builds the exact objects under test from the Track C code at its pin and
evaluates them with the upstream noise function, using seeds chosen here (620000-620019), not Track C's.

Checks beyond the registered ones (labelled supplementary):
  S1 dense and nonzero parameter counts (decoder head and whole model), including the original hat decoder;
  S2 stress curve beyond the claimed noise levels;
  S3 restoration ablation on identical weights and seeds;
  S4 noise injected AFTER the parameter-free restoration map (it is otherwise immune to weight noise).

Run with the Track C PYTHONPATH (upstream research/nri, Track_C, Track_C_Decoder):
    python trackc_verify.py OUT.json
"""
import json, sys, time
from copy import deepcopy

import torch

torch.set_num_threads(1)
from baseline import B, TYPES, Y                       # Track C core (unchanged)
from compiler import build
import decoder as DEC
import factored as FAC
from sci import robust as RB                            # upstream noise implementation at the pin

SEEDS = list(range(620000, 620020))
HEAD = ("W_in", "W_out", "W_in_final", "W_out_final", "W_U")


@torch.no_grad()
def acc(m):
    out = []
    for i in range(0, len(B.tokens), 2048):
        out.append(m(B.tokens[i:i + 2048], TYPES[i:i + 2048]).argmax(-1))
    return float((torch.cat(out) == Y).float().mean())


def counts(m, head_only):
    ps = [(n, p) for n, p in m.named_parameters() if (not head_only) or n.split(".")[0] in HEAD]
    return dict(dense=sum(p.numel() for _, p in ps), nonzero=int(sum((p != 0).sum() for _, p in ps)))


def panel(m, kind, sigma, seeds=SEEDS):
    a = [acc(RB.noisy(m, sigma, kind, s)) for s in seeds]
    return dict(mean=sum(a) / len(a), min=min(a), n=len(a))


def main(out):
    t0 = time.time()
    base = build()                                       # polynomial C with original hat decoder
    plain = DEC.CoincidenceDecoder(deepcopy(base), "ramp")
    restored = deepcopy(plain); restored.restore = True
    fact = FAC.FactoredDecoder(deepcopy(base))
    fact_norestore = deepcopy(fact); fact_norestore.restore = False
    models = dict(hats=base, ternary_ramp=plain, restored_ternary=restored, factored=fact,
                  factored_no_restore=fact_norestore)
    R = {"seeds": [SEEDS[0], SEEDS[-1]], "clean": {k: acc(m) for k, m in models.items()},
         "params_head": {k: counts(m, True) for k, m in models.items()},
         "params_model": {k: counts(m, False) for k, m in models.items()}}
    # hats decoder lives in the TinyTyped MLP + unembedding
    R["params_head"]["hats"] = dict(
        dense=sum(p.numel() for n, p in base.named_parameters() if n.split(".")[0] in ("W_in", "W_out", "W_U")),
        nonzero=int(sum((p != 0).sum() for n, p in base.named_parameters() if n.split(".")[0] in ("W_in", "W_out", "W_U"))))
    print("clean", R["clean"]); print("head params", R["params_head"], flush=True)
    # registered targets (fresh seeds)
    R["registered"] = {k: {"a_1%": panel(models[k], "a", 0.01), "b_5%": panel(models[k], "b", 0.05)}
                       for k in ("restored_ternary", "factored", "hats")}
    print("registered", json.dumps(R["registered"]), flush=True)
    # S3 restoration ablation (same weights, same seeds)
    R["ablation"] = {k: {"a_1%": panel(models[k], "a", 0.01), "b_5%": panel(models[k], "b", 0.05)}
                     for k in ("ternary_ramp", "factored_no_restore")}
    print("ablation", json.dumps(R["ablation"]), flush=True)
    # S2 stress curves (first 5 fresh seeds)
    R["stress"] = {k: {f"{kind}_{s}": panel(models[k], kind, s, SEEDS[:5])["mean"]
                       for kind, sig in (("a", (0.01, 0.03, 0.1, 0.3)), ("b", (0.05, 0.1, 0.2, 0.3, 0.5))) for s in sig}
                   for k in ("restored_ternary", "factored")}
    print("stress", json.dumps(R["stress"]), flush=True)
    # S4 noise after the parameter-free restoration map
    orig_d, orig_f = DEC.restore_region, FAC.restore_region
    R["post_restore_noise"] = {}
    for eps in (0.05, 0.1, 0.2, 0.3):
        res = {}
        for k, m in (("restored_ternary", restored), ("factored", fact)):
            vals = []
            for s in SEEDS[:5]:
                g = torch.Generator().manual_seed(s)
                noisy_restore = lambda x, g=g: orig_d(x) + eps * torch.randn(x.shape, generator=g)
                DEC.restore_region = noisy_restore; FAC.restore_region = noisy_restore
                vals.append(acc(m))
            DEC.restore_region, FAC.restore_region = orig_d, orig_f
            res[k] = sum(vals) / len(vals)
        R["post_restore_noise"][str(eps)] = res
    print("post-restore noise", json.dumps(R["post_restore_noise"]), flush=True)
    R["seconds"] = time.time() - t0
    open(out, "w").write(json.dumps(R, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
