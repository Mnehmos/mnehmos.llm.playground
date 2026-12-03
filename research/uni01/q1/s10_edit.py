"""S10 direct weight edit: choose the type-head scale alpha without looking at dev.
Rule (registered in Amendment 7): the largest alpha on the grid for which no incumbent decision
changes (role, value, intent) on panel A, Q0 devA/devB and 512 training-stream sentences.
Cost is counted in token-forwards and compared with gradient training of the same head."""
import copy, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io, suite, diagnose                    # noqa: E402
from episodes import Gen, Names, lexicon            # noqa: E402
from develop import q0_panels, decisions            # noqa: E402

GRID = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
PARENT, SID = (sys.argv[1:3] + ["q1_b050", "s10_edit"])[:2] if len(sys.argv) > 2 else ("q1_b050", "s10_edit")
st = state_io.load(os.path.join(HERE, "..", "state", PARENT)); r = st.theta
names = Names(100, lexicon()); panels, _ = suite.build("dev"); devA, devB = q0_panels(names)
inc = diagnose.sents_of(panels["A"]) + diagnose.sents_of(devA) + diagnose.sents_of(devB) + \
      Gen(31337, Names(100, lexicon())).train_sentences(512, ["A", "B"])
ntok = sum(len(s["tokens"]) for s in inc)
_, rp, vp, ip = decisions(r, inc)
t0 = time.process_time(); ok = []
for a in GRID:
    c = copy.deepcopy(r); c.p["Wt"] = c.p["Wt"] * a; c.p["bt"] = c.p["bt"] * a
    _, rc, vc, ic = decisions(c, inc)
    ch = int((rp != rc).sum() + (vp != vc).sum() + (ip != ic).sum())
    ok.append({"alpha": a, "incumbent_changes": ch})
    print(a, ch)
alpha = max(x["alpha"] for x in ok if x["incumbent_changes"] == 0)
R = {"grid": ok, "chosen_alpha": alpha, "incumbent_sentences": len(inc), "incumbent_tokens": ntok,
     "token_forwards": ntok * len(GRID), "cpu_s": round(time.process_time() - t0, 2)}
json.dump(R, open(os.path.join(HERE, "results", f"{SID}_selection.json"), "w"), indent=1)
json.dump({"intervention": f"S10 direct edit: type head scaled by alpha={alpha}, chosen as the largest grid value leaving every incumbent decision unchanged (no dev data used); no gradient updates",
           "scale_type_head": alpha, "updates": 0, "stream_seed": 710, "parent": PARENT},
          open(os.path.join(HERE, "specs", f"{SID}.json"), "w"))
print(R)
