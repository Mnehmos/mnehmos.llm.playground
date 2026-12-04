"""Q1 explicit closure (Amendment 9): measure the sealed test suite ONCE on the canonical state and
evaluate the registered criteria Q1-a..Q1-e. Aggregates only; nothing here feeds any decision."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io, suite, diagnose                    # noqa: E402

canon = json.load(open(os.path.join(HERE, "..", "state", "CANONICAL.json")))
st = state_io.load(os.path.join(HERE, "..", "state", canon["state"])); d = st.digest()
assert d == canon["digest"]
panels, names = suite.build("test")
diagnose.consistency_check(st.theta, panels)
m = diagnose.measure(st.theta, panels, names.pools["dev"][-2000:], detail=True)
assert st.digest() == d, "measurement altered the state"
b0 = json.load(open(os.path.join(HERE, "results", "b000_test.json")))["results"]
ep = {p: m[p]["episode_acc"] for p in m}
crit = {
    "Q1-a A,B >= 0.99": [ep["A"], ep["B"], ep["A"] >= .99 and ep["B"] >= .99],
    "Q1-b C,D >= 0.95": [ep["C"], ep["D"], ep["C"] >= .95 and ep["D"] >= .95],
    "Q1-c G >= 0.95": [ep["G"], ep["G"] >= .95],
    "Q1-d A,B loss vs b000 <= 1pp": [b0["A"]["episode_acc"] - ep["A"], b0["B"]["episode_acc"] - ep["B"],
                                     b0["A"]["episode_acc"] - ep["A"] <= .01 and b0["B"]["episode_acc"] - ep["B"] <= .01],
    "Q1-e identifier invariance D >= 0.99": [m["D"]["identifier_invariance"], m["D"]["identifier_invariance"] >= .99]}
agg = {p: {k: v for k, v in x.items() if k in ("episodes", "episode_acc", "intent_acc", "program_exact", "native_role_acc", "identifier_invariance")} for p, x in m.items()}
R = {"state": canon["state"], "digest": d, "suite": "test", "measured_once": True,
     "boundary0": {p: b0[p]["episodes"] for p in b0}, "closure": agg, "criteria": crit}
json.dump(R, open(os.path.join(HERE, "results", "q1_closure_test.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
