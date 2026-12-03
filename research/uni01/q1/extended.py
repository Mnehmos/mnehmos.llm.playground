"""Amendment-5 extended boundary measurement: python extended.py <state_dir> <out.json>  (dev suite only)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io, suite, instruments as ins   # noqa: E402


def measure(r, panels):
    t0 = time.process_time()
    R = {"cross_construction": ins.cross_construction(r, panels),
         "cf_membership": {p: ins.cf_membership(r, panels[p]) for p in panels},
         "cf_values": {p: ins.cf_values(r, panels[p]) for p in panels},
         "cf_verb": {p: ins.cf_verb(r, panels[p]) for p in panels},
         "causal_ablation": ins.causal_ablation(r, panels)}
    R["cpu_s"] = round(time.process_time() - t0, 1)
    return R


if __name__ == "__main__":
    st = state_io.load(sys.argv[1]); d = st.digest()
    panels, _ = suite.build("dev")
    R = dict(state=sys.argv[1], digest=d, **measure(st.theta, panels))
    assert st.digest() == d
    json.dump(R, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(R, indent=1)[:6000])
