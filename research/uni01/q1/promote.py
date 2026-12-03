"""Record a researcher decision on a sprint candidate.
python promote.py <sprint_id> <promote|reject> <new_state_name|-> "<rationale>"
Promotion appends the decision to M and saves the new canonical state; CANONICAL is updated.
Rejection appends to SUPERVISION ledger only; the canonical state is untouched."""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io  # noqa: E402
STATE = os.path.join(HERE, "..", "state")


def main(sid, verdict, name, why):
    b = json.load(open(os.path.join(HERE, "boundaries", f"{sid}.json")))
    cand = os.path.join(STATE, b["candidate"])
    rec = {"sprint": sid, "verdict": verdict, "rationale": why, "candidate_digest": b["candidate_digest"],
           "parent": b["parent"], "parent_digest": b["parent_digest"]}
    if verdict == "promote":
        st = state_io.load(cand)
        st.log("promote", sprint=sid, rationale=why, candidate_digest=b["candidate_digest"])
        rec["new_state"], rec["new_digest"] = name, state_io.save(st, os.path.join(STATE, name), note=f"UNI01 canonical after Q1 {sid}")
        json.dump({"state": name, "digest": rec["new_digest"]}, open(os.path.join(STATE, "CANONICAL.json"), "w"), indent=1)
    if os.path.isdir(cand):
        shutil.rmtree(cand)  # candidates are regenerable from parent + spec; boundary record is kept
    with open(os.path.join(HERE, "decisions.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
