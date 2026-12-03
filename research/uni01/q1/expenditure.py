"""Complete developmental accounting for Q1 (Amendment 5). Reads boundaries/*.json and decisions.jsonl.

Accepted updates are developmental age. Expenditure counts every attempted update, every token
trained, training CPU, diagnostic CPU and researcher modifications. Diagnostic CPU was not recorded
before Amendment 5; for those sprints it is estimated from a timed re-run of the same measurement
(diagnose.py on q1_b050: 127 CPU-s) and marked as an estimate."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
EST_DIAG = 127.0
dec = {}
for line in open(os.path.join(HERE, "decisions.jsonl")):
    d = json.loads(line); dec[d["sprint"]] = d["verdict"]
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "boundaries", "*.json"))):
    b = json.load(open(f)); sid = b["sprint"]; n = b["spec"].get("updates", 25)
    role = "control" if (sid.startswith(("f", "c13")) or sid.endswith("_conv") or sid in ("s02a", "s02b", "s02c", "s08a")) else "intervention"
    rows.append({"sprint": sid, "parent": b["parent"], "role": role, "verdict": dec.get(sid, "pending"),
                 "updates": n,
                 "cpu_train_s": b.get("cpu_train_s", 0.0),
                 "cpu_diag_s": b.get("cpu_diagnostic_s", EST_DIAG), "diag_estimated": "cpu_diagnostic_s" not in b,
                 "inserted": b.get("inserted") or [k for k in ("add_kbit", "add_type_head", "add_value_identity_head") if b["spec"].get(k)]})
extra = {"boundary-0 diagnosis dev+test (estimate)": 2 * EST_DIAG, "b050 extended instruments": 137.4,
         "S09 paraphrase geometry, 5 states (estimate)": 60.0}
for name in ("s10_edit_selection", "s10b_selection"):
    p = os.path.join(HERE, "results", name + ".json")
    if os.path.exists(p):
        extra[f"{name} (alpha search)"] = json.load(open(p))["cpu_s"]
acc = [r for r in rows if r["verdict"] == "promote"]
T = {"sprints_attempted": len(rows), "interventions": sum(r["role"] == "intervention" for r in rows),
     "controls": sum(r["role"] == "control" for r in rows), "promoted": len(acc),
     "updates_attempted": sum(r["updates"] for r in rows), "updates_accepted": sum(r["updates"] for r in acc),
     "cpu_train_s": round(sum(r["cpu_train_s"] for r in rows), 1),
     "cpu_diag_s": round(sum(r["cpu_diag_s"] for r in rows) + sum(extra.values()), 1),
     "inserted_components": sorted({c for r in acc for c in r["inserted"]}),
     "researcher_modifications": {"amendments": 9, "instrument_corrections": 4,
                                  "function_changing_edits_promoted": 1, "insertions_promoted": 3}}
T["diag_to_train_cpu_ratio"] = round(T["cpu_diag_s"] / max(T["cpu_train_s"], 1e-9), 1)
json.dump({"totals": T, "extra_measurements_cpu_s": extra, "sprints": rows},
          open(os.path.join(HERE, "results", "expenditure.json"), "w"), indent=1)
print(json.dumps(T, indent=1))
for r in rows:
    print(f'{r["sprint"]:10s} {r["role"]:12s} {r["verdict"]:8s} upd {r["updates"]:3d} train {r["cpu_train_s"]:5.1f}s diag {r["cpu_diag_s"]:6.1f}s{"*" if r["diag_estimated"] else ""}')
