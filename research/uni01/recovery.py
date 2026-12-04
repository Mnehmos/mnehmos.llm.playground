"""CIE-UNI01 Phase I recovery: pin the head of every research lineage.

Reads only local git refs (run `git fetch origin` first). Writes RECOVERY.json.
Lineage -> branch mapping is curated below; everything else is listed as
`unclassified` so nothing silently disappears from the developmental history.
"""
import json, re, subprocess, sys, pathlib

LINEAGES = [
    # (lineage, contribution, branch-regex, canonical head branch)
    ("EDI-Lean", "Lean 4 formalization of EDI obligations",
     r"edi-lean4|edi-formal", "research/cie-edi-lean4"),
    ("EDI", "exact execution, certified memory, structural editing, Lean",
     r"(cie-edi|edi0)", "research/cie-edi08"),
    ("CNP/CPU01", "constructed neural processor, proof-directed investigation",
     r"cie-cpu01|cie-bench", "research/cie-bench36-proof-directed-investigation"),
    ("NGD", "learned recurrent backbone + constructed geometry + Lean",
     r"cie-ngd01", "research/cie-ngd01-update200"),
    ("T05", "learned byte-level conversational transformer (Agent L successor)",
     r"cie-t05", "research/cie-t05-replay-step700"),
    ("IM", "trained/programmed/hybrid native mathematical execution",
     r"awesome-archimedes", "claude/awesome-archimedes-9foebw"),
    ("M01", "conventional neural mathematics baseline",
     r"cie-m01|math-frontier", "research/cie-m01-v2"),
    ("NEON", "governing mathematical principles and audits",
     r"neon", None),
    ("CDC", "developmental controllability / representation discovery",
     r"cdc-", "research/cdc-c38-semantic-orbits"),
    ("Universal", "universal developmental studies and audits",
     r"cie-universal|cie-v01|cie/supplemental|cie-n0|cie-s0|cie-j0|cie-h2", None),
    ("G05", "computational observability / controllability",
     r"g05", None),
    ("NRI", "original neural representation interpretability",
     r"nri|blinded-nri|generalization-seed|paper-three|conversion-6000|matmul", None),
]
MISSING = [
    ("GLM01 / CCCR-Net", "local commit 0aaf75a; 95,751-parameter model; no remote artifact found"),
    ("Agent L L11 (L09-L11-53)", "CIE-L11-51.zip, CIE-L11-52A.zip; no remote artifact found"),
    ("CIE-T02-audit.zip, CIE-T04-step50.zip", "referenced by T05 README; not in repository"),
    ("CIE-CPU01-CHK07.zip and BENCH36 archive", "delivered separately; only reproducer core in repository"),
    ("T05 original step-525 binary", "unavailable; replay lineage diverges from step 425 (PR #223)"),
]

def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()

def main(out):
    refs = [r for r in git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin").split()
            if r not in ("origin/HEAD", "origin")]
    rows, used = [], set()
    for name, contrib, rx, head in LINEAGES:
        br = sorted(r[len("origin/"):] for r in refs if re.search(rx, r))
        br = [b for b in br if b not in used]
        used.update(br)
        heads = []
        for b in br:
            sha, date, subj = git("log", "-1", "--format=%H%x09%cI%x09%s", "origin/" + b).split("\t", 2)
            heads.append({"branch": b, "sha": sha, "date": date, "subject": subj[:120]})
        rows.append({"lineage": name, "contribution": contrib, "canonical_head": head,
                     "branch_count": len(heads), "branches": heads})
    rest = sorted(r[len("origin/"):] for r in refs if r[len("origin/"):] not in used)
    data = {"main": git("rev-parse", "origin/main"), "lineages": rows,
            "unclassified": rest,
            "missing": [{"artifact": a, "status": s} for a, s in MISSING]}
    pathlib.Path(out).write_text(json.dumps(data, indent=1) + "\n")
    for r in rows:
        h = next((b for b in r["branches"] if b["branch"] == r["canonical_head"]), None)
        print(f'{r["lineage"]:<11} {r["branch_count"]:>3} branches  head={r["canonical_head"]} {h["sha"][:10] if h else ""}')
    print("unclassified:", rest)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RECOVERY.json")
