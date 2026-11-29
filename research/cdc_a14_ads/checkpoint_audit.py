"""Audit exported CDC-A14-ADS result tables without editing evidence.
Usage: python checkpoint_audit.py /path/to/extracted/CDC-A14-ADS-evidence
"""
from pathlib import Path
import sys
import pandas as pd

r = Path(sys.argv[1])
q = pd.read_csv(r / "qualification.csv")
l = pd.read_csv(r / "long_qualification.csv")
matrix = pd.read_csv(r / "COVERAGE_MATRIX.csv")
assert len(matrix) == 18 and (matrix.primary_n == 3).all()
assert matrix.primary_pass.sum() == 0
assert len(q) == 81 and q["pass"].sum() == 0
assert len(l) == 99
expected = {"conventional": 0, "fixed": 0, "researcher": 8,
            "programmed": 7, "trained": 4, "hybrid": 7,
            "replay": 9, "sham": 9, "delayed": 7,
            "analytical_retract": 3, "temporary_release": 3}
assert l.groupby("mode")["pass"].sum().to_dict() == expected
b = pd.read_csv(r / "budget_qualification.csv")
assert b.groupby("mode")["pass"].sum().to_dict() == {
    "budget_hybrid": 7, "budget_programmed": 1, "budget_replay": 9,
    "budget_trained": 4, "matched": 0}
c = pd.read_csv(r / "observed_consolidation.csv")
assert c.groupby("mode")["pass"].sum().to_dict() == {"analytic": 6.0, "observed": 6.0}
h = pd.read_csv(r / "historical_exam.csv").groupby("arm").sum(numeric_only=True)
assert h.loc["metric","within"] == 3672 and h.loc["raw","within"] == 1486
assert (h.ordinary_correct == h.ordinary_n).all()
assert (h.raw_recurrent_correct == h.raw_recurrent_n).all()
p = pd.read_csv(r / "precision.csv")
assert len(p) == 111 and p.same.sum() == 111
assert pd.read_csv(r / "sham_equivalence.csv").max_state_diff.max() == 0
print(matrix.to_string(index=False))
print(l.groupby("mode")[["pass","unseen_new","unseen_ret","hidden_move"]].mean())
print("Checkpoint table assertions passed. Not a new execution or tensor replay.")
