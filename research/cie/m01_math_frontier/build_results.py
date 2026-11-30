"""Assemble RESULTS.md from hand-written sections and generated tables (no numbers typed by hand into tables)."""
import os
H = os.path.dirname(os.path.abspath(__file__))
r = lambda p: open(os.path.join(H, p)).read()
dec = r("results/decisions.md")
table, verdict = dec.split("\n\n", 1)
p3 = r("results/phase3_modules.md")
body = (r("results_head.md") + "\n" + table + "\n\nVerdicts (as computed by `analyze.py`):\n\n```json\n" + verdict.strip() + "\n```\n"
        "\n## Phase 3 — winner arm T at 8M, 3 seeds, full exam\n\n"
        "Arm and size were chosen by the registered interpolation-only rule (`runs/selection_p3.txt`): 8M seed-mean dev "
        "interpolation was T 0.0680, T+D 0.0676, L 0.0653, L+D 0.0505. Each seed trained 3,564 updates (228,096 examples) "
        "and was scored once, from its final checkpoint, on all 2,000 questions per module. The five weakest modules per split "
        "are in bold (ties broken alphabetically; see note 3 below).\n" + p3)
tail = r("results_tail.md")
tail = tail.replace("ERROR_TABLE", r("results/error_analysis.md").strip())
tail = tail.replace("COMPUTE_TABLE", r("results/compute.md").strip())
tail = tail.replace("RUNS_TABLE", r("results/runs_table.md").strip())
open(os.path.join(H, "RESULTS.md"), "w").write(body + tail)
print("ok")
