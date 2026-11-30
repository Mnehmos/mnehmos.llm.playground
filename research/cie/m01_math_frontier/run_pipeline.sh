#!/bin/bash
# Registered pipeline after the grid: select -> Phase 1+2 -> select Phase 3 -> Phase 3 -> analysis
set -e
cd "$(dirname "$0")"
. /home/user/.venv-md/bin/activate
grep -q SELECTED runs/selection_grid.txt 2>/dev/null || python selection.py grid | tee runs/selection_grid.txt
python orchestrate.py --phase p1,p2 --parallel 4 >> runs/orch_p12.log 2>&1
python selection.py p3 | tee runs/selection_p3.txt
python orchestrate.py --phase p3 --parallel 3 >> runs/orch_p3.log 2>&1
python frontier.py && python analyze.py > runs/analyze.txt
