"""Compare accounting-v1 result files (results/accounting_v1/) with their accounting-v2 reruns
(results/).  Accounting v2 only re-attributes cone marking (learning -> learn_cone, best-member
update -> best_cone; v1 charged both to check_cone).  Therefore, per run and phase:
  - total activations must be identical;
  - every region other than check_cone / learn_cone / best_cone must be identical;
  - check_cone(v1) == check_cone(v2) + learn_cone(v2) + best_cone(v2);
  - counters (a counter absent from v1 counts as 0) and audits must be identical.
Exit 1 on any mismatch.  Usage: python3 -I diagnostics/accounting_v2_compare.py
"""
import json, sys
from pathlib import Path

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parent.parent / 'results'
CONE = ('check_cone', 'learn_cone', 'best_cone')
bad = []; n = 0


def phases(d):
    for r in d['rows']:
        key = r.get('config') or r.get('name')
        ph = r.get('phases') or {k: v for k, v in r.items() if isinstance(v, dict) and 'activations' in v}
        for p, v in ph.items():
            yield (key, p), v


for old in sorted((R / 'accounting_v1').glob('*.json')):
    new = R / old.name
    if not new.exists():
        print('missing v2 rerun:', old.name); bad.append(old.name); continue
    a, b = json.loads(old.read_text()), json.loads(new.read_text())
    if b.get('accounting') != 2:
        print('not v2:', old.name); bad.append(old.name); continue
    A, B = dict(phases(a)), dict(phases(b))
    if A.keys() != B.keys():
        bad.append((old.name, 'phase keys')); continue
    for k in A:
        x, y = A[k], B[k]; n += 1
        rx, ry = x.get('regions', {}), y.get('regions', {})
        ok = x['activations'] == y['activations']
        ok &= all(rx.get(r, 0) == ry.get(r, 0) for r in set(rx) | set(ry) if r not in CONE)
        ok &= rx.get('check_cone', 0) == sum(ry.get(r, 0) for r in CONE)
        cx, cy = x.get('counters', {}), y.get('counters', {})        # counters added after v1 (e.g. learn_judged_out) count as 0
        ok &= all(cx.get(c, 0) == cy.get(c, 0) for c in set(cx) | set(cy)) and x.get('audit') == y.get('audit')
        if 'decisions' in x and 'decisions' in y:
            ok &= x['decisions'] == y['decisions']
        if not ok:
            bad.append((old.name, k))
    print(old.name, 'phases', len(A), 'OK' if not any(isinstance(e, tuple) and e[0] == old.name for e in bad) else 'MISMATCH')
print('compared phases:', n, 'mismatches:', len(bad))
sys.exit(1 if bad else 0)
