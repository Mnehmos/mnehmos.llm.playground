"""Replay the four ORIGINAL EDI01-04 checkpoints from their archives and compare
their regenerated outputs byte-for-byte with the outputs stored in the archives.

Usage: python3 -I regress_originals.py ../handoff/checkpoints  [out.json]
Each archive is extracted into its own fresh temporary directory; the handoff is
never written to.  Exit status 0 iff every output reproduces exactly.
"""
import hashlib, json, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

CK = Path(sys.argv[1] if len(sys.argv) > 1 else '../handoff/checkpoints')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
PLAN = {'CIE-EDI01-neural-development.zip': (['run.py', 'transfer.py'], ['results.json', 'transfer.json']),
        'CIE-EDI02-recurrent-semantic-memory.zip': (['run.py'], ['results.json']),
        'CIE-EDI03-endogenous-construction.zip': (['run.py'], ['results.json']),
        'CIE-EDI04-neural-controller-edit.zip': (['run.py'], ['results.json'])}
report, ok_all = {}, True
for name, (scripts, outputs) in PLAN.items():
    z = CK / name
    with tempfile.TemporaryDirectory() as td:
        zipfile.ZipFile(z).extractall(td)
        root = next(p.parent for p in Path(td).rglob('run.py') if 'parent' not in p.parts)
        orig = {o: (root / o).read_bytes() for o in outputs}
        t0 = time.time(); logs = []
        for s in scripts:
            r = subprocess.run([sys.executable, s], cwd=root, capture_output=True, text=True)
            logs.append(dict(script=s, returncode=r.returncode, stderr_tail=r.stderr[-400:]))
        same = {o: (root / o).read_bytes() == orig[o] for o in outputs}
        ok = all(l['returncode'] == 0 for l in logs) and all(same.values())
        ok_all &= ok
        report[name] = dict(archive_sha256=hashlib.sha256(z.read_bytes()).hexdigest(), runs=logs,
                            byte_identical=same, seconds=round(time.time() - t0, 1), ok=ok)
        print(name, 'OK' if ok else 'FAIL', same, report[name]['seconds'], 's', flush=True)
report['all_ok'] = ok_all
if OUT: OUT.write_text(json.dumps(report, indent=2))
sys.exit(0 if ok_all else 1)
