"""Audit measured B15 aggregates against the exact extracted work directory.
Usage: python audit.py /path/to/B15/work
This is a table/integrity audit, not native model execution.
"""
import csv, hashlib, json, pathlib, sys
from collections import defaultdict

root = pathlib.Path(sys.argv[1])
def load(name):
    return json.loads((root/'results'/name).read_text())
n = 0
for line in (root/'SHA256SUMS').read_text().splitlines():
    h,p = line.split('  ',1)
    assert hashlib.sha256((root/p).read_bytes()).hexdigest() == h,p
    n+=1
assert n==1237,n
for precision in (32,64):
    rows=load(f'grid_{precision}.json')['rows']
    assert len(rows)==30
    for key,expected in [('correct',182806),('n',182806),('donor',3815),('donor_n',3815),('context_correct',1280),('context_n',1280)]:
        assert sum(r[key] or 0 for r in rows)==expected,(precision,key)
d=load('discovery.json')
assert d['matches']==1 and d['root_held_matches']==49
assert d['root_count']==94774 and d['joint_previews']==18481125
for pol,expected in [('cold',200000),('warm_append',112053),('warm_first',333)]:
    rows=[r for r in d['goals'] if r['policy']==pol and r['goal'] not in ('rem_square','rem_saturation') and r['goal'].startswith('rem_')]
    assert len(rows)==4,rows
    assert sum(r['previews'] for r in rows)==expected
    assert sum(r['held']==49 for r in rows)==(0 if pol=='cold' else 4)
rows=load('recurrence.json')['rows']
assert len(rows)==180
expected={'parent':(512,512),'shared':(512,512),'gn':(512,512),'chart_adam':(512,512),'chart_sgd':(512,512),'dedicated':(512,512),'release9':(74,63),'follow_ads':(72,60),'unrestricted':(0,0),'replay':(0,0)}
for r in rows:
    if r['horizon']==1024:
        assert (r['ordinary'],r['donor'])==expected[r['arm']],r
for r in load('graphs.json')['rows']:
    assert (r['complete'],r['nodes'],r['branches'])==(64,2048,176)
actual=defaultdict(lambda:defaultdict(int))
rows=list(csv.DictReader((root/'matrix'/'summary.csv').open()))
assert len(rows)==81
for r in rows:
    a=actual[r['arm']]
    a[r['c']]+=int(r['final'])
    for k in ('final','continuous','refit'):a[k]+=int(r[k])
for r in csv.DictReader((pathlib.Path(__file__).parent/'summary.csv').open()):
    a=actual[r['arm']]
    for k in ('T','P','H','continuous','refit'):assert a[k]==int(r[k]),(r,a)
    assert a['final']==int(r['total'])
print('B15 archived aggregate and integrity checks passed:',n,'files;',len(rows),'curricula')
