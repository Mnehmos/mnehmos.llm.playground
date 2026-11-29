"""Reproduce archive-level audit on U10_compact.zip. No model execution."""
import hashlib, json, sys, zipfile
from pathlib import Path
EXPECTED='27d20c3bfa28f33f2169af97a3bc5bf95cc2c6dbcad9b36b28c73aca92dd414a'
def audit(path):
    sha=hashlib.sha256(Path(path).read_bytes()).hexdigest(); assert sha==EXPECTED
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names=z.namelist(); load=lambda n:json.loads(z.read(n))
        rows=[(n,load(n)) for n in names if '/runs/' in n and n.endswith('.json') and n.startswith(('runs/u10/','runs/u10_seed6901/','runs/u10_seed6902/'))]
        base=[r for n,r in rows if n.startswith('runs/u10/')]
        ng=[r for r in base if r['arm']=='cproj_nogate']; rec=[r for r in base if r['arm']=='reclaim_fixed']; old=[r for r in base if r['arm']=='reclaim']
        dist={}
        for g in ('u10','u10_seed6901','u10_seed6902'):
            a=[r for n,r in rows if n.startswith('runs/'+g+'/') and r['arm']=='distill_dom' and r['learner'].startswith('H_')]
            exact=[r for r in a if r['exam']['n_changed_domain']==0]
            dist[g]={'n':len(a),'exact':len(exact),'numeric_exact':sum(r['exam']['logit_maxdiff']==0 for r in a),'endpoint_exact_but_logged_drift':sum(any(y['old_identity_domain']<1 for y in r['log']) for r in exact)}
        lineages=[]
        for n in names:
            if n.endswith('/lineage.json'):
                x=load(n); lineages.append({'learner':x['learner'],'stages':[{'stage':s['stage'],'why':s['why'],'chosen':s['chosen'],'null_dim':s['branches']['reclaim']['cost']['null_dim'],'dead_used':s['branches']['reclaim']['cost']['dead_used'],'identities':{k:v for k,v in s['exam'].items() if k.startswith('identity')}} for s in x['stages']]})
        verdict=load('runs/u10/analysis.json')['verdicts']['14_judgment']
        return {'sha256':sha,'members':len(names),'rows':len(rows),'base_rows':len(base),'diverged':sum(r['diverged'] is not None and r['diverged'] is not False for r in ng),'ungated_rows':len(ng),'reclaim_fixed':{'total':len(rec),'zero_logit_diff':sum(r['exam']['logit_maxdiff']==0 for r in rec),'zero_prediction_changes':sum(r['exam']['n_changed_domain']==0 for r in rec)},'old_reclaim':{'min_identity':min(r['exam']['old_identity_domain'] for r in old),'max_logit_diff':max(r['exam']['logit_maxdiff'] for r in old)},'distill_H':dist,'lineages':lineages,'checkpoint_paths_listed':len(load('checkpoint_sha256.json')),'checkpoint_files_present':sum(n.endswith('.pt') for n in names),'selector_archived_summary':{k:{f:verdict[k][f] for f in ('median_regret','joint','wall')} for k in ('rule','always_expand')},'diagnosis_seconds':verdict['diagnosis_seconds']}
if __name__=='__main__': print(json.dumps(audit(sys.argv[1]),indent=2))
