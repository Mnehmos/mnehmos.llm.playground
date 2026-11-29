"""Recompute headline measurements from the supplemental evidence tables."""
import csv, hashlib, sys
from pathlib import Path
from statistics import mean
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
r = root / 'results'
def rows(pattern):
    return [x for p in sorted(r.glob(pattern)) for x in csv.DictReader(p.open())]
def total(rs,k):
    return sum(float(x[k]) for x in rs)
out=[]
def add(test,arm,correct,n):
    out.append((test,arm,format(correct,'.12g'),format(n,'.12g')))
for mode in ('physical','difference','projector','oracle_native','affine'):
    a=[x for x in rows('transport_exam_*.csv') if x['trainops']=='no_compare' and x['panel']=='op3' and x['mode']==mode]
    add('comparison_joint_operands',mode,total(a,'joint_correct'),total(a,'n'))
    add('comparison_task_output',mode,total(a,'correct'),total(a,'n'))
for mode in ('physical','difference','projector','direct_native','raw_oracle'):
    a=[x for x in rows('synthesis_exam_*.csv') if x['mode']==mode]
    add('downstream_qualification',mode,total(a,'qualified'),len(a))
for name in ('multi_train_*.csv','cf_train_*.csv'):
    a=rows(name); add('stage_checkpoints',name,len(a),len(a))
a=rows('reload_audit.csv');add('reload','prediction_matches',total(a,'matches'),total(a,'n'))
a=rows('dev_*.csv');add('meta_trials','development',len(a),len(a))
a=[x for fam in ('native','poly','rational','piecewise','integer','composed') for x in rows('exam_'+fam+'_*.csv')];add('meta_trials','exam',len(a),len(a))
for arm in sorted(set(x['arm'] for x in rows('meta_transplant.csv'))):
    a=[x for x in rows('meta_transplant.csv') if x['price']=='1000' and x['H']=='128' and x['unfamiliar']=='True' and x['arm']==arm]
    if a: add('modeled_unfamiliar_cost',arm,mean(float(x['marginal_score']) for x in a),mean(float(x['lifecycle_score']) for x in a))
manifest=root/'SHA256SUMS'
if manifest.exists():
    for line in manifest.read_text().splitlines():
        h,p=line.split('  ',1)
        assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
writer=csv.writer(sys.stdout,lineterminator='\n');writer.writerow(['test','arm','numerator_or_marginal','denominator_or_partial_lifecycle']);writer.writerows(out)
