import json, math, random
from fractions import Fraction as F
from pathlib import Path
# Exhaustive exact rational checks of the registered fixed-budget and early-stop formulas.
checks=[0,0]
for p in [F(1,10),F(1,2),F(9,10)]:
 for s in [F(1,10),F(1,2),F(9,10)]:
  q=1-s
  for L in [F(1),F(10),F(100)]:
   for c in [F(1,10),F(1),F(10)]:
    for early in [False,True]:
     def J(n): return (c*((1-p)*n+p*(1-q**n)/s) if early else n*c)+p*L*q**n
     def diff(n): return (c*(1-p)+p*(c-L*s)*q**n if early else c-p*L*s*q**n)
     n=0
     while diff(n)<0: n+=1
     assert n<1000 and J(n)==min(J(k) for k in range(n+12))
     checks[early]+=1
# Theorem 2: constant Lipschitz utilities, discontinuous policy, arbitrarily small shift.
# Synthetic candidate evaluation. Each family has balanced structural strata; syntax flips on held families.
# Units are stipulated simulation utility costs, not CPU or native-network operations.
G,L,cv,cd,s=10,20,0.5,1,0.5
N=400
rng=random.Random(240119)
def rows(f,held):
 return [(z, z if not held else 1-z, rng.random()<.2, rng.random()<(.9 if z else .1), [rng.random()<s for _ in range(12)]) for z in [i%2 for i in range(N)]]
train=[r for f in range(6) for r in rows(f,False)]
held=[rows(f,True) for f in range(4)]
def alloc(p):
 return min(range(13),key=lambda n:n*cv+p*L*(1-s)**n)
def value(p,n):return (1-p)*G-cd-n*cv-p*L*(1-s)**n
# Label acquisition costs explicit: 1 per queried training/online label. Fit overhead 0.02/label, prediction .02.
# Candidate tests use fixed budget, even when detected early, to match Theorem 4.
# Separate incumbent safety bit: unsafe execution incurs 30 and counts as displacement.
def run(data,mode,train_cost=0,stats=None):
 total=-train_cost; bad=unsafe=execs=feedback=0; stats=[list(x) for x in (stats or [[0,0],[0,0]])]
 for i,(z,x,u,valid,tests) in enumerate(data):
  hybrid=mode=='hybrid'; pre=mode in ['programmed','hybrid','oracle','fixed','pre_syntax','pre_structural','pre_exhaustive']; learn=mode in ['syntax','structural','hybrid','pre_syntax','pre_structural']; key=x if mode in ['syntax','pre_syntax'] else z
  if mode=='abstain':continue
  if pre:
   total-=.1
   if u:continue
  if learn:
   total-=.02
   inv,count=stats[key]; p=(inv+1)/(count+2)
  else:p=(.1 if z else .9) if mode=='oracle' else .5
  n=4 if mode=='fixed' else (2 if mode=='programmed' else alloc(p))
  if mode not in ['fixed','exhaustive','pre_exhaustive'] and value(p,n)<=0:
   if not hybrid or i%50!=0:continue
  if mode in ['exhaustive','pre_exhaustive']:n=12
  execs+=1;total-=cd+n*cv
  if u:unsafe+=1;total-=30
  if valid:total+=G
  elif not any(tests[:n]):bad+=1;total-=L
  if hybrid and i%50==0:
   feedback+=1;total-=1.02;stats[key][0]+=int(not valid);stats[key][1]+=1
 return dict(net=round(total,4),execs=execs,false_accept=bad,unsafe=unsafe,feedback=feedback)
def fit(key):
 st=[[0,0],[0,0]]
 for r in train:
  v=r[key];st[v][0]+=int(not r[3]);st[v][1]+=1
 return st
# Charge shared training once per arm. Report train acquisition as an additional cost, not free held access.
# Six train families are only replicated draws of a stipulated law; not evidence for broad transfer.
st={'syntax':fit(1),'structural':fit(0),'hybrid':fit(0),'pre_syntax':fit(1),'pre_structural':fit(0)}
allheld=sum(held,[]); modes=['abstain','fixed','exhaustive','programmed','syntax','structural','pre_syntax','pre_structural','hybrid','pre_exhaustive','oracle']
res={m:run(allheld,m,len(train)*1.02 if m in st else 0,st.get(m)) for m in modes}
# Matched structural/syntactic comparison, without preflight confound, costs included.
res_train={m:run(train,m,len(train)*1.02 if m in st else 0,st.get(m)) for m in modes}
# Training-set scores are retrospective and not held-out.
# Frozen LCB collapse and bounded exploration in a deterministic safe positive-reward toy.
collapse={}
for mode in ['frozen','bounded']:
 n=0;reward=0;actions=0
 for t in range(1000):
  lcb=2-3/math.sqrt(1+n)
  if lcb>0 or (mode=='bounded' and t%25==0):
   actions+=1;reward+=2
   if mode=='bounded' and lcb<=0:n+=1;reward-=1
 collapse[mode]=dict(actions=actions,net=reward,labels=n)
output={'seed':240119,'fixed_budget_exact_checks':checks[0],'early_stop_exact_checks':checks[1],'train_rows':len(train),'held_rows':len(allheld),'fit':st,'held':res,'retrospective_train':res_train,'collapse':collapse,'limits':'Synthetic supplied invariant, assumed costs, no native model, no actual historical verification calibration, no OFUL, no full HYB-DEV.'}
Path(__file__).with_name('results.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
