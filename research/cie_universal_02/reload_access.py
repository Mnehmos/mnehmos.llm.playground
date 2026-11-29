from access import *
import pandas as pd
rows=pd.read_csv(OUT/'access.csv');maxdiff=0.;count=0;fails=[]
for r in rows.itertuples():
 m=Model(r.cv,r.read,r.reg,r.prot,bool(r.blocked),bool(r.ordered));key=f'access_{r.cv}{r.read}{r.reg}{r.prot}_{r.seed}_{r.fraction}_{r.blocked}_{r.unfamiliar}_{r.ordered}';p=torch.load(STATE/(key+'.pt'),weights_only=False);m.load_state_dict(p['model']);assert not torch.isin(p['train1'],torch.where(unseen|withheld)[0]).any();target=yu if r.unfamiliar else y2
 for name,ids in [('familiar',~unseen&~withheld),('unseen',unseen&~withheld),('withheld',~unseen&withheld),('both',unseen&withheld)]:
  e=abs(evalacc(m,torch.where(ids)[0],target)-getattr(r,name));maxdiff=max(maxdiff,e);count+=1
  if e>1e-7:fails.append([key,name,e])
print(dict(states=len(rows),accuracy_values=count,maxdiff=maxdiff,mismatches=fails));assert not fails
