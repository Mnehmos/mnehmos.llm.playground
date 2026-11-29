from access import *
import csv,sys
p=OUT/'access.csv'; rows=list(csv.DictReader(p.open())) if p.exists() else []
keys=['cv','read','reg','prot','blocked','unfamiliar','ordered','seed','fraction']
def key(row):return tuple(float(row[k]) for k in keys)
done=set(key(r) for r in rows);plan=[]
for frac in [1.,.25,.55]:
 for read,reg,prot in itertools.product([0,1],[1,0],[0,1]):
  for seed in [6201,6202,6203]:plan.append((1,read,reg,prot,seed,frac,False,False,False))
 if frac==1.:
  for read,prot in itertools.product([0,1],repeat=2):
   for seed in [6201,6202,6203]:plan.append((1,read,1,prot,seed,1.,True,False,False))
for read,reg,prot in itertools.product([0,1],repeat=3):
 for frac in [.25,.55,1.]:
  for seed in [6201,6202,6203]:plan.append((0,read,reg,prot,seed,frac,False,False,False))
for cv,read,reg,prot,ordered in [(1,0,1,1,False),(1,1,0,0,False),(0,1,0,0,False),(1,0,1,1,True)]:
 for seed in [6201,6202,6203]:plan.append((cv,read,reg,prot,seed,1.,False,True,ordered))
count=0
for cv,read,reg,prot,seed,frac,blocked,unf,ordered in plan:
 k=(cv,read,reg,prot,int(blocked),int(unf),int(ordered),seed,frac)
 if k in done:continue
 rows.append(one(cv,read,reg,prot,seed,frac,blocked,unf,ordered));write_csv(p,rows);done.add(k);print('completed',len(rows),k,flush=True);count+=1
 if count>=int(sys.argv[1]):break
