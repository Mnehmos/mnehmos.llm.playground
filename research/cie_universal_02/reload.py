from pilot import *
import pandas as pd,ast,hashlib
rows=pd.read_csv(OUT/'matrix.csv');count=0;trace=0;maxdiff=0.; mismatches=[]
for a,typ,seed in parents():
 m,teacher,data,_=world(seed,a,typ)
 p=torch.load(STATE/f'parent_{a}_{typ}_{seed}.pt',weights_only=False)
 assert all(torch.equal(v,p['model'][k]) for k,v in m.state_dict().items())
 for r in rows[(rows.arch==a)&(rows.type==typ)&(rows.seed==seed)].itertuples():
  p=torch.load(STATE/f'{a}_{typ}_{seed}_{r.arm}_{r.stage}.pt',weights_only=False);m.load_state_dict(p['model']);e=rms(m,data[2],r.stage+1);d=max(abs(x-y) for x,y in zip(e,ast.literal_eval(r.exam_errors)));maxdiff=max(maxdiff,d);count+=len(e);rr=recurrence(m,teacher,r.stage,seed+999);trace+=32
  if d>1e-10 or rr[0]!=r.rec_nodes or rr[1]!=r.rec_traces or abs(rr[2]-r.rec_max)>1e-10:mismatches.append([a,typ,seed,r.arm,r.stage,d,rr])
print(dict(parents=36,stage_states=len(rows),rms_values=count,trace_count=trace,maxdiff=maxdiff,mismatches=mismatches));assert not mismatches
