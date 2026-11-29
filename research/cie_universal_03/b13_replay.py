# Run beside exact PR60 screen.py and screen_follow.py (see README).
import screen as s, time, json, torch as t, csv, pathlib
st=time.process_time();s.pilot()
for c in 'TPH':
 for arm in ['conventional','fixed','programmed','trained','hybrid','replay60','replay240']:
  s.run(c,arm); print(c,arm,flush=True)
choices=['333','333','333','333','333','033','003','033','333','033','333','000']
for k,choice in enumerate(choices,2):
 s.research(k);s.research(k,list(map(int,choice)))
import screen_follow
rows=[]
for p in sorted(s.R.glob('*/stage13.pt')):
 c,arm=p.parent.name.split('_',1);m,_=s.restore(t.load(p,weights_only=True))
 with t.no_grad():err=(m(s.X[s.ex])-s.Y[s.ex]).square().mean(0).sqrt()
 first=0
 for k in range(2,14):
  n,_=s.restore(t.load(p.parent/f'stage{k:02}.pt',weights_only=True))
  with t.no_grad():first+=int((n(s.X[s.ex])[:,k]-s.Y[s.ex,k]).square().mean().sqrt()<=.05)
 rows.append(dict(construction=c,supervision=arm,final=int((err<=.05).sum()),first=first,rmse=float(err.mean())))
with open('replay_summary.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('CPU seconds',time.process_time()-st,flush=True)
