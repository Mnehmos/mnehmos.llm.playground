import screen as s,torch as t,time,json,copy
from torch.nn import functional as F
for c in 'TPH':
 for arm in ['fit_only','ridge_only','ridge_release','random_features']:
  p=s.R/f'{c}_{arm}';p.mkdir(exist_ok=True);z=s.init(c,13013);t.save(z,p/'stage01.pt');st=time.process_time();logs=[]
  for k in range(2,14):
   m,o=s.restore(z)
   if arm=='random_features':
    G=t.Generator().manual_seed(131800+k);A=F.relu(s.X[s.tr]@t.randn(2,32,generator=G)+t.randn(32,generator=G))
   else:A=m.h(s.X[s.tr]).detach()
   H=t.cat([A,t.ones(len(s.tr),1)],1);v=t.linalg.pinv(H,rcond=.03 if arm.startswith('ridge') else 1e-4)@s.Y[s.tr,k]
   with t.no_grad():m.b.weight[k].copy_(v[:-1]);m.b.bias[k].copy_(v[-1]);o.state.clear()
   if arm=='ridge_release':z=s.move(m,o,k,0,60)
   else:z=s.state(m,o)
   old,new=s.losses(m,k);logs.append(dict(k=k,old=old,new=new,cond=float(t.linalg.cond(H)),coef_norm=float(v.norm())));t.save(z,p/f'stage{k:02}.pt')
  json.dump(dict(c=c,arm=arm,logs=logs,updates=720 if arm=='ridge_release' else 0,fits=12,cpu=time.process_time()-st),open(p/'log.json','w'))
