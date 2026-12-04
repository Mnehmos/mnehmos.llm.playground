import run as r,pointer as p,torch,torch.nn.functional as F,random,sys,json,time,hashlib,copy
P=r.P; arms=['pair','ce'];
def rows_for(rng):
 rows=[]
 for _ in range(12):
  a=rng.choice([x for x in r.pools['support'] if x[3][-1]==0]); u,v,s,q,_=a[3]; verb=next(t for t in r.verbs if t in a[0].split());rows.extend([a,r.relation(u,v,verb,s,q,1)])
 return rows+[rng.choice(r.maths) for _ in range(4)]+[rng.choice(r.defs) for _ in range(4)]
def load(arm,step):
 if step==150:return p.load('pointer',150)
 ck=torch.load(P/f'{arm}-{step:03}.pt',weights_only=False);m,o,rng=p.load('pointer',150);m.load_state_dict(ck['model']);o.load_state_dict(ck['optim']);rng.setstate(ck['rng']);torch.set_rng_state(ck['torch_rng']);assert r.digest(m,o,rng,step)==ck['digest'];return m,o,rng
def update(m,o,rng,arm):
 rows=rows_for(rng);z,y,pos,foil=r.batch(rows);log,_,_=m(z);ix=torch.arange(r.B);first=log[ix,pos];corr=y[ix,pos];ce=F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=0);margin=first[ix[:24],corr[:24]]-first[ix[:24],foil[:24]];loss=ce+.5*F.cross_entropy(first[:24],corr[:24]);
 if arm=='pair':loss=loss+.5*F.softplus(1-margin.reshape(-1,2).mean(1)).mean()+.5*F.softplus(1-margin).mean()
 o.zero_grad();loss.backward();gr={n:float(t.grad.norm()) for n,t in m.named_parameters()};o.step();return int((y!=0).sum()),float(loss.detach()),gr,repr(rows)
@torch.no_grad()
def diagnostic(m):
 ev=r.evaluate(m);out={}
 for key,rows in r.panels().items():
  if key not in r.pools:continue
  z,y,pos,foil=r.batch(rows);ix=torch.arange(len(rows));log,h,att=m(z);f=log[ix,pos];g=y[ix,pos];pred=f.argmax(-1);d=f[ix,g]-f[ix,foil];at=att[-1][:,0]; weights=[]
  for i,row in enumerate(rows):
   ids,_,_=r.encode(row);weights.append([float(at[i,pos[i],ids.index(int(g[i]))]),float(at[i,pos[i],ids.index(int(foil[i]))])])
  w=torch.tensor(weights); gap=w[:,0]-w[:,1];out[key]={'candidate':float(((pred==g)|(pred==foil)).float().mean()),'same_answer':float((pred[::2]==pred[1::2]).float().mean()),'pair_margin_min':float(d.reshape(-1,2).min(1).values.mean()),'pointer_gap':float(gap.mean()),'role_flip_gap':float(gap.reshape(-1,2).sum(1).mean()),'query_hidden_distance':float((h[ix,pos][::2]-h[ix,pos][1::2]).norm(dim=1).mean()),'attention':w.mean(0).tolist()}
 return ev,out
def main():
 old=int(sys.argv[1]);new=old+25;out={}
 if old==150:
  m,o,rng=load('pair',old);st=time.perf_counter();ev,d=diagnostic(m);(P/'baseline.json').write_text(json.dumps({'panels':ev,'diag':d,'seconds':time.perf_counter()-st},indent=2));
  for arm in arms:
   m,o,rng=load(arm,old);update(m,o,rng,arm);a=r.digest(m,o,rng,151);m,o,rng=load(arm,old);update(m,o,rng,arm);assert a==r.digest(m,o,rng,151)
 for arm in arms:
  m,o,rng=load(arm,old);before=torch.cat([t.detach().flatten() for t in m.parameters()]);st=time.perf_counter();tokens=0;loss=[];hh=hashlib.sha256()
  for _ in range(25):
   t,l,gr,rows=update(m,o,rng,arm);tokens+=t;loss.append(l);hh.update(rows.encode())
  tr=time.perf_counter()-st;dg=r.save(m,o,rng,new,arm);m,o,rng=load(arm,new);assert dg==r.digest(m,o,rng,new);after=torch.cat([t.detach().flatten() for t in m.parameters()]);st=time.perf_counter();ev,d=diagnostic(m);out[arm]={'panels':ev,'diag':d,'tokens':tokens,'batch_sha':hh.hexdigest(),'seconds':tr,'audit_seconds':time.perf_counter()-st,'loss':[loss[0],loss[-1]],'gradient':gr,'displacement':float((after-before).norm()),'moment':float(torch.cat([x['exp_avg'].flatten() for x in o.state.values()]).norm()),'second_moment':float(torch.cat([x['exp_avg_sq'].flatten() for x in o.state.values()]).norm()),'gate':float(m.g.detach()),'digest':dg}
 assert out['pair']['batch_sha']==out['ce']['batch_sha'];(P/f'audit-{new}.json').write_text(json.dumps(out,indent=2));
 for arm,a in out.items():print(arm,{k:(round(v['exact'],3),round(v.get('pair_joint',0),3)) for k,v in a['panels'].items()},a['diag']['joint'], 'loss',a['loss'],'disp',a['displacement'],'mom',a['moment'],'gate',a['gate'],'grad', {k:v for k,v in a['gradient'].items() if k in ('a.weight','b.weight','g')},'samples',a['panels']['joint']['samples'][:2])
if __name__=='__main__':main()
