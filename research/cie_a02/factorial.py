import paired as a,run as r,pointer as p,torch,torch.nn.functional as F,sys,time,json,hashlib,random
P=r.P;arms=['direct','balanced'];
def rows_for(rng):
 rows=[]
 for _ in range(3):
  x=rng.choice([x for x in r.pools['support'] if x[3][2:]==(0,0,0)]);u,v,*_=x[3];verb=next(t for t in r.verbs if t in x[0].split());rows.extend(r.relation(u,v,verb,s,q,role) for s in range(2) for q in range(2) for role in range(2))
 return rows+[rng.choice(r.maths) for _ in range(4)]+[rng.choice(r.defs) for _ in range(4)]
def load(arm,step):return a.load(arm,step)
def update(m,o,rng,arm):
 rows=rows_for(rng);z,y,pos,foil=r.batch(rows);log,_,atts=m(z);ix=torch.arange(r.B);first=log[ix,pos];corr=y[ix,pos];ce=F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=0);loss=ce+.5*F.cross_entropy(first[:24],corr[:24]);src=torch.tensor([r.encode(row)[0].index(int(corr[i])) for i,row in enumerate(rows[:24])]);ptr=atts[-1][ix[:24],0,pos[:24],src];aux=-ptr.clamp_min(1e-20).log().mean();
 if arm=='direct':loss=loss+.5*aux
 o.zero_grad();loss.backward();gr={n:float(t.grad.norm()) for n,t in m.named_parameters()};o.step();return int((y!=0).sum()),float(loss.detach()),float(aux.detach()),gr,repr(rows)
def novel_panels():
 rng=random.Random(12044);out={}
 for s in range(2):
  pool=[x for x in r.allrel if r.flags(x)[0] and x[3][2:]==(s,0,0)];rows=[]
  for x in rng.sample(pool,48):
   u,v,_,_,_=x[3];verb=next(t for t in r.verbs if t in x[0].split());
   for role in range(2):
    z=r.relation(u,v,verb,s,0,role);prompt=z[0].split(' . ')[0]+' . who is the '+['actor','recipient'][role]+' ?';rows.append((prompt,*z[1:]))
  out['novel_active' if s==0 else 'novel_passive']=rows
 return out
@torch.no_grad()
def diagnostics(m):
 # evaluate shared original and new held phrasing panels, retaining separate counts
 old=r.panels;original=old();extra=novel_panels();r.panels=lambda:{**original,**extra};r.pools.update({k:None for k in extra});
 try:ev,d=a.diagnostic(m)
 finally:
  r.panels=old
  for k in extra:del r.pools[k]
 for key,rows in {**original,**extra}.items():
  if key in ('math','dictionary'):continue
  z,y,pos,foil=r.batch(rows);correct=[False]*len(rows)
  for length in sorted(set((pos+1).tolist())):
   inds=[i for i in range(len(rows)) if pos[i]+1==length];seq=z[inds,:length];gen=[]
   for _ in range(8):
    nxt=m(seq)[0][:,-1].argmax(-1);gen.append(nxt);seq=torch.cat([seq,nxt[:,None]],1)
   for i,toks in zip(inds,torch.stack(gen,1).tolist()):
    if 3 in toks:toks=toks[:toks.index(3)]
    correct[i]=' '.join(r.vocab[t] for t in toks)==rows[i][1]
  ev[key]['pair_full_exact']=sum(correct[i] and correct[i+1] for i in range(0,len(rows),2))/(len(rows)/2)
 return ev,d
if __name__=='__main__':
 old=int(sys.argv[1]);new=old+25;out={}
 if old==150:
  m,o,rng=load('direct',old);ev,d=diagnostics(m);(P/'factorial-baseline.json').write_text(json.dumps({'panels':ev,'diag':d},indent=2))
  for arm in arms:
   m,o,rng=load(arm,old);update(m,o,rng,arm);dg=r.digest(m,o,rng,151);m,o,rng=load(arm,old);update(m,o,rng,arm);assert dg==r.digest(m,o,rng,151)
 for arm in arms:
  m,o,rng=load(arm,old);before=torch.cat([x.detach().flatten() for x in m.parameters()]);start=time.perf_counter();tokens=0;losses=[];auxs=[];hh=hashlib.sha256()
  for _ in range(25):
   t,l,au,gr,rows=update(m,o,rng,arm);tokens+=t;losses.append(l);auxs.append(au);hh.update(rows.encode())
  seconds=time.perf_counter()-start;dg=r.save(m,o,rng,new,arm);m,o,rng=load(arm,new);after=torch.cat([x.detach().flatten() for x in m.parameters()]);st=time.perf_counter();ev,d=diagnostics(m);out[arm]={'tokens':tokens,'seconds':seconds,'audit_seconds':time.perf_counter()-st,'batch_sha':hh.hexdigest(),'loss':[losses[0],losses[-1]],'aux':[auxs[0],auxs[-1]],'gradient':gr,'displacement':float((after-before).norm()),'moment':float(torch.cat([x['exp_avg'].flatten() for x in o.state.values()]).norm()),'second_moment':float(torch.cat([x['exp_avg_sq'].flatten() for x in o.state.values()]).norm()),'gate':float(m.g.detach()),'digest':dg,'panels':ev,'diag':d}
 assert out['direct']['batch_sha']==out['balanced']['batch_sha'];(P/f'factorial-{new}.json').write_text(json.dumps(out,indent=2));
 for arm,rec in out.items():print(arm,{k:(round(v['exact'],3),round(v.get('pair_joint',0),3)) for k,v in rec['panels'].items()},'novel passive',rec['diag']['novel_passive'],'grad',{k:v for k,v in rec['gradient'].items() if k in ('a.weight','b.weight','g')},'disp',rec['displacement'],'mom',rec['moment'],'aux',rec['aux'],'samples',rec['panels']['novel_passive']['samples'][:2])
