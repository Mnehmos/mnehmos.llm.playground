import torch as t, numpy as np, copy, time, json, csv, sys, pathlib, math
from torch import nn
from torch.nn import functional as F
P=pathlib.Path(__file__).parent; R=P/'screen'; R.mkdir(exist_ok=True); t.set_num_threads(1); t.set_default_dtype(t.float64)
X=t.cartesian_prod(t.linspace(-1,1,13),t.linspace(-1,1,13)); x,y=X.T
Y=t.stack([x,y,(x+y)/2,(x-y)/2,(x-y).abs()/2,t.maximum(x,y),t.minimum(x,y),x*y,x*x,y*y,F.relu(x+y-.5)/1.5,(x+y).clamp(-.5,.5)*2,(x.abs()+y.abs())/2,(x-y).abs()*(x+y).abs()],1)
perm=t.randperm(169,generator=t.Generator().manual_seed(131300));tr,dv,ex=perm[:89],perm[89:121],perm[121:];t.save(dict(X=X,Y=Y,tr=tr,dv=dv,ex=ex),R/'panels.pt')
class Net(nn.Module):
 def __init__(self):super().__init__();self.a=nn.Linear(2,32);self.b=nn.Linear(32,14)
 def h(self,x):return self.a(x).relu()
 def forward(self,x):return self.b(self.h(x))
def newopt(m):return t.optim.SGD(m.parameters(),lr=.035,momentum=.9)
def state(m,o):return dict(model=copy.deepcopy(m.state_dict()),opt=copy.deepcopy(o.state_dict()))
def restore(s):m=Net();m.load_state_dict(s['model']);o=newopt(m);o.load_state_dict(s['opt']);return m,o
def init(c,seed):
 t.manual_seed(seed);m=Net();m.b.weight.data.zero_();m.b.bias.data.zero_();o=newopt(m)
 if c!='T':
  dirs=[(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)]
  feats=[(d,0.) for d in dirs]+[(d,k) for k in [-.5,.5,-1.,1.] for d in dirs[:6]]
  n=32 if c=='P' else 16
  for j,(d,k) in enumerate(feats[:n]):m.a.weight.data[j]=t.tensor(d);m.a.bias.data[j]=k
  m.b.weight.data[0,:2]=t.tensor([1.,-1.]);m.b.weight.data[1,2:4]=t.tensor([1.,-1.])
 if c!='P':
  for _ in range(200):o.zero_grad();loss=(m(X[tr])[:,:2]-Y[tr,:2]).square().mean();loss.backward();o.step()
 return state(m,o)
def losses(m,k,ids=dv):
 with t.no_grad():e=(m(X[ids])[:,:k+1]-Y[ids,:k+1]).square().mean(0);return float(e[:k].mean()),float(e[k])
def vector(m):return t.cat([p.detach().flatten() for p in m.parameters()])
def grads(m,k):
 z=m(X[tr]);a=(z[:,:k]-Y[tr,:k]).square().mean();b=(z[:,k]-Y[tr,k]).square().mean();g1=t.autograd.grad(a,m.parameters(),retain_graph=True);g2=t.autograd.grad(b,m.parameters());return a,b,g1,g2
def move(m,o,k,act,n):
 if act==1:o.state.clear()
 if act==3:
  with t.no_grad():
   H=t.cat([m.h(X[tr]),t.ones(len(tr),1)],1);v=t.linalg.pinv(H,rcond=1e-4)@Y[tr,k];m.b.weight[k].copy_(v[:-1]);m.b.bias[k].copy_(v[-1]);o.state.clear()
 for j in range(n):
  o.zero_grad()
  if act==2:
   a,b,g1,g2=grads(m,k);dot=sum((a*b).sum() for a,b in zip(g1,g2));norm=sum(a.square().sum() for a in g1);alpha=min(float(dot/(norm+1e-12)),0.)
   for p,u,v in zip(m.parameters(),g1,g2):p.grad=v-alpha*u+u
   for g in o.param_groups:g['momentum']=0.
   o.step()
   for g in o.param_groups:g['momentum']=.9
   o.state.clear()
  else:
   pred=m(X[tr]);new=(pred[:,k]-Y[tr,k]).square().mean();old=(pred[:,:k]-Y[tr,:k]).square().mean();loss=new if act in (4,5) else new+2*old;loss.backward()
   if act==5:
    m.a.weight.grad.zero_();m.a.bias.grad.zero_();m.b.weight.grad[:k].zero_();m.b.bias.grad[:k].zero_();o.state.clear()
   o.step()
 return state(m,o)
def features(m,o,k,act):
 a,b,g1,g2=grads(m,k);u=t.cat([v.flatten() for v in g1]);v=t.cat([v.flatten() for v in g2]);mom=sum(float(s.get('momentum_buffer',t.tensor(0.)).square().sum()) for s in o.state.values())
 old,new=losses(m,k);f=[math.log1p(100*old),math.log1p(100*new),float(u.norm()),float(v.norm()),float(u@v/(u.norm()*v.norm()+1e-12)),math.log1p(mom),float(t.linalg.matrix_rank(m.h(X[tr])))/32,k/14];return f+[float(i==act) for i in range(4)]
def utility(old,new):return new+3*old
def pilot():
 start=time.process_time();rows=[];ss={}
 for c in 'TPH':
  s=init(c,13001);ss[c]=s
  for k in range(2,14):
   cand=[]
   for a in range(4):
    m,o=restore(s);f=features(m,o,k,a);q=move(m,o,k,a,20);old,new=losses(m,k);rows.append((f,math.log1p(100*utility(old,new)),c,k,a));cand.append((utility(old,new),q))
   s=min(cand,key=lambda p:p[0])[1]
  t.save(s,R/f'pilot_{c}.pt')
 Z=t.tensor([r[0] for r in rows]);v=t.tensor([r[1] for r in rows]);mu=Z.mean(0);sd=Z.std(0).clamp(min=.05);t.manual_seed(13999);p=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1));o=t.optim.Adam(p.parameters(),lr=.015)
 for _ in range(300):o.zero_grad();loss=(p((Z-mu)/sd).flatten()-v).square().mean();loss.backward();o.step()
 t.save(dict(model=p.state_dict(),opt=o.state_dict(),mu=mu,sd=sd,rows=rows,init=ss),R/'supervisor.pt');json.dump(dict(cpu=time.process_time()-start,examples=len(rows),updates=len(rows)*20,fit_steps=300),open(R/'pilot.json','w'))
def predictor():
 d=t.load(R/'supervisor.pt',weights_only=True);m=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1));m.load_state_dict(d['model']);return lambda f:float(m((t.tensor(f)-d['mu'])/d['sd']).detach())
def proposals(s,k):
 out=[]
 for a in range(4):
  m,o=restore(s);f=features(m,o,k,a);st=time.process_time();q=move(m,o,k,a,20);old,new=losses(m,k);out.append(dict(a=a,state=q,old=old,new=new,score=utility(old,new),feature=f,cpu=time.process_time()-st,disp=float((vector(m)-vector(restore(s)[0])).norm())))
 return out
def run(c,arm):
 start=time.process_time();path=R/f'{c}_{arm}';path.mkdir(exist_ok=True);s=init(c,13013);t.save(s,path/'stage01.pt');logs=[];pred=predictor();proposed=0
 for k in range(2,14):
  for w in range(3 if arm!='replay240' else 12):
   if arm in ['conventional','fixed','replay60','replay240']:
    m,o=restore(s);a={'conventional':4,'fixed':5,'replay60':0,'replay240':0}[arm];s=move(m,o,k,a,20);old,new=losses(m,k);logs.append(dict(k=k,w=w,selected=a,old=old,new=new));proposed+=20
   else:
    ps=proposals(s,k);proposed+=80;old0,new0=losses(restore(s)[0],k);scores=[pred(p['feature']) for p in ps];best=min(range(4),key=lambda i:scores[i]);
    if arm=='programmed':best=min(range(4),key=lambda i:ps[i]['score'])
    if arm=='hybrid' and ps[best]['old']>max(.002,old0*1.2):best=min(range(4),key=lambda i:ps[i]['score'])
    if arm=='researcher':raise ValueError('use researcher interactive')
    if arm=='programmed' and k==2 and w==0:
     a=restore(s)[0];v=vector(a);d=ps[best]['disp'];g=t.Generator().manual_seed(13020);r=t.randn(v.shape,generator=g);r*=d/r.norm();i=0
     with t.no_grad():
      for p in a.parameters():p.add_(r[i:i+p.numel()].reshape_as(p));i+=p.numel()
     t.save(dict(model=a.state_dict(),disp=d,selected=ps[best]['state']),path/'sham.pt')
    s=ps[best]['state'];t.save([p['state'] for p in ps],path/f'proposals_{k}_{w}.pt');logs.append(dict(k=k,w=w,selected=best,pred=scores,candidates=[{a:b for a,b in p.items() if a!='state'} for p in ps]));
  t.save(s,path/f'stage{k:02}.pt')
 json.dump(dict(c=c,arm=arm,logs=logs,updates=proposed,cpu=time.process_time()-start),open(path/'log.json','w'))
def research(k,choices=None):
 for c in 'TPH':
  path=R/f'{c}_researcher';path.mkdir(exist_ok=True)
  if k==2:s=init(c,13013);t.save(s,path/'stage01.pt')
  else:s=t.load(path/f'stage{k-1:02}.pt',weights_only=True)
  if choices is None:
   st=time.process_time();ps=[]
   for a in range(4):
    m,o=restore(s);q=move(m,o,k,a,60);old,new=losses(m,k);ps.append(dict(a=a,state=q,old=old,new=new,disp=float((vector(m)-vector(restore(s)[0])).norm())))
   t.save(ps,path/f'proposals_{k}.pt');json.dump(dict(cpu=time.process_time()-st),open(path/f'cost{k}.json','w'));print(c,k,[(p['a'],round(p['old'],5),round(p['new'],5),round(p['disp'],3)) for p in ps],flush=True)
  else:
   ps=t.load(path/f'proposals_{k}.pt',weights_only=True);i=choices['TPH'.index(c)];t.save(ps[i]['state'],path/f'stage{k:02}.pt');json.dump(dict(selected=i,options=[{a:b for a,b in p.items() if a!='state'} for p in ps]),open(path/f'decision{k}.json','w'))
if __name__=='__main__':
 if sys.argv[1]=='pilot':pilot()
 elif sys.argv[1]=='run':run(sys.argv[2],sys.argv[3])
 elif sys.argv[1]=='research':research(int(sys.argv[2]),list(map(int,sys.argv[3:])) or None)
