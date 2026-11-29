"""Prospectively registered Universal-02 nonlinear matched-shell pilot."""
import os, sys, time, copy, json, csv, pathlib, pickle
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, torch
from torch import nn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
ROOT=pathlib.Path(__file__).resolve().parent; OUT=ROOT/'results'; STATE=ROOT/'states'
OUT.mkdir(exist_ok=True); STATE.mkdir(exist_ok=True)
ACTIONS=['new','replay','ls','transport','abstain']; TYPES=['T','P','H']; ARCH=['tanh','sin']; N=12
ARMS=['conventional','fixed','researcher','programmed','trained','hybrid']
class Net(nn.Module):
 def __init__(self,w,b,c,a):
  super().__init__(); self.w=nn.Parameter(w.clone()); self.b=nn.Parameter(b.clone()); self.c=nn.Parameter(c.clone()); self.a=a
 def hidden(self,x): return (torch.tanh if self.a=='tanh' else torch.sin)(x@self.w.T+self.b)
 def design(self,x):return torch.cat([self.hidden(x),torch.ones(len(x),1)],1)
 def forward(self,x):return self.design(x)@self.c.T
 def clone(self):return copy.deepcopy(self)
def rng(seed):return torch.Generator().manual_seed(seed)
def world(seed,a,typ):
 g=rng(seed); w=torch.randn(N,2,generator=g)*1.2;b=torch.randn(N,generator=g)*.6;c=torch.randn(3,N+1,generator=g)*.15;c[0,4:N]=0;c[1,8:N]=0
 teacher=Net(w,b,c,a)
 def split(n):
  x=torch.rand(n,2,generator=g)*2-1;return x,teacher(x).detach()
 data=split(32),split(24),split(128),split(128); tr=data[0]
 w0=torch.randn(N,2,generator=g);b0=torch.randn(N,generator=g)*.5;c0=torch.zeros_like(c)
 if typ=='P':w0=w.clone();b0=b.clone();c0[0]=c[0]
 if typ=='H':w0[:6]=w[:6];b0[:6]=b[:6]
 m=Net(w0,b0,c0,a);t=time.process_time(); opt=None
 if typ!='P':
  opt=torch.optim.Adam(m.parameters(),lr=.025)
  for _ in range(400):
   opt.zero_grad();(m(tr[0])[:,0]-tr[1][:,0]).square().mean().backward()
   if typ=='H':m.w.grad[:6]=0;m.b.grad[:6]=0
   opt.step()
 return m,teacher,data,dict(steps=400 if opt else 0,cpu=time.process_time()-t,optimizer=None if opt is None else opt.state_dict())
def rms(m,data,k):
 with torch.no_grad():return ((m(data[0])[:,:k]-data[1][:,:k]).square().mean(0).sqrt()).tolist()
def score(e):return -float(np.mean(np.array(e)**2))
def flat(m):return torch.cat([p.detach().flatten() for p in m.parameters()])
def setflat(m,z):
 with torch.no_grad():
  i=0
  for p in m.parameters():n=p.numel();p.copy_(z[i:i+n].reshape_as(p));i+=n

def fit(m,tr,ids):
 with torch.no_grad():m.c[ids]=torch.linalg.lstsq(m.design(tr[0]),tr[1][:,ids],driver='gelsd').solution.T

def propose(m,tr,k,act):
 n=m.clone();start=time.process_time();opt=None;steps=ls=0
 if act in ['new','replay','transport']:
  opt=torch.optim.Adam(n.parameters(),lr=.02)
  for _ in range(20):
   opt.zero_grad();ids=[k] if act=='new' else list(range(k+1));(n(tr[0])[:,ids]-tr[1][:,ids]).square().mean().backward();opt.step()
  steps=20
 if act=='ls':fit(n,tr,[k]);ls=1
 if act=='transport':fit(n,tr,list(range(k+1)));ls=1
 return n,dict(steps=steps,ls=ls,cpu=time.process_time()-start,optimizer=None if opt is None else opt.state_dict())

def feature(m,n,tr,cal,k,act):
 old=rms(m,cal,k+1);train=rms(n,tr,k+1);pre=rms(m,tr,k+1)
 with torch.no_grad():
  h=n.hidden(cal[0])-m.hidden(cal[0]);d=(n(cal[0])-m(cal[0]))[:,:k+1]
  f=[k,score(old),score(pre),score(train),float(h.square().mean().sqrt()),float(d.square().mean().sqrt()),float(torch.linalg.vector_norm(flat(n)-flat(m))),float(torch.linalg.cond(n.design(tr[0]))),float(np.mean(train[:k])),train[k]]
 return [*f[:7],np.log1p(f[7]),*f[8:],*[float(act==a) for a in ACTIONS]]

def candidates(m,tr,cal,k,acts=ACTIONS):
 rows=[]
 for act in acts:
  n,info=propose(m,tr,k,act);t=time.process_time();f=feature(m,n,tr,cal,k,act);ce=rms(n,cal,k+1);info['obs_cpu']=time.process_time()-t;rows.append((act,n,info,f,ce))
 return rows

def devfit():
 X=[];Y=[];R=[];start=time.process_time();steps=ls=0
 for typ in TYPES:
  for j in range(8):
   m,_,data,init=world(1000+j,'tanh',typ);tr,cal,val,_=data;steps+=init['steps']
   for k in [1,2]:
    rows=candidates(m,tr,cal,k)
    for a,n,info,f,ce in rows:
     target=score(rms(n,val,k+1));X.append(f);Y.append(target);R.append(target-score(ce));steps+=info['steps'];ls+=info['ls']
    m=max(rows,key=lambda r:score(r[4]))[1]
 model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(16,),random_state=123,max_iter=1000,solver='lbfgs',alpha=.05));model.fit(X,Y)
 residual=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(16,),random_state=456,max_iter=1000,solver='lbfgs',alpha=.05));residual.fit(X,R)
 with open(STATE/'supervisors.pkl','wb') as f:pickle.dump((model,residual),f)
 np.savez_compressed(OUT/'supervisor_training.npz',X=X,Y=Y,R=R)
 json.dump(dict(rows=len(X),steps=steps,ls=ls,cpu=time.process_time()-start),open(OUT/'supervisor_cost.json','w'))
 return model,residual

def recurrence(m,teacher,k,seed):
 x=torch.rand(32,2,generator=rng(seed))*2-1;y=x.clone();maxerr=0.;correct=0;per=torch.ones(len(x),dtype=torch.bool)
 with torch.no_grad():
  for t in range(32):
   j=t%(k+1);a=m(x)[:,j];b=teacher(y)[:,j];err=(a-b).abs();per&=err<=.08;correct+=int((err<=.08).sum());maxerr=max(maxerr,float(err.max()));x=torch.stack([x[:,1],torch.tanh(a)],1);y=torch.stack([y[:,1],torch.tanh(b)],1)
 return correct,int(per.sum()),maxerr

def write_csv(path,rs):
 with open(path,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def save_candidates(rows,path):
 torch.save([dict(action=a,model=n.state_dict(),info=i,features=f,cal_errors=e) for a,n,i,f,e in rows],path)
def load_candidates(m,path):
 out=[]
 for p in torch.load(path,weights_only=False):
  n=m.clone();n.load_state_dict(p['model']);out.append((p['action'],n,p['info'],p['features'],p['cal_errors']))
 return out

def stage_row(a,typ,seed,arm,k,chosen,rows,m,teacher,data,selcpu,prior_transition):
 tr,cal,held,future=data;act,n,info,f,ce=chosen;t=time.process_time();e=rms(n,held,k+1);olde=rms(m,held,k+1);rec=recurrence(n,teacher,k,seed+999);vercpu=time.process_time()-t
 transition=prior_transition or bool(typ!='T' and info['steps']);history='gradient_transition' if transition else 'no_gradient_to_date'
 state={'model':n.state_dict(),'optimizer':info['optimizer'],'action':act,'construction':typ,'transition':history,'arch':a,'seed':seed,'stage':k}
 torch.save(state,STATE/f'{a}_{typ}_{seed}_{arm}_{k}.pt')
 return dict(arch=a,type=typ,seed=seed,arm=arm,stage=k,action=act,transition=history,new=e[k],oldmax=max(e[:k]),joint=int(max(e)<=.08),newok=int(e[k]<=.08),oldok=int(max(e[:k])<=.08),gain=score(e)-score(olde),rec_nodes=rec[0],rec_traces=rec[1],rec_max=rec[2],proposals=len(rows),steps=sum(r[2]['steps'] for r in rows),ls=sum(r[2]['ls'] for r in rows),intervention_cpu=sum(r[2]['cpu'] for r in rows),observation_cpu=sum(r[2]['obs_cpu'] for r in rows),selection_cpu=selcpu,verification_cpu=vercpu,exam_errors=e,cal_errors=ce)

def parents():
 for a in ARCH:
  for typ in TYPES:
   for j in range(6):yield a,typ,2000+j

def prepare(k):
 rows_out=[];initrows=[]
 for a,typ,seed in parents():
  m,teacher,data,init=world(seed,a,typ);tr,cal,_,_=data
  if k==1:torch.save({'model':m.state_dict(),'optimizer':init['optimizer'],'arch':a,'type':typ,'seed':seed},STATE/f'parent_{a}_{typ}_{seed}.pt');initrows.append(dict(arch=a,type=typ,seed=seed,steps=init['steps'],cpu=init['cpu']))
  else:
   prev=json.load(open(OUT/'researcher_choices_1.json'))[f'{a}_{typ}_{seed}'];payload=torch.load(STATE/f'preview_{a}_{typ}_{seed}_1.pt',weights_only=False);m.load_state_dict(next(p['model'] for p in payload if p['action']==prev))
  rows=candidates(m,tr,cal,k);save_candidates(rows,STATE/f'preview_{a}_{typ}_{seed}_{k}.pt');rows_out.append(dict(arch=a,type=typ,seed=seed,stage=k,**{r[0]:r[4] for r in rows}))
 json.dump(rows_out,open(OUT/f'researcher_preview_{k}.json','w'),indent=1)
 if k==1:write_csv(OUT/'initial_cost.csv',initrows)
 for r in rows_out:print(r['arch'],r['type'],r['seed'],*[f'{a}:{"/".join(f"{x:.3f}" for x in r[a])}' for a in ACTIONS])

def run():
 model,residual=devfit();out=[];previews=[];initrows=[]
 for a,typ,seed in parents():
  m0,teacher,data,init=world(seed,a,typ);tr,cal,held,future=data
  initrows.append(dict(arch=a,type=typ,seed=seed,incumbent=rms(m0,held,1)[0],steps=init['steps'],cpu=init['cpu']))
  for arm in ARMS:
   m=m0.clone();transition=False
   for k in [1,2]:
    acts=['new'] if arm=='conventional' else ['ls'] if arm=='fixed' else ACTIONS
    if arm=='researcher':rows=load_candidates(m,STATE/f'preview_{a}_{typ}_{seed}_{k}.pt')
    else:rows=candidates(m,tr,cal,k,acts);save_candidates(rows,STATE/f'proposals_{a}_{typ}_{seed}_{arm}_{k}.pt')
    t=time.process_time()
    if arm in ['conventional','fixed']:idx=0
    elif arm=='researcher':idx=ACTIONS.index(json.load(open(OUT/f'researcher_choices_{k}.json'))[f'{a}_{typ}_{seed}'])
    elif arm=='programmed':idx=int(np.argmax([score(r[4]) for r in rows]))
    elif arm=='trained':idx=int(np.argmax(model.predict([r[3] for r in rows])))
    else:idx=int(np.argmax([score(r[4]) for r in rows]+residual.predict([r[3] for r in rows])))
    selcpu=time.process_time()-t
    for ii,r in enumerate(rows):previews.append(dict(arch=a,type=typ,seed=seed,arm=arm,stage=k,action=r[0],cal_score=score(r[4]),cal_errors=r[4],features=r[3],selected=int(ii==idx),steps=r[2]['steps'],ls=r[2]['ls'],intervention_cpu=r[2]['cpu'],observation_cpu=r[2]['obs_cpu']))
    out.append(stage_row(a,typ,seed,arm,k,rows[idx],rows,m,teacher,data,selcpu,transition));transition|=bool(typ!='T' and rows[idx][2]['steps']);m=rows[idx][1]
 write_csv(OUT/'matrix.csv',out);write_csv(OUT/'previews.csv',previews);write_csv(OUT/'initial.csv',initrows)

if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare(int(sys.argv[2]))
 else:run()
