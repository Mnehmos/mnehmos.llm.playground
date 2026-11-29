"""Functional-displacement matching on new native nonlinear pilot models."""
from pilot import *
from scipy.stats import spearmanr
from scipy.optimize import brentq
METRICS={'parameter':.01,'output':.04,'hidden':.02,'dependency':.04}

def maps(m,x):
 with torch.no_grad():
  z=x@m.w.T+m.b;h=m.hidden(x);p=1-h*h if m.a=='tanh' else torch.cos(z)
  y=m(x)[:,:2];jac=torch.einsum('oi,ni,ij->noj',m.c[:2,:-1],p,m.w)
 return h,y,jac

def norm(a):return float(a.square().mean().sqrt())
def derivative(m,n,x,labels):
 with torch.no_grad():
  dw=n.w-m.w;db=n.b-m.b;dc=n.c[:2]-m.c[:2];z=x@m.w.T+m.b;h=m.hidden(x);dz=x@dw.T+db
  phi1=1-h*h if m.a=='tanh' else torch.cos(z);phi2=-2*h*phi1 if m.a=='tanh' else -h
  h1=phi1*dz;h2=phi2*dz.square();y=m(x)[:,:2];yd=h1@m.c[:2,:-1].T+m.design(x)@dc.T;ydd=h2@m.c[:2,:-1].T+2*h1@dc[:,:-1].T
  er=y-labels[:,:2];d1=-2*(er*yd).mean();d2=-2*(yd.square()+er*ydd).mean()
 return float(d1),float(d2)

def run_world(a,typ,seed,dev):
 m,teacher,data,init=world(seed,a,typ);tr,cal,exam,_=data
 if not dev:
  stored=torch.load(STATE/f'parent_{a}_{typ}_{seed}.pt',weights_only=False)['model']
  assert all(torch.equal(v,stored[k]) for k,v in m.state_dict().items())
 x=cal[0];bh,by,bj=maps(m,x);base=flat(m);basec=score(rms(m,cal,2));basee=score(rms(m,exam,2));rows=[]
 for act in ACTIONS[:-1]:
  if dev:n,info=propose(m,tr,1,act)
  else:
   r=next(r for r in load_candidates(m,STATE/f'preview_{a}_{typ}_{seed}_1.pt') if r[0]==act);n,info=r[1],r[2]
  t0=time.process_time();d1,d2=derivative(m,n,x,cal[1]);derivcpu=time.process_time()-t0;delta=flat(n)-base;temp=m.clone();cache={};calls=0
  def measure(t):
   nonlocal calls
   if t not in cache:
    setflat(temp,base+t*delta);h,y,j=maps(temp,x);cache[t]=[norm(t*delta),norm(y-by),norm(h-bh),norm(j-bj)];calls+=1
   return cache[t]
  for idx,(metric,target) in enumerate(METRICS.items()):
   t0=time.process_time();before=calls;grid=np.linspace(0,1,9);vals=[measure(float(t))[idx] for t in grid];bracket=next(((float(grid[i-1]),float(grid[i])) for i in range(1,len(grid)) if vals[i]>=target and vals[i-1]<target),None)
   if bracket is None:
    row=dict(arch=a,type=typ,seed=seed,dev=int(dev),action=act,metric=metric,target=target,matched=0,scale=None,parameter=None,output=None,hidden=None,dependency=None,p1=None,p2=None,cal=None,exam=None,old_exam=None,new_exam=None,benefit=None,match_cpu=time.process_time()-t0,match_calls=calls-before,derivative_cpu=derivcpu/4,proposal_cpu=info['cpu']/4,rollout_cpu=0)
   else:
    t=brentq(lambda q:measure(float(q))[idx]-target,*bracket,xtol=1e-7);mm=measure(float(t));match_cpu=time.process_time()-t0;setflat(temp,base+t*delta);tt=time.process_time();ce=score(rms(temp,cal,2))-basec;roll=time.process_time()-tt;ee=rms(temp,exam,2);ex=score(ee)-basee
    row=dict(arch=a,type=typ,seed=seed,dev=int(dev),action=act,metric=metric,target=target,matched=int(abs(mm[idx]-target)<=.2*target),scale=t,parameter=mm[0],output=mm[1],hidden=mm[2],dependency=mm[3],p1=t*d1,p2=t*d1+.5*t*t*d2,cal=ce,exam=ex,old_exam=ee[0],new_exam=ee[1],benefit=int(ex>0),match_cpu=match_cpu,match_calls=calls-before,derivative_cpu=derivcpu/4,proposal_cpu=info['cpu']/4,rollout_cpu=roll)
   rows.append(row)
 return rows

def features(r):return [r['scale'],r['parameter'],r['output'],r['hidden'],r['dependency'],r['p1'],r['p2'],*[float(r['action']==x) for x in ACTIONS[:-1]],*[float(r['metric']==x) for x in METRICS]]

def main():
 dev=[r for typ in TYPES for seed in range(1000,1008) for r in run_world('tanh',typ,seed,True)];test=[r for a,t,s in parents() for r in run_world(a,t,s,False)];d=[r for r in dev if r['matched']];X=[features(r) for r in d];t=time.process_time();model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(16,),solver='lbfgs',random_state=789,alpha=.02,max_iter=1000));model.fit(X,[r['exam'] for r in d]);res=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(16,),solver='lbfgs',random_state=790,alpha=.02,max_iter=1000));res.fit(X,[r['exam']-r['cal'] for r in d]);fitcpu=time.process_time()-t
 with open(STATE/'match_supervisors.pkl','wb') as f:pickle.dump((model,res),f)
 for r in test:
  r['trained']=r['hybrid']=r['neural_cpu']=None
  if r['matched']:
   t=time.process_time();r['trained']=float(model.predict([features(r)])[0]);r['hybrid']=float(r['cal']+res.predict([features(r)])[0]);r['neural_cpu']=time.process_time()-t
 write_csv(OUT/'match_dev.csv',dev);write_csv(OUT/'match_test.csv',test);json.dump({'fit_cpu':fitcpu,'dev_worlds':24,'dev_matched':len(d)},open(OUT/'match_cost.json','w'))
 results=[]
 for a,typ,s in parents():
  for met in METRICS:
   rr=[r for r in test if r['arch']==a and r['type']==typ and r['seed']==s and r['metric']==met and r['matched']]
   if not rr:continue
   for pred in ['p1','p2','cal','trained','hybrid']:
    est=[0]+[r[pred] for r in rr];actual=[0]+[r['exam'] for r in rr];choice=int(np.argmax(est));rh=spearmanr(est,actual).statistic if len(set(est))>1 and len(set(actual))>1 else 0
    results.append(dict(arch=a,type=typ,seed=s,metric=met,predictor=pred,eligible=len(rr),rho=rh,regret=max(actual)-actual[choice],gain=actual[choice],beneficial=int(actual[choice]>0),oracle=max(actual)))
 write_csv(OUT/'match_summary.csv',results)
if __name__=='__main__':main()
