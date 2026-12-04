from run import *
import tempfile, shutil, subprocess

def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b
results={}
with tempfile.TemporaryDirectory() as tmp:
 for f in ['run.py','pointer_0075.pt','control_0075.pt']:shutil.copy(P/f,tmp)
 subprocess.run([sys.executable,str(Path(tmp)/'run.py'),'75','100'],check=True,stdout=subprocess.DEVNULL)
 for arm in ['pointer','control']:
  a=torch.load(P/f'{arm}_0100.pt',weights_only=False);b=torch.load(Path(tmp)/f'{arm}_0100.pt',weights_only=False);results[arm]={'replay':{k:equal(a[k],b[k]) for k in ['model','optimizer','torch_rng','data_rng','python_rng','step']}}
  m=LM();m.load_state_dict(a['model']);m.eval();z=panel('unseen')[:,:12];all_preds=[];all_true=[]
  with torch.no_grad():
   for q,s in [(2,2),(2,3),(3,2),(3,3)]:
    t=z.clone();t[:,8]=q;t[:,10]=s;target=torch.stack([z[:,3] if q==2 else z[:,6],z[:,3] if s==2 else z[:,6],torch.ones(len(z),dtype=torch.long)],1)
    for _ in range(3):t=torch.cat([t,m(t,arm=='pointer')[0][:,-1].argmax(-1)[:,None]],1)
    all_preds.append(t[:,12:]);all_true.append(target)
  p=torch.stack(all_preds,1);y=torch.stack(all_true,1);results[arm].update({'query_counterfactual_exact':float((p==y).all(-1).float().mean()),'all_four_exact':float((p==y).all(-1).all(-1).float().mean()),'source_identity_token_fraction':float(((p[:,:,:2]==z[:,3,None,None])|(p[:,:,:2]==z[:,6,None,None])).float().mean()),'both_slots_equal_fraction':float((p[:,:,0]==p[:,:,1]).float().mean()),'first_query_flip_changes_output_fraction':float((p[:,0,0]!=p[:,2,0]).float().mean()),'second_query_flip_changes_output_fraction':float((p[:,0,1]!=p[:,1,1]).float().mean())})
(P/'verification.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
