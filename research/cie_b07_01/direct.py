from run import *
s=torch.load(P/'pointer_0075.pt',weights_only=False);m=LM();m.load_state_dict(s['model']);m.eval();r=random.Random(SEED+500);x=torch.cat([trainbatch(r) for _ in range(8)]);start=time.perf_counter()
with torch.no_grad():
 t=x[:,:-1];h0,_=m.blocks[0](m.e(t)+m.p(torch.arange(t.size(1))));h=m.blocks[1].n(h0);h=torch.cat([h,torch.ones_like(h[:,:,:1])],-1).double();qpos=torch.tensor([11,12]);qrole=(x[:,[8,10]]==2).double()*2-1;qs=torch.stack([qrole,torch.ones_like(qrole)],-1);ks=torch.zeros(len(x),14,2,dtype=torch.double);ks[:,:,1]=-1;ks[:,[3,6],1]=1;ks[:,[3,6],0]=(x[:,[1,4]]==2).double()*2-1
 def fit(a,b):
  a=a.reshape(-1,D+1);b=b.reshape(-1,2);return torch.linalg.solve(a.T@a+.1*torch.eye(D+1,dtype=a.dtype),a.T@b).T
 qfit=fit(h[:,qpos],qs);kfit=fit(h,ks);print('fit q mse',float((h[:,qpos]@qfit.T-qs).square().mean()),'k mse',float((h@kfit.T-ks).square().mean()));qkv=m.blocks[1].qkv;oldw=qkv.weight.clone();oldb=qkv.bias.clone();neww=oldw.clone();newb=oldb.clone();
 for head in range(4):
  for offset,f in [(0,qfit),(D,kfit)]:
   idx=offset+head*16;neww[idx:idx+16]=0;newb[idx:idx+16]=0;neww[idx:idx+2]=f[:,:D].float()*5;newb[idx:idx+2]=f[:,D].float()*5
 dw=neww-oldw;db=newb-oldb;g=torch.Generator().manual_seed(SEED+99);rw=torch.randn(dw[:2*D].shape,generator=g);rb=torch.randn(db[:2*D].shape,generator=g);rw*=dw.norm()/rw.norm();rb*=db.norm()/rb.norm();
 results={'q_fit_mse':float((h[:,qpos]@qfit.T-qs).square().mean()),'k_fit_mse':float((h@kfit.T-ks).square().mean()),'fit_input_tokens':len(x)*14,'fit_seconds':time.perf_counter()-start,'weight_edit_norm':float(dw.norm()),'bias_edit_norm':float(db.norm())}
 for arm in ['fitted','random']:
  m.load_state_dict(s['model']);qkv=m.blocks[1].qkv
  if arm=='fitted':qkv.weight.copy_(neww);qkv.bias.copy_(newb)
  else:qkv.weight[:2*D].add_(rw);qkv.bias[:2*D].add_(rb)
  e=eval_model(m,True,75);results[arm]=e;path=P/f'direct_{arm}_0075.pt';torch.save({**s,'model':m.state_dict(),'arm':'direct_'+arm},path);results[arm]['sha256']=digest(path);print(arm,{k:e[k]['exact'] for k in ['seen','unseen','reverse','syntax']},'tokens',e['unseen']['token'],'route',e['unseen']['attention_target_mass'],'ablate',e['unseen_ablation_exact'],'swap',e['unseen_swap_exact'],'examples',e['unseen']['examples'])
 (P/'direct_0075.json').write_text(json.dumps(results,indent=2))
