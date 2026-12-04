import run as r, torch, json, time
import torch.nn.functional as F
start=time.perf_counter(); out={}
for arm in ['margin','conventional','weighted']:
 m,o,rng=r.load(arm,75); rows=r.train_rows(rng); z,y,pos,foil=r.batch(rows); log,h,att=m(z); ix=torch.arange(len(rows));mask=foil>=0;first=log[ix,pos];corr=y[ix,pos]; c=F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=0);a=F.cross_entropy(first[mask],corr[mask]);d=F.softplus(1+first[ix[mask],foil[mask]]-first[ix[mask],corr[mask]]).mean();pars=list(m.parameters()); grads=[torch.cat([g.flatten() for g in torch.autograd.grad(loss,pars,retain_graph=True)]) for loss in [c,a,d]]
 cos=lambda a,b:float(F.cosine_similarity(a,b,dim=0)); norms=[float(g.norm()) for g in grads];
 # counterfactual role pair, centered query distance relative to identity changes
 rs=r.panels()['joint'];zz,yy,pp,ff=r.batch(rs)
 with torch.no_grad():
  ll,hh,aa=m(zz);q=hh[torch.arange(len(rs)),pp]; pairs=q.reshape(-1,2,q.shape[-1]);role=(pairs[:,0]-pairs[:,1]).norm(dim=1).mean();identity=(pairs[:,0]-pairs[:,0].roll(1,0)).norm(dim=1).mean();firstj=ll[torch.arange(len(rs)),pp];gold=yy[torch.arange(len(rs)),pp];goldrank=(firstj>firstj[torch.arange(len(rs)),gold,None]).sum(-1)+1; pred=firstj.argmax(-1);foilwins=(firstj[torch.arange(len(rs)),gold]>firstj[torch.arange(len(rs)),ff]).float().mean()
 out[arm]={'norm_ce_answer_margin':norms,'cos_ce_answer':cos(grads[0],grads[1]),'cos_ce_margin':cos(grads[0],grads[2]),'cos_answer_margin':cos(grads[1],grads[2]),'role_pair_distance':float(role),'different_scenario_distance':float(identity),'gold_rank_mean':float(goldrank.float().mean()),'gold_beats_foil':float(foilwins),'predicted_names':{r.vocab[int(i)]:int((pred==i).sum()) for i in pred.unique()}}
out['seconds']=time.perf_counter()-start
(r.P/'diagnostics-075.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
