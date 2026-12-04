import run as r,pointer as p,torch,json,time
start=time.perf_counter(); m,o,rng=p.load('pointer',150);state=r.digest(m,o,rng,150);rows=r.panels()['joint'];z,y,pos,foil=r.batch(rows);ix=torch.arange(len(rows));gold=y[ix,pos]
@torch.no_grad()
def stats():
 l=m(z)[0];first=l[ix,pos].argmax(-1);ev=r.evaluate(m);return {'joint':{k:v for k,v in ev['joint'].items() if k!='samples'},'candidate_membership':float(((first==gold)|(first==foil)).float().mean()),'same_answer_pair':float((first[::2]==first[1::2]).float().mean()),'role_joint_count':int((first==gold).reshape(-1,2).all(-1).sum()),'other_panels_exact':{k:v['exact'] for k,v in ev.items()},'samples':ev['joint']['samples'][:4]}
with torch.no_grad():
 g=m.g.clone();log=m(z)[0].clone();intact=stats();m.g.zero_();ablated=stats();m.g.copy_(g);assert torch.equal(m(z)[0],log);assert r.digest(m,o,rng,150)==state
res={'intact':intact,'ablated':ablated,'restored':True,'seconds':time.perf_counter()-start};(r.P/'causal-150.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
