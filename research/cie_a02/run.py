import torch, torch.nn as nn, torch.nn.functional as F, random, json, time, hashlib, sys, pathlib, math
from itertools import product
P=pathlib.Path(__file__).parent; torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
SEED=20261204; L=40; B=32
names='alice bob cara dan eva finn gina hugo iris jack kira liam'.split(); verbs='helped called thanked followed'.split(); concepts={'robin':'bird','salmon':'fish','oak':'tree','rose':'plant','hammer':'tool','violin':'instrument','copper':'metal','granite':'rock'}
def relation(a,b,v,s,q,r):
    x=f'{a} {v} {b} .' if not s else f'{b} was {v} by {a} .'
    x+=' '+(['who acted ?','who received the action ?'][r] if not q else ['name the actor .','name the recipient .'][r]); y=f'{[a,b][r]} is the '+['actor','recipient'][r]+' .'
    return (x,y,[b,a][r],(a,b,s,q,r))
def mathrow(a,b):return (f'what is {a} plus {b} ?',f'{a+b} is the sum .',None,None)
def defrow(a,q):return ((f'what is a {a} ?' if q else f'define {a} .'),f'{a} is a {concepts[a]} .',None,None)
allrel=[relation(a,b,v,s,q,r) for a,b,v,s,q,r in product(names,names,verbs,range(2),range(2),range(2)) if a!=b]
def flags(row):
    a,b,s,q,r=row[3]; return ((names.index(b)-names.index(a))%12 in (1,5),bool(s and q))
pools={k:[x for x in allrel if flags(x)==f] for k,f in [('support',(False,False)),('pair',(True,False)),('syntax',(False,True)),('joint',(True,True))]}
maths=[mathrow(a,b) for a,b in product(range(10),repeat=2)]; defs=[defrow(a,q) for a,q in product(concepts,range(2))]
vocab=['<pad>','<bos>','<sep>','<eos>']+sorted(set(' '.join(x[0]+' '+x[1] for x in allrel+maths+defs).split())); stoi={x:i for i,x in enumerate(vocab)}
def encode(row):
    x,y,foil,_=row; ids=[1]+[stoi[t] for t in x.split()]+[2]+[stoi[t] for t in y.split()]+[3]; idx=ids.index(2); return ids,idx,stoi[foil] if foil else -1
class Block(nn.Module):
    def __init__(self,d=72):
        super().__init__();self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.ff=nn.Sequential(nn.Linear(d,144),nn.GELU(),nn.Linear(144,d))
    def forward(self,x):
        b,t,d=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,4,18).permute(2,0,3,1,4);a=(q@k.transpose(-1,-2))/math.sqrt(18);a=a.masked_fill(torch.ones(t,t,dtype=torch.bool).triu(1),float('-inf')).softmax(-1);x=x+self.out((a@v).transpose(1,2).reshape(b,t,d));return x+self.ff(self.n2(x)),a
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(len(vocab),72);self.pos=nn.Embedding(L,72);self.blocks=nn.ModuleList([Block(),Block()]);self.norm=nn.LayerNorm(72)
        for p in self.parameters():
            if p.ndim>1:nn.init.normal_(p,std=.02)
    def forward(self,x):
        h=self.emb(x)+self.pos(torch.arange(x.shape[1]));atts=[]
        for block in self.blocks:h,a=block(h);atts.append(a)
        h=self.norm(h);return h@self.emb.weight.T,h,atts

def batch(rows):
    enc=[encode(r) for r in rows];maxl=max(len(x[0]) for x in enc);z=torch.tensor([i+[0]*(maxl-len(i)) for i,_,_ in enc]);return z[:,:-1],z[:,1:],torch.tensor([p for _,p,_ in enc]),torch.tensor([f for _,_,f in enc])
def train_rows(rng):
    rows=[rng.choice(pools['support']) for _ in range(24)]+[rng.choice(maths) for _ in range(4)]+[rng.choice(defs) for _ in range(4)];rng.shuffle(rows);return rows

def panels():
    rng=random.Random(817); out={}
    for k,p in pools.items():
        # sample 48 scenarios; include paired questions (same roles except target)
        rs=rng.sample([r for r in p if r[3][-1]==0],48);out[k]=sum(([r,relation(r[3][0],r[3][1],next(v for v in verbs if v in r[0].split()),r[3][2],r[3][3],1)] for r in rs),[])
    out['math']=rng.sample(maths,48);out['dictionary']=defs;return out

def digest(m,o,rng,step):
    h=hashlib.sha256()
    def add(v):
        if torch.is_tensor(v):h.update(v.detach().contiguous().numpy().tobytes())
        elif isinstance(v,dict):
            for k,x in v.items():h.update(str(k).encode());add(x)
        elif isinstance(v,(list,tuple)):
            for x in v:add(x)
        else:h.update(repr(v).encode())
    add(m.state_dict());add(o.state_dict());add(rng.getstate());add(torch.get_rng_state());add(step);return h.hexdigest()
def save(m,o,rng,step,arm):
    f=P/f'{arm}-{step:03}.pt';assert not f.exists(); d=digest(m,o,rng,step);torch.save(dict(model=m.state_dict(),optim=o.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),step=step,digest=d,vocab=vocab,arm=arm),f);return d

def load(arm,step):
    ck=torch.load(P/f'{arm}-{step:03}.pt',weights_only=False);m=Model();o=torch.optim.AdamW(m.parameters(),lr=.002);m.load_state_dict(ck['model']);o.load_state_dict(ck['optim']);rng=random.Random();rng.setstate(ck['rng']);torch.set_rng_state(ck['torch_rng']);assert digest(m,o,rng,step)==ck['digest'];return m,o,rng
@torch.no_grad()
def evaluate(m):
    out={};m.eval()
    for k,rows in panels().items():
        z,y,pos,foil=batch(rows);log,h,att=m(z);ix=torch.arange(len(rows));first=log[ix,pos];correct=y[ix,pos];acc=first.argmax(-1)==correct
        states=h[ix,pos];sv=torch.linalg.svdvals(states-states.mean(0));p=sv.square()/sv.square().sum();rank=float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum())); rec=dict(n=len(rows),first=float(acc.float().mean()),ce=float(F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=0)),rank=rank)
        if k in pools:
            rec['pair_joint']=float(acc.reshape(-1,2).all(-1).float().mean());rec['margin']=float((first[ix,correct]-first[ix,foil]).mean()); weights=[]
            for j,row in enumerate(rows):
                ids,_,_=encode(row); cp=ids.index(int(correct[j]));fp=ids.index(int(foil[j]));weights.append([float(att[-1][j,:,pos[j],cp].mean()),float(att[-1][j,:,pos[j],fp].mean())])
            rec['attention_correct_foil']=torch.tensor(weights).mean(0).tolist()
        # batch by prompt length, genuinely autoregressive, no answer tokens from target
        outputs=[None]*len(rows)
        for length in sorted(set((pos+1).tolist())):
            inds=[j for j in range(len(rows)) if int(pos[j])+1==length]; seq=z[inds,:length]; gen=[]
            for _ in range(8):
                nxt=m(seq)[0][:,-1].argmax(-1);gen.append(nxt);seq=torch.cat([seq,nxt[:,None]],1)
            for j,toks in zip(inds,torch.stack(gen,1).tolist()):
                if 3 in toks:toks=toks[:toks.index(3)]
                outputs[j]=' '.join(vocab[t] for t in toks)
        rec['exact']=sum(o==r[1] for o,r in zip(outputs,rows))/len(rows);rec['samples']=[{'prompt':r[0],'expected':r[1],'generated':o} for r,o in zip(rows[:4],outputs[:4])];out[k]=rec
    return out

def main():
    mode=sys.argv[1]; arms=['margin','conventional','weighted'];start=time.perf_counter()
    if mode=='init':
        torch.manual_seed(SEED);m=Model();o=torch.optim.AdamW(m.parameters(),lr=.002);rng=random.Random(SEED+1)
        for arm in arms:save(m,o,rng,0,arm)
        res={'parameters':sum(p.numel() for p in m.parameters()),'vocab':len(vocab),'pool_counts':{k:len(v) for k,v in pools.items()},'initial':evaluate(m)};res['seconds']=time.perf_counter()-start;(P/'audit-000.json').write_text(json.dumps(res,indent=2));print(json.dumps(res));return
    old=int(mode);new=old+25;results={}
    for arm in arms:
        m,o,rng=load(arm,old);before=torch.cat([p.detach().flatten() for p in m.parameters()]);m.train();tokens=0;train_time=time.perf_counter(); losses=[];batch_hash=hashlib.sha256();gradient={}
        for _ in range(25):
            rows=train_rows(rng);batch_hash.update(repr(rows).encode());z,y,pos,foil=batch(rows);tokens+=int((y!=0).sum());log,_,_=m(z);base=F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=0);ix=torch.arange(B);mask=foil>=0;first=log[ix,pos];corr=y[ix,pos];extra=F.softplus(1+first[ix[mask],foil[mask]]-first[ix[mask],corr[mask]]).mean() if arm=='margin' else F.cross_entropy(first[mask],corr[mask]);loss=base+(.5*extra if arm!='conventional' else 0);o.zero_grad();loss.backward();gradient={n:float(p.grad.norm()) for n,p in m.named_parameters()};o.step();losses.append(float(base.detach()))
        train_seconds=time.perf_counter()-train_time;digest0=save(m,o,rng,new,arm);m2,o2,rng2=load(arm,new);assert digest(m2,o2,rng2,new)==digest0
        after=torch.cat([p.detach().flatten() for p in m.parameters()]);moment=[x['exp_avg'].flatten() for x in o.state.values()];second=[x['exp_avg_sq'].flatten() for x in o.state.values()];audit_start=time.perf_counter();ev=evaluate(m); audit_seconds=time.perf_counter()-audit_start
        results[arm]=dict(tokens=tokens,role_annotations=600 if arm=='margin' else 0,batch_sha=batch_hash.hexdigest(),train_seconds=train_seconds,audit_seconds=audit_seconds,base_loss_first=losses[0],base_loss_last=losses[-1],displacement=float((after-before).norm()),gradient_norms=gradient,moment_norm=float(torch.cat(moment).norm()),second_moment_norm=float(torch.cat(second).norm()),checkpoint_digest=digest0,checkpoint_bytes=(P/f'{arm}-{new:03}.pt').stat().st_size,panels=ev)
    (P/f'audit-{new:03}.json').write_text(json.dumps(results,indent=2));print(json.dumps(results))
if __name__=='__main__': main()
