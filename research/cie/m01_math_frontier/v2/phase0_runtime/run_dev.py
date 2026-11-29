import pathlib,random,time,json,hashlib,torch,numpy as np
from mathematics_dataset import generate as g
from absl import flags
flags.FLAGS(['run']);g.init_modules(True)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
s=pathlib.Path('smoke_train.py').read_text();exec(s[s.index('class Model'):s.index('m=Model()')])
p=pathlib.Path('phase0'); random.seed(9101);np.random.seed(9101)
seen={q for q,a in json.loads(pathlib.Path('smoke_rows.json').read_text())}
def generate(regimes,n,path):
 if path.exists():
  rows=json.loads(path.read_text());seen.update(r[1] for r in rows);return rows
 rows=[]
 for regime in regimes:
  for name,fn in g.filtered_modules[regime].items():
   count=0
   while count<n:
    v,_=g.sample_from_module(fn);q,a=str(v.question),str(v.answer)
    if q in seen or not q.isascii() or not a.isascii() or len(q)>160 or len(a)>30:continue
    seen.add(q);rows.append((name,q,a));count+=1
 random.shuffle(rows);path.write_text(json.dumps(rows));print(path,len(rows),hashlib.sha256(path.read_bytes()).hexdigest(),flush=True);return rows
def batch(rows):
 z=[[128]+list(q.encode())+[129]+list(a.encode())+[130] for _,q,a in rows];n=max(map(len,z));x=torch.zeros(len(z),n-1,dtype=torch.long);y=torch.full_like(x,-100)
 for j,((_,q,a),v) in enumerate(zip(rows,z)):
  x[j,:len(v)-1]=torch.tensor(v[:-1]);y[j,len(q)+1:len(v)-1]=torch.tensor(v[len(q)+2:])
 return x,y
# Development-only diagnostic; no final exam generation.
dev=generate(['interpolate'],200,p/'dev.json');train=generate(['train-easy','train-medium','train-hard'],400,p/'diagnostic_train.json')
torch.manual_seed(500);m=Model();torch.nn.init.normal_(m.emb.weight,std=.02);o=torch.optim.AdamW(m.parameters(),lr=.001)
steps=len(train)//128;sched=torch.optim.lr_scheduler.LambdaLR(o,lambda i:min((i+1)/10,1)*(.5+.5*np.cos(np.pi*min(i,steps)/steps)))
t=time.monotonic()
for i in range(steps):
 x,y=batch(train[i*128:(i+1)*128]);o.zero_grad();loss=torch.nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);o.step();sched.step()
 if i%100==0 or i==steps-1:
  print('update',i+1,'loss',loss.item(),'seconds',time.monotonic()-t,flush=True);torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cursor=(i+1)*128),p/'diagnostic.pt')
