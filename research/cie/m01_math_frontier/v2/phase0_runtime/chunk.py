import pathlib,random,time,json,hashlib,torch,numpy as np,os
from mathematics_dataset import generate as g
from absl import flags
flags.FLAGS(['run']);g.init_modules(True)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
s=pathlib.Path('smoke_train.py').read_text();exec(s[s.index('class Model'):s.index('m=Model()')])
p=pathlib.Path('phase0'); dev=json.loads((p/'dev.json').read_text());seen={r[1] for r in dev};seen.update(q for q,a in json.loads(pathlib.Path('smoke_rows.json').read_text()))
# Generate independent balanced shards, persist each module immediately.
d=p/'pool';d.mkdir(exist_ok=True)
for j,(reg,name,fn) in enumerate((r,n,f) for r in ['train-easy','train-medium','train-hard'] for n,f in g.filtered_modules[r].items()):
 path=d/f'{j:03}.json'
 if path.exists():seen.update(r[1] for r in json.loads(path.read_text()));continue
 random.seed(81000+j);np.random.seed(81000+j);rows=[]
 while len(rows)<400:
  v,_=g.sample_from_module(fn);q,a=str(v.question),str(v.answer)
  if q in seen or not q.isascii() or not a.isascii() or len(q)>160 or len(a)>30:continue
  seen.add(q);rows.append((name,q,a))
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows));tmp.replace(path);print('shard',j,flush=True)
