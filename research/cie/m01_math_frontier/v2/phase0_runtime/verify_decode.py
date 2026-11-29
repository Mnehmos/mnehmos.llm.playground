from resumable import *
@torch.inference_mode()
def check(name):
 c=torch.load(P/(name+'.pt'),weights_only=False);cfg=c['config'];m=Model(cfg['width'],cfg['depth'],cfg['shared']);m.load_state_dict(c['model']);m.eval();rows=json.loads((P/'dev.json').read_text());rows=random.Random(19081).sample(rows,128)
 x,y=batch(rows);teacher=((m(x).argmax(-1)==y)|(y==-100)).all(1).tolist();seq=[[128]+list(q.encode())+[129] for _,q,a in rows];answers=[[] for _ in rows];active=list(range(len(rows)));eos=[False]*len(rows)
 for _ in range(32):
  if not active:break
  z=torch.zeros(len(active),max(len(seq[i]) for i in active),dtype=torch.long);last=[]
  for j,i in enumerate(active):z[j,:len(seq[i])]=torch.tensor(seq[i]);last.append(len(seq[i])-1)
  pred=m(z)[torch.arange(len(active)),last].argmax(-1).tolist();new=[]
  for i,t in zip(active,pred):
   if t==130:eos[i]=True;continue
   answers[i].append(t);seq[i].append(t);new.append(i)
  active=new
 greedy=[done and ans==list(a.encode()) for done,ans,(_,q,a) in zip(eos,answers,rows)];assert teacher==greedy,(name,sum(teacher),sum(greedy));print(name,'PASS explicit 32-token greedy vs teacher-prefix exact match',len(rows),'correct',sum(greedy),flush=True)
for n in ['diagnostic','diagnostic-deep']:check(n)
