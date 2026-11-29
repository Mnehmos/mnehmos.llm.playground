"""Pre-registration throughput qualification only; no final exam access."""
import argparse, json, time, resource
from resumable import *
class Ladder(Model):
 def __init__(self,d,depth,shared,digit=False):
  super().__init__(d,depth,shared); self.digit=nn.Embedding(161,d) if digit else None
  if digit:nn.init.normal_(self.digit.weight,std=.02)
 def forward(self,x):
  h=self.emb(x)
  if self.digit is not None:
   is_digit=(x>=48)&(x<=57);pos=torch.arange(x.shape[1])[None,:].expand_as(x);prev=torch.where(is_digit,torch.full_like(pos,-1),pos).cummax(1).values;idx=torch.where(is_digit,pos-prev,0);h=h+self.digit(idx)
  for i in range(self.depth):h=self.blocks[0 if self.shared else i](h)
  return self.out(h)@self.emb.weight.T
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--width',type=int,required=True);p.add_argument('--depth',type=int,required=True);p.add_argument('--shared',action='store_true');p.add_argument('--digit',action='store_true');p.add_argument('--batch',type=int,default=128);p.add_argument('--steps',type=int,default=3);a=p.parse_args();torch.manual_seed(808);rows=json.loads((P/'train_frozen.json').read_text());m=Ladder(a.width,a.depth,a.shared,a.digit);o=torch.optim.AdamW(m.parameters(),lr=.001);s=torch.optim.lr_scheduler.LambdaLR(o,lambda _:1.);times=[];losses=[];lengths=[]
 for i in range(a.steps):
  r=rows[i*a.batch:(i+1)*a.batch];x,y=batch(r);lengths.append(x.shape[1]);t=time.monotonic();loss=update(m,o,s,r);times.append(time.monotonic()-t);losses.append(loss)
 result=dict(config=vars(a),params=sum(p.numel() for p in m.parameters()),times=times,losses=losses,padded_lengths=lengths,examples_per_second=(a.steps-1)*a.batch/sum(times[1:]) if a.steps>1 else a.batch/times[0],peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);print(json.dumps(result),flush=True);open(P/'throughput.jsonl','a').write(json.dumps(result)+'\n')
