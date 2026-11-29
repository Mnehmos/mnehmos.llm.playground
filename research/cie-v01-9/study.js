function study(prior,ds){
function groups(D){
 if(D.base===2){let missing=D.name.startsWith("stress")?[1,2,4,7,11,14]:[2,3,8,12,15],mask=65535;for(let i of missing)mask^=1<<i;let G=new Map(),table=prior.tables[D.name.endsWith("_cold")?"cold":"warm3"];for(let h=0;h<65536;h++)if(table[h]!=="."){let obs=h&mask,z=missing.reduce((s,i,j)=>s|((h>>i&1)<<j),0);if(!G.has(obs))G.set(obs,[]);G.get(obs).push(z);}return G;}
 let full=Array.from({length:81},(_,i)=>i),ds=x=>Array.from({length:4},(_,i)=>Math.floor(x/3**i)%3),G=new Map();
 for(let j=0;j<6;j++){
 G.set("product"+j,full.filter(x=>{let a=ds(x);return j===0||a[j%4]!==j%3;}));
 G.set("parity"+j,full.filter(x=>ds(x).reduce((s,a)=>s+a,0)%3===j%3));
 G.set("pairs"+j,full.filter(x=>{let [a,b,c,d]=ds(x);return (a+b)%3!==j%3&&(c+d)%3!==((j+1)%3);}));
 G.set("sparse"+j,full.filter(x=>!Array.from({length:j+1},(_,i)=>(i*17+j*13)%81).includes(x)));
 G.set("random"+j,full.filter(x=>{let h=Math.imul(x+1,0x9e3779b1)^Math.imul(j+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);return (h>>>0)%100<25+j*10;}));}return G;
}
const allGroups=ds.map(D=>({...D,G:groups(D)}));
const defaultRank=[0,1,2,3,4,5];
function trial(V,D,rank,L,R){
 let n=V.length,k=D.k,q=D.base,powers=Array.from({length:k},(_,i)=>q**i),digit=(x,i)=>Math.floor(x/powers[i])%q;
 let order=Array.from({length:k},(_,i)=>i).sort((a,b)=>D.cost[a]-D.cost[b]||a-b);
 let seed=rank.filter(i=>i<k);for(let i=0;i<k;i++)if(!seed.includes(i))seed.push(i);
 let A=D.cost.reduce((a,b)=>a+b,0),u=Math.min(n,Math.floor((q**k-n)/(q-1))),budget=Math.floor(Math.min(1000*R*A*u/(2*n*L),1000*R*A/(2*L)));
 let work=0,attempts=0,aborted=0,bestT=n*A,bestTree=null,bestOrder=seed,seen=new Set(),stop={};
 function evaluate(p){
  if(work>=budget||attempts>=12)return false;
  let key=p.join(",");if(seen.has(key))return true;seen.add(key);attempts++;work++;
  function rec(v,j){
   if(v.length===1)return {h:v[0],T:0};
   if(j===k)throw Error("distinct hypotheses unresolved");
   let i=order[p[j]],g=Array.from({length:q},()=>[]);
   for(let x of v){if(work>=budget)throw stop;work++;g[digit(x,i)].push(x);}
   let non=g.filter(a=>a.length);if(non.length===1)return rec(v,j+1);
   let nodes=g.map(a=>a.length?rec(a,j+1):null);return {i,nodes,T:v.length*D.cost[i]+nodes.reduce((s,z)=>s+(z?.T??0),0)};
  }
  try{let tree=rec(V,0);if(tree.T<bestT){bestT=tree.T;bestTree=tree;bestOrder=[...p];}return true;}catch(e){if(e!==stop)throw e;aborted++;return false;}
 }
 if(budget>0){evaluate(seed);while(attempts<12&&work<budget){let anchor=[...bestOrder],before=attempts,old=bestT;for(let i=0;i<k-1&&attempts<12&&work<budget;i++){let p=[...anchor];[p[i],p[i+1]]=[p[i+1],p[i]];if(!evaluate(p))break;}if(attempts===before||bestT===old)break;}}
 let charge=work+2,adopt=bestTree!==null&&1000*R*(n*A-bestT)>L*charge*n;
 let T=adopt?bestT:n*A,verify=0;
 for(let t of V){let h=0;if(adopt){let z=bestTree;while(z.h===undefined){z=z.nodes[digit(t,z.i)];verify++;}h=z.h;}else{for(let i=0;i<k;i++){h+=digit(t,i)*powers[i];verify++;}}if(h!==t)throw Error("qualification");}
 if(work>budget)throw Error("budget breach");
 let next=adopt?[...bestOrder,...rank.filter(i=>i>=k)]:rank;
 return {n,T,work,charge,attempts,aborted,adopt:adopt?1:0,verify,budget,next,order:bestOrder.join(""),cost:L*charge/1000+R*T/n,baseline:R*A,net:R*A-(L*charge/1000+R*T/n)};
}
let out=[];
for(let L of [1,10])for(let R of [10,100]){
 let states={persistent:[...defaultRank],frozen:[...defaultRank]},summaries=[],raw=[];
 for(let D of allGroups){let training=D.name.startsWith("stress"),modes=training?["reset","persistent"]:["reset","persistent","frozen"],totals=Object.fromEntries(modes.map(m=>[m,{cost:0,baseline:0,work:0,charge:0,attempts:0,aborted:0,adopt:0,verify:0,lossGroups:0,gainGroups:0,targets:0,maxLoss:0}]));
 let dp=0,all=0;
 for(let row of D.rows){let [id,n]=row,V=D.G.get(id);if(V.length!==n)throw Error("input mismatch");
 dp+=L/1000*row[11]+R*row[18]/n;all+=R*D.cost.reduce((a,b)=>a+b,0);let rr=[D.name,id,n];
 for(let m of modes){let rank=m==="reset"?defaultRank:states[m],s=trial(V,D,rank,L,R),t=totals[m];
 if(m==="persistent")states[m]=s.next;
 for(let f of ["cost","baseline","work","charge","attempts","aborted","adopt","verify"])t[f]+=s[f];t.targets+=n;
 if(s.net<0){t.lossGroups++;t.maxLoss=Math.max(t.maxLoss,-s.net);}else if(s.net>0)t.gainGroups++;
 rr.push([m,s.T,s.work,s.charge,s.attempts,s.aborted,s.adopt,s.verify,s.budget,s.order]);}
 raw.push(rr);}
 if(D.name==="stress_expanded")states.frozen=[...states.persistent];
 summaries.push({name:D.name,training,all,dp,totals,state:[...states.persistent],frozen:[...states.frozen]});
 }
 out.push({lambda:L/1000,R,summaries,raw});
}
return out;}

const fs=require('fs');const ds=require('../cie-v01-8/summary.json').map(s=>({...s,rows:JSON.parse(fs.readFileSync(__dirname+'/../cie-v01-8/'+s.name+'.json','utf8'))}));console.log(JSON.stringify(study(require('../cie-v01-6/results.json'),ds)));