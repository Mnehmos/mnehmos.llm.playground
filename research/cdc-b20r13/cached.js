function study(){
const D=6, max=4, terms=[];function gen(a,left){if(a.length===D){if(!left)terms.push(a);return}for(let i=0;i<=left;i++)gen([...a,i],left-i)}for(let d=0;d<=max;d++)gen([],d);
const key=a=>a.join(","),degree=a=>a.reduce((s,x)=>s+x,0),index=new Map(terms.map((a,i)=>[key(a),i])),choose=(n,k)=>{if(k>n)return 0;let v=1;for(let j=1;j<=k;j++)v=v*(n-j+1)/j;return v},phi=(a,x)=>a.reduce((s,k,i)=>s*choose(x[i],k),1),mon=(a,x)=>a.reduce((s,k,i)=>s*x[i]**k,1);
const stencil=terms.map(a=>{let out=[];function go(b,c){if(b.length===D){out.push([index.get(key(b)),c]);return}let k=a[b.length];for(let j=0;j<=k;j++)go([...b,j],c*choose(k,j)*((-1)**(k-j)))}go([],1);return out});
const priorNames=[[1,1,0,0,0,0],[0,0,0,1,0,0],[1,0,0,0,1,0],[1,0,0,0,0,1],[1,1,1,0,0,0]],prior=priorNames.map(a=>index.get(key(a)));
let result=[];
for(let rep=0;rep<4;rep++){
let seed=30123+rep*971;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>8};
let tasks=[];for(let j=0;j<32;j++){let type=j<24?"poly":j<27?"parity":j<30?"threshold":"spike",d=1+j%4,ts=[];if(type==="poly"){let count=1+j%3;for(let k=0;k<count;k++){let pool=terms.map((a,i)=>i).filter(i=>degree(terms[i])===(k===0?d:1+rand()%d)); // avoid RNG inside filter: replaced below
let dd=k===0?d:1+rand()%d;pool=terms.map((a,i)=>i).filter(i=>degree(terms[i])===dd);let p=prior.filter(i=>degree(terms[i])===dd);let ix=j%3===0&&p.length?p[rand()%p.length]:pool[rand()%pool.length];ts.push([ix,1+rand()%7])}}
let spike=[8,8,8,8,8,8],audit=Array.from({length:8},()=>Array.from({length:D},()=>rand()%7)),held=Array.from({length:64},()=>Array.from({length:D},()=>rand()%9));held.push(spike);
const target=x=>{let y=3+ts.reduce((s,[i,c])=>s+c*mon(terms[i],x),0);if(type==="parity")return y+((x[0]+x[2])%2);if(type==="threshold")return y+((x[1]+x[4]>=7)?9:0);if(type==="spike")return y+(key(x)===key(spike)?13:0);return y};tasks.push({j,type,d,ts,audit,held,target})}
for(let policy of ["directed-persistent"]){let freq=new Map(policy==="directed-empty"?[]:prior.map(i=>[i,1]));for(let t of tasks){let start=Date.now(),cache=new Map(),coeff=new Map(),candidate=0,probeCalls=0,units=0,scored=0,accepted=false,levels=0;function query(x){let k=key(x);if(!cache.has(k)){cache.set(k,t.target(x));probeCalls++;units+=1+x.reduce((s,v)=>s+v,0)}return cache.get(k)}
function learn(i){if(coeff.has(i))return;for(let [j] of stencil[i])if(!coeff.has(j)&&j!==i)learn(j);let c=0;for(let [j,w] of stencil[i])c+=w*query(terms[j]);coeff.set(i,c);candidate++}
function predict(x){let y=0;for(let [i,c] of coeff)if(c)y+=c*phi(terms[i],x);return y}
const residual=()=>t.audit.map(x=>query(x)-predict(x)),pass=r=>r.every(x=>x===0);
if(policy==="fixed2"||policy==="blind"){for(let d=policy==="fixed2"?2:0;d<=(policy==="fixed2"?2:4);d++){for(let i=0;i<terms.length;i++)if(degree(terms[i])<=d)learn(i);levels++;if(pass(residual())){accepted=true;break}}}else{learn(0);let av=terms.map(a=>t.audit.map(x=>phi(a,x))),norms=av.map(v=>v.reduce((s,x)=>s+x*x,0));let r=residual();while(!pass(r)&&coeff.size<terms.length){let best=-1,bestScore=-Infinity;for(let i=0;i<terms.length;i++)if(!coeff.has(i)){scored++;let v=av[i],dot=0,vv=norms[i],rr=0;for(let j=0;j<v.length;j++){dot+=v[j]*r[j];rr+=r[j]*r[j]}let corr=vv&&rr?dot*dot/(vv*rr):0,missing=stencil[i].filter(([j])=>!coeff.has(j)).length;let score=(corr+0.05*(freq.get(i)||0))/(1+0.12*(missing-1));if(score>bestScore){bestScore=score;best=i}}learn(best);levels++;r=residual()}accepted=pass(r);if(accepted&&policy!=="directed-frozen")for(let [i,c] of coeff)if(c&&i)freq.set(i,(freq.get(i)||0)+1)}
let ms=Date.now()-start,err=0;for(let x of t.held)if(predict(x)!==t.target(x))err++;result.push({rep,policy,j:t.j,type:t.type,d:t.d,accepted,err,probeCalls,units,candidate,scored,ms,levels,coeff:[...coeff].filter(x=>x[1])})}}
}
return {terms:terms.length,prior,rows:result}}
console.log(JSON.stringify(study()));