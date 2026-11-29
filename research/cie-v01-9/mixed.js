function mixed(primary){
const q=[2,3,4,5],c=[2,3,5,7],k=4,A=c.reduce((a,b)=>a+b,0),p=[1,2,6,24],N=120,all=Array.from({length:N},(_,i)=>i),digit=(x,i)=>Math.floor(x/p[i])%q[i],digits=x=>q.map((_,i)=>digit(x,i));
let spaces=[];
for(let j=0;j<6;j++){
 spaces.push({id:"product"+j,V:all.filter(x=>j===0||digit(x,j%k)!==j%q[j%k])});
 spaces.push({id:"modular"+j,V:all.filter(x=>digits(x).reduce((a,b)=>a+b,0)%3===j%3)});
 spaces.push({id:"pairs"+j,V:all.filter(x=>{let [a,b,d,e]=digits(x);return (a+b)%3!==j%3&&(d+e)%4!==(j+1)%4;})});
 spaces.push({id:"sparse"+j,V:all.filter(x=>!Array.from({length:j+1},(_,i)=>(i*17+j*13)%N).includes(x))});
 spaces.push({id:"random"+j,V:all.filter(x=>{let h=Math.imul(x+1,0x9e3779b1)^Math.imul(j+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);return (h>>>0)%100<25+j*10;})});
}
function solve(V,w){
 let tests=0,memo=new Map();const weight=v=>v.reduce((a,x)=>a+w(x),0);
 function rec(v){if(v.length===1)return {h:v[0],T:0};let key=v.join(",");if(memo.has(key))return memo.get(key);let best=null;
 for(let i=0;i<k;i++){let g=Array.from({length:q[i]},()=>[]);for(let x of v){g[digit(x,i)].push(x);tests++;}if(g.filter(a=>a.length).length<2)continue;
 let nodes=g.map(a=>a.length?rec(a):null),T=weight(v)*c[i]+nodes.reduce((s,n)=>s+(n?.T??0),0);if(!best||T<best.T)best={i,nodes,T};}if(!best)throw Error("no split");memo.set(key,best);return best;}
 const tree=rec(V);let T=0,verify=0;for(let t of V){let z=tree;while(z.h===undefined){T+=w(t)*c[z.i];verify++;z=z.nodes[digit(t,z.i)];}if(z.h!==t)throw Error("DP wrong");}if(T!==tree.T)throw Error("DP cost mismatch");return {T,tests,verify};
}
function forced(V,w){let B=0,I=0;for(let i=0;i<k;i++){let map=new Map();for(let x of V){let key=x-digit(x,i)*p[i];map.set(key,(map.get(key)||0)+1);I++;}for(let x of V){let key=x-digit(x,i)*p[i];if(map.get(key)>1)B+=w(x)*c[i];I++;}}return {B,I};}
function trial(V,w,seed,L,R,useBound,DP){
 const W=V.reduce((a,x)=>a+w(x),0),n=V.length,weight=v=>v.reduce((a,x)=>a+w(x),0),budget=Math.floor(1000*R*A/(2*L));
 let work=0,cap=budget,lower=0,attempts=0,aborted=0,bestT=W*A,bestOrder=seed,bestTree=null,seen=new Set(),stop={};
 if(useBound){if(budget>=2*n*k){let f=forced(V,w);lower=f.B;work=f.I;if(lower>DP.T)throw Error("false lower bound");cap=Math.min(budget,work+Math.floor(1000*R*(W*A-lower)/(2*W*L)));}else cap=0;}
 function evaluate(order){if(work>=cap||attempts>=12||bestT===lower)return false;let key=order.join(",");if(seen.has(key))return true;seen.add(key);attempts++;work++;
 function rec(v,j){if(v.length===1)return {h:v[0],T:0};if(j===k)throw Error("unresolved");let i=order[j],g=Array.from({length:q[i]},()=>[]);for(let x of v){if(work>=cap)throw stop;work++;g[digit(x,i)].push(x);}if(g.filter(a=>a.length).length===1)return rec(v,j+1);let nodes=g.map(a=>a.length?rec(a,j+1):null);return {i,nodes,T:weight(v)*c[i]+nodes.reduce((s,n)=>s+(n?.T??0),0)};}
 try{let t=rec(V,0);if(t.T<bestT){bestT=t.T;bestTree=t;bestOrder=[...order];}return true;}catch(e){if(e!==stop)throw e;aborted++;return false;}}
 if(work<cap&&bestT>lower){evaluate(seed);while(attempts<12&&work<cap&&bestT>lower){let anchor=[...bestOrder],before=attempts,old=bestT;for(let i=0;i<k-1&&attempts<12&&work<cap;i++){let p=[...anchor];[p[i],p[i+1]]=[p[i+1],p[i]];if(!evaluate(p))break;}if(attempts===before||bestT===old)break;}}
 let charge=work+2,adopt=bestTree!==null&&1000*R*(W*A-bestT)>L*charge*W,T=adopt?bestT:W*A,verify=0,actual=0;
 for(let t of V){let h=0;if(adopt){let z=bestTree;while(z.h===undefined){actual+=w(t)*c[z.i];verify++;z=z.nodes[digit(t,z.i)];}h=z.h;}else{for(let i=0;i<k;i++){h+=digit(t,i)*p[i];actual+=w(t)*c[i];verify++;}}if(h!==t)throw Error("wrong");}
 if(actual!==T||T<DP.T||work>budget)throw Error("invariant");
 return {T,work,charge,attempts,aborted,adopt:adopt?1:0,verify,lower,cost:L*charge/1000+R*T/W,order:bestOrder.join("")};
}
let out=[];
for(let S of primary){let L=Math.round(1000*S.lambda),R=S.R,seed=S.summaries.find(x=>x.name==="stress_expanded").frozen.filter(i=>i<k);
for(let prior of ["uniform","skew"]){
 let totals=Object.fromEntries(["all","dp","fresh","frozen","bound"].map(m=>[m,{cost:0,work:0,adopt:0,verify:0,attempts:0,aborted:0}])),rows=[],targetPaths=0,boundEqual=0;
 for(let {id,V} of spaces){let w=x=>prior==="uniform"?1:1+((x*13+7)%19)**2,W=V.reduce((a,x)=>a+w(x),0),DP=solve(V,w),F=forced(V,w);if(F.B>DP.T)throw Error("bad bound");if(F.B===DP.T)boundEqual++;let row={id,n:V.length,W,forced:F.B,dp:DP,arms:{}};
 totals.all.cost+=R*A;totals.dp.cost+=L/1000*DP.tests+R*DP.T/W;totals.dp.work+=DP.tests;totals.dp.verify+=DP.verify;
 for(let [m,s,b] of [["fresh",[0,1,2,3],false],["frozen",seed,false],["bound",[0,1,2,3],true]]){let z=trial(V,w,s,L,R,b,DP);row.arms[m]=z;for(let f of ["cost","work","adopt","verify","attempts","aborted"])totals[m][f]+=z[f];targetPaths+=V.length;}
 rows.push(row);}
 out.push({lambda:S.lambda,R,prior,seed,groups:spaces.length,targets:spaces.reduce((s,x)=>s+x.V.length,0),targetPaths,boundEqual,totals,rows});
}}
return out;}

console.log(JSON.stringify(mixed(require('./summary.json'))));