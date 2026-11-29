function stress(prior){
let cold=Array.from({length:65536},(_,m)=>m).filter(m=>prior.tables.cold[m]!==".");
let miss=[1,2,4,7,11,14],costs=miss.map(i=>1+i%5),mask=65535;for(let x of miss)mask^=1<<x;
let proj=h=>miss.reduce((m,x,i)=>m|((h>>x&1)<<i),0),restore=(key,z)=>miss.reduce((m,x,i)=>m|((z>>i&1)<<x),key);
let out=[];
for(let [name,H] of [["cold",cold],["expanded",Array.from({length:65536},(_,m)=>m).filter(m=>prior.tables.warm3[m]!==".")]]){
let G=new Map(),T=new Map();for(let h of H){let key=h&mask;if(!G.has(key))G.set(key,[]);G.get(key).push(proj(h));}
for(let t of cold){let key=t&mask;if(!T.has(key))T.set(key,[]);T.get(key).push(proj(t));}
let S=Object.fromEntries(["all","fixed","greedy","optimal","weighted","cached"].map(p=>[p,{queries:0,cost:0,fullQueries:0,fullCost:0,planningStates:0,planningTests:0,wrong:0,worst:0,hits:0,misses:0,keyProjections:0,keyBitTests:0}]));
let cache=new Map(),rows=[],fullN=0;
for(let [key,targets] of T){
 let v=G.get(key).sort((a,b)=>a-b);fullN+=v.length;let row=[key,v.length,targets.length];
 for(let policy of Object.keys(S)){
 let s=S[policy],memo=new Map();
 function plan(V){
 if(V.length===1)return {h:V[0],q:0,c:0};let k=V.join(",");if(memo.has(k))return memo.get(k);
 s.planningStates++;
 let splits=[];for(let i=0;i<miss.length;i++){let l=[],r=[];for(let z of V){s.planningTests++;(z>>i&1?r:l).push(z);}if(l.length&&r.length)splits.push({i,l,r});}
 let opts=policy==="fixed"?splits.slice(0,1):policy==="greedy"?splits.sort((a,b)=>Math.max(a.l.length,a.r.length)-Math.max(b.l.length,b.r.length)||a.i-b.i).slice(0,1):splits;
 let best=null,scoreBest=Infinity;
 for(let {i,l,r} of opts){let L=plan(l),R=plan(r),q=1+(L.q*l.length+R.q*r.length)/V.length,c=costs[i]+(L.c*l.length+R.c*r.length)/V.length,score=policy==="weighted"||policy==="cached"?c:q;if(score<scoreBest-1e-10){best={i,L,R,q,c};scoreBest=score;}}
 if(!best)throw Error("no split");memo.set(k,best);return best;
 }
 let tree=null;
 if(policy==="cached"){s.keyProjections+=v.length;s.keyBitTests+=v.length*miss.length;let k=v.join(",")+"|"+costs.join(",");if(cache.has(k)){tree=cache.get(k);s.hits++;}else{tree=plan(v);cache.set(k,tree);s.misses++;}}
 else if(policy!=="all")tree=plan(v);
 let Q=0,C=0;
 for(let t of targets){let q=0,c=0,node=tree;if(policy==="all"){q=miss.length;c=costs.reduce((a,b)=>a+b,0);}else{while(node.h===undefined){q++;c+=costs[node.i];node=t>>node.i&1?node.R:node.L;}if(restore(key,node.h)!==restore(key,t))s.wrong++;}
 Q+=q;C+=c;s.worst=Math.max(s.worst,q);}
 s.queries+=Q;s.cost+=C;s.fullQueries+=(tree?tree.q:miss.length)*v.length;s.fullCost+=(tree?tree.c:costs.reduce((a,b)=>a+b,0))*v.length;row.push(Q,C);
 }
 if(row.at(-1)!==row.at(-3)||row.at(-2)!==row.at(-4))throw Error("cache mismatch");rows.push(row);
 }
 if(Object.values(S).some(s=>s.wrong))throw Error("wrong");
 out.push({name,H:H.length,mask,miss,costs,groups:T.size,fullN,stats:S,rows});
}
return out;}

console.log(JSON.stringify(stress(require('../cie-v01-6/results.json'))));