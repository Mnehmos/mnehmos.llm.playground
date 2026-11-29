function audit(prior,origins){
const cold=Array.from({length:65536},(_,m)=>m).filter(m=>prior.tables.cold[m]!==".");
const spaces={cold,expanded:Array.from({length:65536},(_,m)=>m).filter(m=>prior.tables.warm3[m]!==".")};
const policies=["fixed","greedy","optimal","weighted"];
const rows=[];
for(const O of origins)for(const [space,H] of Object.entries(spaces)){
 let missing=Array.from({length:16},(_,i)=>i).filter(i=>!(O.support>>i&1)), costs=Object.fromEntries(missing.map(i=>[i,1+(i%5)]));
 let groups=new Map();for(let h of H){let key=h&O.support;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(h);}
 let tg=new Map();for(let h of cold){let key=h&O.support;if(!tg.has(key))tg.set(key,[]);tg.get(key).push(h);}
 let stats=Object.fromEntries(policies.map(p=>[p,{queries:0,cost:0,fullQueries:0,fullCost:0,planningStates:0,planningTests:0,evaluations:0,wrong:0,worst:0}])),unique=0,fullN=0,groupRows=[];
 for(let [key,targets] of tg){let V=groups.get(key);fullN+=V.length;if(V.length===1)unique+=targets.length;
  let group={key,n:V.length,coldN:targets.length,plans:{}};
  for(let policy of policies){
   let S=stats[policy],memo=new Map();
   function plan(v,remaining){
    if(v.length===1)return {h:v[0],q:0,c:0};
    let mk=v.join(",");if(memo.has(mk))return memo.get(mk);
    S.planningStates++;
    let splits=[];for(let x of remaining){let left=[],right=[];for(let h of v){S.planningTests++;(h>>x&1?right:left).push(h);}if(left.length&&right.length)splits.push({x,left,right});}
    if(!splits.length)throw Error("unidentifiable distinct hypotheses");
    let options=policy==="fixed"?splits.slice(0,1):policy==="greedy"?splits.sort((a,b)=>Math.max(a.left.length,a.right.length)-Math.max(b.left.length,b.right.length)||a.x-b.x).slice(0,1):splits;
    let best=null;for(let {x,left,right} of options){let rem=remaining.filter(y=>y!==x),l=plan(left,rem),r=plan(right,rem),q=1+(l.q*left.length+r.q*right.length)/v.length,c=costs[x]+(l.c*left.length+r.c*right.length)/v.length;let node={x,l,r,q,c};let score=policy==="weighted"?c:q;if(!best||score<(policy==="weighted"?best.c:best.q)-1e-10||Math.abs(score-(policy==="weighted"?best.c:best.q))<1e-10&&x<best.x)best=node;}
    memo.set(mk,best);return best;
   }
   let tree=plan(V,missing);S.fullQueries+=tree.q*V.length;S.fullCost+=tree.c*V.length;
   let qsum=0,csum=0;for(let t of targets){let node=tree,q=0,c=0;while(node.h===undefined){q++;c+=costs[node.x];node=t>>node.x&1?node.r:node.l;}if(node.h!==t)S.wrong++;S.queries+=q;S.cost+=c;S.evaluations++;S.worst=Math.max(S.worst,q);qsum+=q;csum+=c;}
   group.plans[policy]={q:tree.q,c:tree.c,root:tree.x??null,coldQueries:qsum,coldCost:csum};
  }
  groupRows.push(group);
 }
 if(Object.values(stats).some(s=>s.wrong))throw Error("incorrect qualification");
 if(stats.optimal.fullQueries>stats.greedy.fullQueries+1e-6||stats.weighted.fullCost>stats.fixed.fullCost+1e-6||stats.weighted.fullCost>stats.optimal.fullCost+1e-6)throw Error("optimality mismatch");
 let allFree=missing.filter(i=>i!==0);let implicit={queryCount:allFree.length,cost:allFree.reduce((s,i)=>s+costs[i],0),candidateScans:0,uniqueInitially:allFree.length===0?cold.length:0,abstainIfNoQueries:allFree.length?cold.length:0};
 rows.push({origin:O.id,space,H:H.length,missing,costs,candidateScans:H.length,groups:tg.size,fullN,unique,abstainIfNoQueries:cold.length-unique,stats,implicit,groupRows});
}
return rows;}

console.log(JSON.stringify(audit(require('../cie-v01-6/results.json'),require('./inputs.json'))));