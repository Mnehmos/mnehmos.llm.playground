function complement(prior,origins,hist,stress){
const cold=[],excluded=[];let build=0;
for(let m=0;m<65536;m+=2){build++;if(prior.tables.warm3[m]===".")excluded.push(m);if(prior.tables.cold[m]!==".")cold.push(m);}
if(cold.length!==22648||excluded.length!==34)throw Error("class size");
let out=[];
for(let O of [...origins,{id:"stress",support:46953}]){
 let miss=Array.from({length:16},(_,i)=>i).filter(i=>!(O.support>>i&1)),costs=miss.map(x=>1+x%5),g=new Map(),T=new Map(),s={queries:0,cost:0,fullQueries:0,fullCost:0,excludedProjections:0,targetProjections:0,localChecks:0,states:0,tests:0,wrong:0,affected:0,unaffected:0,groups:0},rows=[];
 for(let h of excluded){let k=h&O.support;if(!g.has(k))g.set(k,new Set());g.get(k).add(h);s.excludedProjections++;}
 for(let h of cold){let k=h&O.support;if(!T.has(k))T.set(k,[]);T.get(k).push(h);s.targetProjections++;}
 for(let [key,targets] of T){
 s.groups++;let e=g.get(key);if(!e){s.unaffected++;let q=miss.length,c=costs.reduce((a,b)=>a+b,0);s.queries+=q*targets.length;s.cost+=c*targets.length;s.fullQueries+=q*2**q;s.fullCost+=c*2**q;for(let t of targets){let h=key;for(let x of miss)h|=t&(1<<x);if(h!==t)s.wrong++;}rows.push([key,0,targets.length,q*targets.length,c*targets.length]);continue;}
 s.affected++;let v=[];for(let z=0;z<2**miss.length;z++){let h=key;for(let j=0;j<miss.length;j++)if(z>>j&1)h|=1<<miss[j];s.localChecks++;if(!e.has(h))v.push(h);}
 let memo=new Map();
 function plan(V){if(V.length===1)return {h:V[0],q:0,c:0};let key=V.join(",");if(memo.has(key))return memo.get(key);s.states++;let best=null;
 for(let i=0;i<miss.length;i++){let L=[],R=[];for(let h of V){s.tests++;(h>>miss[i]&1?R:L).push(h);}if(!L.length||!R.length)continue;
 let l=plan(L),r=plan(R),q=1+(l.q*L.length+r.q*R.length)/V.length,c=costs[i]+(l.c*L.length+r.c*R.length)/V.length;if(!best||c<best.c-1e-10)best={i,l,r,q,c};}
 if(!best)throw Error("no split");memo.set(key,best);return best;}
 let tree=plan(v),Q=0,C=0;s.fullQueries+=tree.q*v.length;s.fullCost+=tree.c*v.length;
 for(let t of targets){let n=tree,q=0,c=0;while(n.h===undefined){q++;c+=costs[n.i];n=t>>miss[n.i]&1?n.r:n.l;}if(n.h!==t)s.wrong++;Q+=q;C+=c;}
 s.queries+=Q;s.cost+=C;rows.push([key,e.size,targets.length,Q,C]);}
 let baseline=O.id==="stress"?stress.find(x=>x.name==="expanded").stats.weighted:hist.find(x=>x.origin===O.id&&x.space==="expanded").stats.weighted;
 if(s.wrong||s.queries!==baseline.queries||s.cost!==baseline.cost||Math.abs(s.fullCost-baseline.fullCost)>1e-6)throw Error("baseline discrepancy");
 out.push({id:O.id,miss,costs,...s,baselineTests:baseline.planningTests,baselineStates:baseline.planningStates,rows});
 }return {build,excluded,out};}

console.log(JSON.stringify(complement(require('../cie-v01-6/results.json'),require('./inputs.json'),require('./summary.json'),require('./stress_results.json'))));