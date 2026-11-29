// U06.2 registered finite-domain discovery; no native updates.
function run(C,w,P,excluded){
 const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
 let seed=660021;function rnd(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed}
 const p=C.panels03(),used=new Set([...p.train,...p.cal,...p.exam].map(r=>r.t.join(',')));
 for(const t of excluded)used.add(t.join(','));
 function sample(a){a=a.filter(r=>!used.has(r.t.join(',')));for(let i=a.length-1;i>0;i--){let j=rnd()%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a.slice(0,64)}
 const all=C.allRows(),rows=[...sample(all.fam),...sample(all.un)],dirs=Array.from({length:2},()=>Array.from({length:64},()=>rnd()>=2147483648?1/8:-1/8));
 const prim=P.fits.filter(f=>f.tag.startsWith('primitive')).map(f=>f.b);
 function snap(){return rows.map(r=>{let z=C.baseState(w,r),x=Array.from(z.r,(v,i)=>(v-P.normalization[i].mu)/P.normalization[i].sd),q=prim.map(b=>dot([...x,1],b)),u=dirs.map(d=>dot(x,d)),bits=[...q,...u].map(v=>+(v>=0));return {old:Array.from(z.old),q,bits,sig:bits.reduce((s,b,i)=>s+(b<<i),0)}})}
 const pre=snap(),sigs=[...new Set(pre.map(r=>r.sig))].sort((a,b)=>a-b),support=sigs.reduce((s,i)=>s|(1<<i),0);
 const reps=new Map();for(let j=0;j<pre.length;j++)if(!reps.has(pre[j].sig))reps.set(pre[j].sig,j);
 const caps=[1,1,1,2,2,2,3,3,3,3],ops=['&','|','^'];
 function oracle(k,b){let [a,c,d,e]=b;switch(k){case 0:return a^c;case 1:return d&e;case 2:return a|d;case 3:return (a^c)^d;case 4:return (d&e)&c;case 5:return (a|d)^e;case 6:return ((a^c)^d)|e;case 7:return ((d&e)&c)^a;case 8:return ((a|d)^e)&c;case 9:return (a&e)^(c|d);default:throw Error('oracle')}}
 const atom=Array.from({length:4},(_,i)=>({mask:sigs.reduce((s,j)=>s|(((j>>i)&1)<<j),0),tree:i,size:0}));
 const counter=()=>({pairs:0,maskOps:0,proposalInserts:0,queryScans:0,filterComparisons:0,labelQueries:0,verifyRows:0,verifyNodes:0,verifyCalls:0,oracleCalls:0,archiveReads:0});
 function insert(m,q,c){c.proposalInserts++;let old=m.get(q.mask);if(!old||q.size<old.size)m.set(q.mask,q)}
 function combine(a,b,op,c){c.maskOps++;return {mask:(op==='&'?a.mask&b.mask:op==='|'?a.mask|b.mask:a.mask^b.mask)&support,tree:[op,a.tree,b.tree],size:a.size+b.size+1}}
 function pair(a,b,m,c){c.pairs++;for(const op of ops)insert(m,combine(a,b,op,c),c)}
 function base(c){let m=new Map();for(const a of atom)insert(m,a,c);return m}
 function grammar(levels,cap,c){if(!levels.length)levels.push(base(c));while(levels.length<=cap){let n=levels.length,m=new Map();for(let i=0;i<n;i++)for(let a of levels[i].values())for(let b of levels[n-1-i].values())pair(a,b,m,c);levels.push(m)}
 let m=new Map();for(let i=0;i<=cap;i++)for(let a of levels[i].values())insert(m,a,c);return m}
 function shortlist(archive,cap,c){let a=[...atom,...archive];c.archiveReads+=archive.length;let m=new Map();for(let x of a)if(x.size<=cap)insert(m,x,c);for(let i=0;i<a.length;i++)for(let j=i;j<a.length;j++)if(a[i].size+a[j].size+1<=cap)pair(a[i],a[j],m,c);return m}
 function choose(m,k,obs,c){let a=[...m.values()];for(let [s,y] of obs)a=a.filter(q=>{c.filterComparisons++;return ((q.mask>>s)&1)===y});while(a.length>1){let best=-1,split=Infinity;for(let s of sigs){if(obs.has(s))continue;let ones=0;for(let q of a){c.queryScans++;ones+=(q.mask>>s)&1}let max=Math.max(ones,a.length-ones);if(max<split){split=max;best=s}}if(best<0||split===a.length)throw Error('non-distinguishable');let y=oracle(k,pre[reps.get(best)].bits);c.labelQueries++;c.oracleCalls++;obs.set(best,y);a=a.filter(q=>{c.filterComparisons++;return ((q.mask>>best)&1)===y})}return a[0]||null}
 function evalTree(t,b,c){c.verifyNodes++;if(typeof t==='number')return b[t];let x=evalTree(t[1],b,c),y=evalTree(t[2],b,c);switch(t[0]){case '&':return x&&y?1:0;case '|':return x||y?1:0;case '^':return x===y?0:1;default:throw Error('op')}}
 function verify(q,k,c){c.verifyCalls++;for(let r of pre){c.verifyRows++;c.oracleCalls++;let y=oracle(k,r.bits),v=evalTree(q.tree,r.bits,c);if(v!==y)return {sig:r.sig,y};}return null}
 let policies={};
 for(const name of ['cold','knowledge','cache']){let archive=[],levels=[],tasks=[];for(let k=0;k<caps.length;k++){let c=counter(),obs=new Map(),cap=caps[k],fallback=false,m=name==='knowledge'?shortlist(archive,cap,c):grammar(name==='cache'?levels:[],cap,c),initial=m.size,q=choose(m,k,obs,c),bad=q?verify(q,k,c):null;
 if(!q||bad){if(name!=='knowledge')throw Error('cold failed');fallback=true;if(bad)obs.set(bad.sig,bad.y);m=grammar([],cap,c);q=choose(m,k,obs,c);if(!q||verify(q,k,c))throw Error('fallback failed')}
 if(name==='knowledge')archive.push(q);tasks.push({k,cap,initial,finalCandidates:m.size,fallback,chosen:q,counts:c,archiveEntries:archive.length,cacheEntries:levels.reduce((s,m)=>s+m.size,0),obs:[...obs]});}policies[name]=tasks}
 for(let k=0;k<caps.length;k++){let a=policies.cold[k].chosen.mask;for(let name of ['knowledge','cache'])if(policies[name][k].chosen.mask!==a)throw Error('mask parity')}
 const post=snap();let changes=0,comparisons=0;for(let i=0;i<pre.length;i++)for(let [a,b] of [[pre[i].old,post[i].old],[pre[i].q,post[i].q]])for(let j=0;j<a.length;j++){comparisons++;if(a[j]!==b[j])changes++}
 return {id:P.id,rows:rows.map(r=>r.t),dirs,sigs,support,pre,comparisons,changes,forwardRows:rows.length*2,policies};
}
if(typeof module!=='undefined')module.exports={run};