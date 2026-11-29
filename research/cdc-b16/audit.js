"use strict";
function auditB16(primary){
 const p=13,N=169,mod=x=>(x%p+p)%p,grid=Array.from({length:N},(_,i)=>[Math.floor(i/p),i%p]);
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const ids=Array.from({length:N},(_,i)=>i),H=[];
 for(let i=0;i<6;i++)H.push({i,j:-1,s:0,r:0});
 for(let i=0;i<6;i++)for(let j=0;j<6;j++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)H.push({i,j,s,r});
 function latent(d,x,y){let h=ops[d.i](x,y);if(d.j>=0){let z=d.s?y:x;h=d.r?ops[d.j](z,h):ops[d.j](h,z)}return h}
 const key=a=>a.join(","),bank=[],seen=new Map();
 for(const d of H)for(let g=0;g<6;g++){const a=grid.map(([x,y])=>G[g](latent(d,x,y),x,y)),k=key(a);if(seen.has(k))bank[seen.get(k)].families.add(g);else{seen.set(k,bank.length);bank.push({a,families:new Set([g])})}}
 const all=bank.map((_,i)=>i),train=[],held=[],ood=[],used=new Set(),r=rng(160061);
 function draw(fs,n,dest){for(const f of fs){const eligible=sh(all.filter(i=>bank[i].families.has(f)&&[...bank[i].families].every(g=>fs.includes(g))&&!used.has(i)),r);for(const i of eligible.slice(0,n)){used.add(i);dest.push({family:f,id:i,truth:bank[i].a})}}}
 draw([0,1,3],16,train);draw([2,4,5],32,held);
 for(let tries=0;ood.length<24&&tries<2000;tries++){const d=H[6+Math.floor(r()*(H.length-6))],o=Math.floor(r()*6),g=Math.floor(r()*6),side=r()<.5,a=grid.map(([x,y])=>G[g](ops[o](latent(d,x,y),side?y:x),x,y)),k=key(a);if(!seen.has(k)&&!ood.some(z=>key(z.truth)===k))ood.push({family:"OOD",id:-1,truth:a})}
 sh(train,r);const heldTasks=sh(held,r);
 const rows=[];let replay=0;
 for(const row of primary.rows.filter(x=>x.mode==="sample-entropy")){
  const t=row.split==="held"?heldTasks[row.seed-1602000]:ood[row.seed-1603000];
  if(t.id!==row.target||t.family!==row.family)throw Error("target mismatch");
  const s=all.filter(i=>row.chosen.every(q=>bank[i].a[q]===t.truth[q]));
  if(s.length!==row.remaining||(s.length===1&&ids.every(q=>bank[s[0]].a[q]===t.truth[q]))!==row.fullExact)throw Error("replay mismatch");
  replay++;
  if(s.length!==1)continue;
  const pool=sh(ids,rng(row.seed)).slice(0,64),avail=pool.filter(q=>!row.chosen.includes(q)),a=bank[s[0]].a;
  const diff=avail.filter(q=>a[q]!==t.truth[q]).length;
  const audits=sh(avail,rng(row.seed+700013)).slice(0,8);
  const first=audits.findIndex(q=>a[q]!==t.truth[q]);
  const byBudget=[0,1,2,4,8].map(k=>{let prob=1;for(let j=0;j<k;j++)prob*=Math.max(0,(avail.length-diff-j)/(avail.length-j));return {k,accepted:first<0||first>=k,additional:first<0?k:Math.min(k,first+1),missProbability:prob}});
  rows.push({split:row.split,seed:row.seed,baseQueries:row.queries,candidate:s[0],fullExact:row.fullExact,available:avail.length,disagreements:diff,audits,firstMismatch:first,byBudget});
 }
 let summary=[];
 for(const split of ["held","OOD"]){const base=primary.rows.filter(x=>x.mode==="sample-entropy"&&x.split===split), rr=rows.filter(x=>x.split===split);
 for(let k of [0,1,2,4,8]){let q=rr.map(x=>({x,b:x.byBudget.find(b=>b.k===k)}));summary.push({split,k,n:base.length,accepted:q.filter(z=>z.b.accepted).length,trueCertificates:q.filter(z=>z.b.accepted&&z.x.fullExact).length,falseCertificates:q.filter(z=>z.b.accepted&&!z.x.fullExact).length,baseQueries:base.reduce((s,x)=>s+x.queries,0),additionalQueries:q.reduce((s,z)=>s+z.b.additional,0),expectedFalseCertificates:q.filter(z=>!z.x.fullExact).reduce((s,z)=>s+z.b.missProbability,0),undetectableFalseCertificates:q.filter(z=>!z.x.fullExact&&z.x.disagreements===0).length})}}
 return {replay,summary,rows};
}
console.log(JSON.stringify(auditB16(require("./results.json")),null,2));
