"use strict";
function runB16(){
 const p=13,N=169,mod=x=>(x%p+p)%p,grid=Array.from({length:N},(_,i)=>[Math.floor(i/p),i%p]);
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const ids=Array.from({length:N},(_,i)=>i), H=[];
 for(let i=0;i<6;i++)H.push({i,j:-1,s:0,r:0});
 for(let i=0;i<6;i++)for(let j=0;j<6;j++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)H.push({i,j,s,r});
 function latent(d,x,y){let h=ops[d.i](x,y);if(d.j>=0){let z=d.s?y:x;h=d.r?ops[d.j](z,h):ops[d.j](h,z)}return h}
 const key=a=>a.join(",");
 const bank=[], seen=new Map();let offlineCalls=0;
 for(const d of H)for(let g=0;g<6;g++){const a=grid.map(([x,y])=>{offlineCalls+=d.j<0?2:3;return G[g](latent(d,x,y),x,y)});const k=key(a);if(seen.has(k)){bank[seen.get(k)].families.add(g)}else{seen.set(k,bank.length);bank.push({a,families:new Set([g])})}}
 const all=bank.map((_,i)=>i), trainF=[0,1,3],heldF=[2,4,5];
 const train=[],held=[],ood=[],used=new Set();
 const r=rng(160061);
 // Only families exclusive to one split; enforce distinct sampled truth tables globally.
 function draw(families,n,dest){for(const f of families){const eligible=sh(all.filter(i=>bank[i].families.has(f)&&[...bank[i].families].every(g=>families.includes(g))&&!used.has(i)),r);for(const i of eligible.slice(0,n)){used.add(i);dest.push({family:f,id:i,truth:bank[i].a})}}}
 draw(trainF,16,train);draw(heldF,32,held);
 for(let tries=0;ood.length<24&&tries<2000;tries++){const d=H[6+Math.floor(r()*(H.length-6))],o=Math.floor(r()*6),g=Math.floor(r()*6),side=r()<.5;const a=grid.map(([x,y])=>G[g](ops[o](latent(d,x,y),side?y:x),x,y));let k=key(a);if(!seen.has(k)&&!ood.some(z=>key(z.truth)===k))ood.push({family:"OOD",id:-1,truth:a})}
 const trainTasks=sh(train,r),heldTasks=sh(held,r);
 function stats(s,q,c){let b=Array(p).fill(0);for(const i of s){b[bank[i].a[q]]++;if(c)c.reads++}let en=0,distinct=0,max=0;for(const z of b)if(z){let v=z/s.length;en-=v*Math.log(v);distinct++;max=Math.max(max,v)}return [en,distinct,max]}
 const staticEn=ids.map(q=>stats(all,q,null)[0]); const staticReads=all.length*N;
 const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
 function sample(s,r){let a=s.slice();for(let k=0;k<Math.min(16,a.length);k++){let j=k+Math.floor(r()*(a.length-k));[a[k],a[j]]=[a[j],a[k]]}return a.slice(0,16)}
 function feature(z,q,n){let [x,y]=grid[q];return [1,z[0]/Math.log(p),z[1]/p,z[2],x/12,y/12,Math.abs(x-y)/12,x===y?1:0,Math.log(n)/Math.log(bank.length),y===0?1:0]}
 const modes=["random","static","sample-entropy","exact-entropy","learned-frozen","hybrid-frozen","learned-reset-online","learned-continued","learned-zero-frozen"];
 function trial(task,seed,mode,w,learn){
  const pool=sh(ids,rng(seed)).slice(0,64), exam=ids.filter(i=>!pool.includes(i)), chosen=[],counts=[], c={reads:0,scores:0,features:0,updates:0,sampledSurvivorCopies:0,queries:0};let s=all.slice();
  for(let t=0;t<10&&s.length>1;t++){
   const qs=sh(pool,rng(seed+997*(t+1))).filter(q=>!chosen.includes(q)).slice(0,12);
   const isLearn=mode.startsWith("learned")||mode.startsWith("hybrid");
   let sam=null;if(mode==="sample-entropy"||isLearn){sam=sample(s,rng(seed+11117*(t+1)));c.sampledSurvivorCopies+=s.length}
   let best=-Infinity,q=qs[0],fbest=null;
   for(const k of qs){let z=null,f=null,score=0;if(mode==="random")break;
    if(mode==="static")score=staticEn[k];
    else if(mode==="exact-entropy")score=stats(s,k,c)[0];
    else{z=stats(sam,k,c);if(mode==="sample-entropy")score=z[0];else{f=feature(z,k,s.length);c.features++;c.scores++;score=dot(w,f);if(mode.startsWith("hybrid"))score+=z[0]/Math.log(p)}}
    if(score>best){best=score;q=k;fbest=f}
   }
   const old=s.length,y=task.truth[q];s=s.filter(i=>{c.reads++;return bank[i].a[q]===y});chosen.push(q);counts.push(s.length);c.queries++;
   if(learn&&fbest){let target=Math.min(1,Math.log(old/Math.max(1,s.length))/Math.log(old)),err=target-dot(w,fbest);for(let i=0;i<w.length;i++)w[i]+=.08*err*fbest[i];c.updates++}
  }
  const accepted=s.length===1,exact=accepted&&exam.every(q=>bank[s[0]].a[q]===task.truth[q]), fullExact=accepted&&ids.every(q=>bank[s[0]].a[q]===task.truth[q]);
  return {mode,family:task.family,target:task.id,seed,accepted,exact,fullExact,empty:s.length===0,remaining:s.length,chosen,counts,...c};
 }
 let lw=Array(10).fill(0),hw=Array(10).fill(0),training=[];
 trainTasks.forEach((task,i)=>{training.push(trial(task,1601000+i,"learned-frozen",lw,true));training.push(trial(task,1601000+i,"hybrid-frozen",hw,true))});
 let states={"learned-frozen":lw.slice(),"hybrid-frozen":hw.slice(),"learned-reset-online":Array(10).fill(0),"learned-continued":lw.slice(),"learned-zero-frozen":Array(10).fill(0)};
 let rows=[];
 heldTasks.forEach((task,i)=>{for(const m of modes){let z=trial(task,1602000+i,m,states[m],m==="learned-reset-online"||m==="learned-continued");rows.push({...z,split:"held"})}});
 const os={"learned-frozen":lw.slice(),"hybrid-frozen":hw.slice(),"learned-reset-online":Array(10).fill(0),"learned-continued":lw.slice(),"learned-zero-frozen":Array(10).fill(0)};
 ood.forEach((task,i)=>{for(const m of modes){let z=trial(task,1603000+i,m,os[m],false);rows.push({...z,split:"OOD"})}});
 function summarize(a){let sum=k=>a.reduce((s,x)=>s+Number(x[k]),0);return {n:a.length,accepted:sum("accepted"),exact:sum("exact"),fullExact:sum("fullExact"),falseAccept:sum("accepted")-sum("fullExact"),empty:sum("empty"),queries:sum("queries"),reads:sum("reads"),scores:sum("scores"),features:sum("features"),updates:sum("updates"),sampledSurvivorCopies:sum("sampledSurvivorCopies")}}
 let summary=[];for(const split of ["held","OOD"])for(const mode of modes){const a=rows.filter(x=>x.split===split&&x.mode===mode);summary.push({split,mode,...summarize(a)});if(split==="held")for(const family of heldF)summary.push({split:"held-family",family,mode,...summarize(a.filter(x=>x.family===family))})}
 return {protocol:{syntaxCount:900,uniqueTables:bank.length,trainCount:train.length,heldCount:held.length,oodCount:ood.length,trainFamilies:trainF.map(f=>[f,train.filter(x=>x.family===f).length]),heldFamilies:heldF.map(f=>[f,held.filter(x=>x.family===f).length]),tableBytesUint8:bank.length*N,offlinePrimitiveInvocations:offlineCalls,staticReads,queryLimit:10,shortlist:12,sampleSize:16,learnedScalars:10},trainingSummary:["learned-frozen","hybrid-frozen"].map(mode=>({mode,...summarize(training.filter(x=>x.mode===mode))})),trainedWeights:{learned:lw,hybrid:hw},finalWeights:states,summary,training,rows};
}
console.log(JSON.stringify(runB16(),null,2));
