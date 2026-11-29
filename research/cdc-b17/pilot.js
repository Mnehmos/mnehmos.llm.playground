"use strict";
function runB17(){
 const P=13,N=169,mod=x=>(x%13+13)%13,grid=Array.from({length:N},(_,i)=>[Math.floor(i/13),i%13]);
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const ids=Array.from({length:N},(_,i)=>i),H=[],T=[];
 for(let i=0;i<6;i++)H.push({i,j:-1,s:0,r:0});
 for(let i=0;i<6;i++)for(let j=0;j<6;j++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)H.push({i,j,s,r});
 for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)for(let g=0;g<6;g++)T.push({o,s,r,g});
 const hi=H.map((_,i)=>i),ti=T.map((_,i)=>i),bi=Array.from({length:900},(_,i)=>i);
 function apply(o,s,r,h,x,y){const z=s?y:x;return r?ops[o](z,h):ops[o](h,z)}
 function value(hid,tid,bg,k,c,extra){const [x,y]=grid[k],h=H[hid];let z=ops[h.i](x,y);if(c)c.calls++;
 if(h.j>=0){z=apply(h.j,h.s,h.r,z,x,y);if(c)c.calls++}
 if(tid>=0){const t=T[tid];z=apply(t.o,t.s,t.r,z,x,y);if(c)c.calls++;bg=t.g}
 if(extra){z=apply(extra.o,extra.s,extra.r,z,x,y);if(c)c.calls++}
 if(c)c.calls++;return G[bg](z,x,y)}
 const key=a=>a.join(","),offline={calls:0,tables:0};
 function table(h,t,g,extra){offline.tables++;return ids.map(k=>value(h,t,g,k,offline,extra))}
 const baseSet=new Set(),expandedSet=new Set(),templateOptions=T.map(()=>[]);
 for(let h of hi)for(let g=0;g<6;g++)baseSet.add(key(table(h,-1,g)));
 for(let t of ti)for(let h of hi){const a=table(h,t,0),k=key(a);expandedSet.add(k);if(!baseSet.has(k))templateOptions[t].push({h,t,k})}
 const good=ti.filter(t=>new Set(templateOptions[t].map(x=>x.k)).size>=3);
 const modes=["base-only","eager-bounded","cold-triggered","persistent-counts","learned-ranker","hybrid","full-cap-cold"];
 const rows=[],states=[],targets=[],r=rng(170017);
 const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
 function features(t,obs,mem){const a=T[t],f=Array(19).fill(0);f[0]=1;f[1+a.o]=1;f[7+a.g]=1;f[13]=a.s;f[14]=a.r;f[15]=Math.min(1,(mem.get(t)||0)/3);f[16]=new Set(obs).size/13;f[17]=obs.filter(z=>z===0).length/obs.length;f[18]=obs.filter(z=>z===2||z===9).length/obs.length;return f}
 function learn(w,f,y){const v=dot(w,f),p=1/(1+Math.exp(-Math.max(-30,Math.min(30,v))));for(let i=0;i<w.length;i++)w[i]+=.1*(y-p)*f[i]}
 function trial(task,seed,mode,st){
  const obs=sh(ids,rng(seed)).slice(0,12),ys=obs.map(k=>task.a[k]),exam=ids.filter(k=>!obs.includes(k));
  const c={calls:0,basePreviews:0,expansionPreviews:0,challengeRejects:0,firstEightPasses:0,templateScores:0,updates:0,templatesTried:0};
  let chosen=null,baseRejected=false;
  const fits=(h,t,g)=>{for(let i=0;i<8;i++)if(value(h,t,g,obs[i],c)!==ys[i])return false;c.firstEightPasses++;for(let i=8;i<12;i++)if(value(h,t,g,obs[i],c)!==ys[i]){c.challengeRejects++;return false}return true};
  function base(){for(const b of sh(bi,rng(seed+101))){c.basePreviews++;const h=Math.floor(b/6),g=b%6;if(fits(h,-1,g))return {h,t:-1,g}}baseRejected=true;return null}
  function expand(){
   const mem=mode==="persistent-counts"||mode==="hybrid",trained=mode==="learned-ranker"||mode==="hybrid",cap=mode==="full-cap-cold"?21600:2400;
   const order=sh(ti,rng(seed+202)).map((t,i)=>{let f=trained?features(t,ys,st.mem):null;let score=0;if(trained){score=dot(st.w,f);c.templateScores++}return {t,i,f,score,count:mem?(st.mem.get(t)||0):0}});
   order.sort((a,b)=>b.count-a.count||b.score-a.score||a.i-b.i);
   for(const item of order){if(c.expansionPreviews>=cap)break;const t=item.t;c.templatesTried++;let hit=null;
    for(const h of sh(hi,rng(seed+303+t*991))){if(c.expansionPreviews>=cap)break;c.expansionPreviews++;if(fits(h,t,0)){hit={h,t,g:T[t].g};break}}
    if(trained){learn(st.w,item.f,hit?1:0);c.updates++}
    if(hit){if(mem||trained)st.mem.set(t,(st.mem.get(t)||0)+1);return hit}
   }return null
  }
  if(mode==="eager-bounded"){chosen=expand();if(!chosen)chosen=base()}else{chosen=base();if(!chosen&&mode!=="base-only")chosen=expand()}
  const exact=!!chosen&&exam.every(k=>value(chosen.h,chosen.t,chosen.g,k)===task.a[k]);
  return {mode,accepted:!!chosen,exact,falseAccept:!!chosen&&!exact,baseRejected,expanded:!!chosen&&chosen.t>=0,templateMatch:!!chosen&&chosen.t===task.t,chosen,observations:12,memSize:st.mem.size,...c}
 }
 for(let s=0;s<48;s++){
  const chosenKeys=new Set(),families=sh(good,r).slice(0,2),tasks=[];
  for(let j=0;j<2;j++){
   const t=families[j],num=j===0?3:2;
   for(const o of sh(templateOptions[t],r)){if(chosenKeys.has(o.k))continue;chosenKeys.add(o.k);tasks.push({t,h:o.h,a:o.k.split(",").map(Number),kind:j===0?(tasks.length===0?"first":"related"):(tasks.length===3?"changed":"changed-related")});if(tasks.length===(j===0?3:5))break}
  }
  if(tasks.length!==5)throw Error("insufficient distinct targets");
  let outside=null;
  for(let a=0;a<10000&&!outside;a++){const h=Math.floor(r()*H.length),t=Math.floor(r()*T.length),extra={o:Math.floor(r()*6),s:r()<.5?0:1,r:r()<.5?0:1};const v=table(h,t,0,extra),k=key(v);if(!baseSet.has(k)&&!expandedSet.has(k)&&!chosenKeys.has(k))outside={t,h,a:v,kind:"outside",extra}}
  if(!outside)throw Error("outside generation failed");tasks.push(outside);
  const ss=Object.fromEntries(modes.map(m=>[m,{w:Array(19).fill(0),mem:new Map()}]));
  tasks.forEach((task,k)=>{const seed=171000+s*31+k;targets.push({curriculum:s,task:k,kind:task.kind,h:task.h,t:task.t,extra:task.extra||null,truth:task.a,seed});for(const mode of modes)rows.push({curriculum:s,task:k,kind:task.kind,...trial(task,seed,mode,ss[mode])})});
  states.push({curriculum:s,states:Object.fromEntries(modes.map(m=>[m,{w:ss[m].w,mem:[...ss[m].mem]}]))})
 }
 function sum(a){const z=k=>a.reduce((s,x)=>s+Number(x[k]),0);return {n:a.length,accepted:z("accepted"),exact:z("exact"),falseAccept:z("falseAccept"),baseRejected:z("baseRejected"),expanded:z("expanded"),templateMatch:z("templateMatch"),observations:z("observations"),basePreviews:z("basePreviews"),expansionPreviews:z("expansionPreviews"),calls:z("calls"),challengeRejects:z("challengeRejects"),templateScores:z("templateScores"),updates:z("updates"),templatesTried:z("templatesTried")}}
 const summary=[];for(const mode of modes)for(const group of ["all","in-expanded-bank","first","related","changed","changed-related","outside"]){const a=rows.filter(x=>x.mode===mode&&(group==="all"||group==="in-expanded-bank"&&x.kind!=="outside"||x.kind===group));summary.push({mode,group,...sum(a)})}
 return {protocol:{baseSyntax:900,baseUnique:baseSet.size,expansionSyntax:21600,expansionUnique:expandedSet.size,templates:144,eligibleTemplates:good.length,curricula:48,observations:12,exam:157,learnedScalars:19,offline},summary,rows,targets,states};
}
console.log(JSON.stringify(runB17(),null,2));
