"use strict";
function runB15Pilot(){
  // Standalone bounded grammar pilot. No B14 weights or native checkpoint access.
  const mod=x=>((x%13)+13)%13;
  const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
  const H=[];
  for(let i=0;i<6;i++)H.push({inner:i,outer:-1,side:0,reverse:0});
  for(let i=0;i<6;i++)for(let j=0;j<6;j++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)H.push({inner:i,outer:j,side:s,reverse:r});
  const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
  const grid=Array.from({length:169},(_,k)=>[Math.floor(k/13),k%13]);
  const C=H.flatMap((_,h)=>G.map((_,g)=>({h,g})));
  function value(c,k,cost){
    const [x,y]=grid[k], d=H[c.h];let h=ops[d.inner](x,y);
    if(cost)cost.ops++;
    if(d.outer>=0){const z=d.side?y:x;h=d.reverse?ops[d.outer](z,h):ops[d.outer](h,z);if(cost)cost.ops++;}
    if(cost)cost.ops++; // one consumer invocation, not FLOPs
    return G[c.g](h,x,y);
  }
  function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296;};}
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  function feature(c,mem){const d=H[c.h],f=Array(10).fill(0);f[0]=1;f[1]=d.outer>=0?1:0;f[2+(d.outer<0?d.inner:d.outer)]=1;f[8]=mem.has(c.h)?1:0;f[9]=(mem.get(c.h)||0)/4;return f;}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  function update(w,f,y){const p=1/(1+Math.exp(-dot(w,f)));for(let i=0;i<w.length;i++)w[i]+=.1*(y-p)*f[i];}
  const arms=["cold","programmed-reuse","trained-ranker","hybrid"];
  const rows=[];
  for(let seed=1;seed<=48;seed++){
    const r=rng(51000+seed), h=6+Math.floor(r()*(H.length-6)), h2=6+Math.floor(r()*(H.length-6));
    const tasks=[{h,g:1},{h,g:4},{h,g:5},{h:h2,g:2}];
    const states=arms.map(()=>({w:Array(10).fill(0),mem:new Map()}));
    for(let t=0;t<4;t++){
      const truth=tasks[t], panel=shuffle(grid.map((_,k)=>k),r), obs=panel.slice(0,10), exam=panel.slice(10), labels=obs.map(k=>value(truth,k));
      const order=shuffle(C.map((_,i)=>i),r);
      // Exhaustive diagnostic is computed separately and never used for selection or learning.
      const survivors=C.filter(c=>obs.every((k,i)=>value(c,k)===labels[i]));
      const exactSurvivors=survivors.filter(c=>exam.every(k=>value(c,k)===value(truth,k))).length;
      for(let a=0;a<arms.length;a++){
        const arm=arms[a], st=states[a], cost={ops:0,previews:0,score_evals:0,updates:0};
        const learned=a>=2, reuse=a===1||a===3;
        const candidates=order.map((idx,i)=>{
          const c=C[idx];let f=learned?feature(c,st.mem):null;
          let score=0;if(learned){score=dot(st.w,f);cost.score_evals++;}
          return {idx,i,f,score,priority:reuse&&st.mem.has(c.h)?1:0};
        }).sort((a,b)=>b.priority-a.priority||b.score-a.score||a.i-b.i);
        let chosen=null, chosenFeature=null, neg=[];
        for(const p of candidates.slice(0,200)){
          cost.previews++;const c=C[p.idx];
          if(obs.every((k,i)=>value(c,k,cost)===labels[i])){chosen=c;chosenFeature=p.f;break;}
          if(learned)neg.push(p.f);
        }
        const exact=chosen!==null&&exam.every(k=>value(chosen,k)===value(truth,k));
        if(learned){
          // Train from observable accept/reject feedback only, never from the exam or target expression.
          for(const f of neg){update(st.w,f,0);cost.updates++;}
          if(chosen){update(st.w,chosenFeature,1);cost.updates++;}
        }
        if(chosen)st.mem.set(chosen.h,(st.mem.get(chosen.h)||0)+1);
        rows.push({seed,task:t,arm,accepted:!!chosen,exact,observations:10,...cost,survivors:survivors.length,exactSurvivors,latentRecovered:chosen?chosen.h===truth.h:false});
      }
    }
  }
  const summary=[];
  for(const arm of arms)for(const group of ["all","initial","related","unrelated"]){
    const a=rows.filter(x=>x.arm===arm&&(group==="all"||group==="initial"&&x.task===0||group==="related"&&(x.task===1||x.task===2)||group==="unrelated"&&x.task===3));
    const sum=k=>a.reduce((s,x)=>s+Number(x[k]),0);
    summary.push({arm,group,n:a.length,accepted:sum("accepted"),exact:sum("exact"),previews:sum("previews"),primitive_invocations:sum("ops"),scores:sum("score_evals"),updates:sum("updates"),observations:sum("observations")});
  }
  const diagnostics=rows.filter(x=>x.arm==="cold");
  const ambiguity=diagnostics.filter(x=>x.exactSurvivors<x.survivors).length;
  // Numerical horizon witness: one perturbed autonomous scalar recurrence; no claim about B14.
  const recurrence=[];
  for(const gain of [.99,1,1.01,1.05]){
    let a=Math.fround(0),b=Math.fround(1e-7);
    for(let t=1;t<=1024;t++){
      a=Math.fround(gain*a);b=Math.fround(gain*b);
      if([128,256,512,1024].includes(t))recurrence.push({gain,horizon:t,error:Math.abs(b-a)});
    }
  }
  return {protocol:{seed_count:48,tasks_per_seed:4,latent_candidates:H.length,candidate_programs:C.length,observations_per_task:10,exam_rows:159,preview_budget:200,learned_scalars:10,scope:"New grammar-bound pilot; no B14 access. All observations given before search. No independent custodian."},summary,ambiguity,recurrence,rows};
}
console.log(JSON.stringify(runB15Pilot(),null,2));
