function replay(Hs){
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
 const corr=(a,b)=>{let x=mean(a),y=mean(b),n=0,u=0,v=0;for(let i=0;i<a.length;i++){let p=a[i]-x,q=b[i]-y;n+=p*q;u+=p*p;v+=q*q}return u*v>0?n/Math.sqrt(u*v):0};
 const ids=Array.from({length:16},(_,i)=>i+1),delta=(a,b)=>a.reduce((s,v,i)=>s+(v-b[i])**2,0);
 const ctx=[],folds=[];
 for(let H of Hs){
 const canon=H.rows.slice(0,32).map(t=>{let rev=t[1]>=16,m=rev?t[3]:t[0],mu=(rev?t[4]:t[1])-13,a=rev?t[0]:t[3],au=(rev?t[1]:t[4])-16,M=m*[1,5,8][mu]%13,A=a*[1,2,7][au]%13,S=[1,11,6][t[6]-19];return [M,A,S,Math.abs(M-A),(M*A)%13,M%2,A%2]});
 for(let r of H.records){
 let y=H.labels.slice(0,32).map(row=>row[r.k]),descriptor=[mean(y),...Array.from({length:7},(_,j)=>corr(y,canon.map(row=>row[j])))];
 let ex=r.policies.exhaustive,trace=ex.trace.slice().sort((a,b)=>a.i-b.i);
 if(trace.length!==17||trace.some((t,i)=>!t.complete||t.i!==i||t.n!==64||!Number.isFinite(t.lower)))throw Error("incomplete archive");
 let scores=trace.map(t=>t.lower),g=trace.map(t=>t.g),gain=scores.map(s=>scores[0]-s),held={};
 for(let p of Object.values(r.policies)){let i=p.chosen.i;if(held[i]&&Math.abs(held[i].mse-p.held.mse)>1e-10)throw Error("held replay mismatch");held[i]=p.held}
 let optimal=[0,...ids].sort((a,b)=>scores[a]-scores[b]||a-b)[0];if(optimal!==ex.chosen.i||Math.abs(scores[optimal]-ex.score)>1e-10)throw Error("exhaustive archive mismatch");
 ctx.push({id:H.id,k:r.k,descriptor,scores,g,gain,held,optimal});
 }}
 if(ctx.length!==24)throw Error("unexpected context count");
 for(let C of ctx){
 let history=ctx.filter(h=>h.id===C.id&&h.k!==C.k);
 if(history.length!==7)throw Error("fold leakage or missing history");
 let weights=history.map(h=>Math.exp(-delta(C.descriptor,h.descriptor)/.5)),ws=weights.reduce((s,v)=>s+v,0);
 let stat=ids.map(i=>mean(history.map(h=>h.gain[i]))),pred=ids.map(i=>history.reduce((s,h,j)=>s+weights[j]*h.gain[i],0)/ws);
 let rank=a=>ids.slice().sort((i,j)=>a[j-1]-a[i-1]||i-j),sr=rank(stat),cr=rank(pred),tr=ids.slice().sort((i,j)=>C.g[j]-C.g[i]||i-j);
 let choices={};
 function score(name,preview,trial){let chosen=[0,...trial].sort((a,b)=>C.scores[a]-C.scores[b]||a-b)[0],held=C.held[chosen]??null,base=C.held[0];choices[name]={chosen,preview,trial,calRegret:C.scores[chosen]-C.scores[C.optimal],calGain:C.gain[chosen],exact:chosen===C.optimal,held,heldDelta:held?held.mse-base.mse:null}}
 score("exhaustive",ids,ids);score("fixedArchive4",ids.slice(0,4),ids.slice(0,4));score("fixedRandom4",ids.slice(8,12),ids.slice(8,12));
 for(let [name,r] of [["static",sr],["contextual",cr]])for(let n of [4,8])score(name+n,r.slice(0,n),r.slice(0,n));
 score("mathPreview4",ids,tr.slice(0,4));let p8=cr.slice(0,8);score("contextPreview4",p8,p8.slice().sort((i,j)=>C.g[j]-C.g[i]||i-j).slice(0,4));
 let n=4,escalation=[];while(n<16){let tried=cr.slice(0,n),current=Math.max(0,...tried.map(i=>C.gain[i])),upper=Math.max(...cr.slice(n).flatMap(i=>history.map(h=>h.gain[i])));escalation.push({n,current,upper});if(upper<=current+.01)break;n+=4}
 score("adaptive",cr.slice(0,n),cr.slice(0,n));
 folds.push({origin:C.id,task:C.k,descriptor:C.descriptor,historyTasks:history.map(h=>h.k),weights,staticPred:stat,contextPred:pred,staticRank:sr,contextRank:cr,trainGainRank:tr,optimal:C.optimal,calScores:C.scores,trainGain:C.g,escalation,choices});
 }
 let summary={};for(let name of Object.keys(folds[0].choices)){let a=folds.map(f=>f.choices[name]),h=a.filter(c=>c.held!==null);summary[name]={contexts:a.length,exact:a.filter(c=>c.exact).length,previews:a.reduce((s,c)=>s+c.preview.length,0),optionalTrials:a.reduce((s,c)=>s+c.trial.length,0),materializations:a.reduce((s,c)=>s+c.trial.length+1,0),calibrationScores:a.reduce((s,c)=>s+64*(c.trial.length+1),0),meanRegret:mean(a.map(c=>c.calRegret)),maxRegret:Math.max(...a.map(c=>c.calRegret)),heldCoverage:h.length,coveredMeanMSE:h.length?mean(h.map(c=>c.held.mse)):null,coveredCorrect:h.reduce((s,c)=>s+c.held.correct,0),coveredHeldN:h.reduce((s,c)=>s+c.held.n,0),coveredHarm:h.filter(c=>c.heldDelta>1e-12).length,coveredImprove:h.filter(c=>c.heldDelta< -1e-12).length}}
 return {summary,folds,accounting:{historicalDistinctOptionalScores:24*16,teacherContextsPerFold:7,teacherOptionalScoresPerFold:7*16,foldCount:24,descriptorLabelRows:24*32,descriptorCorrelationPairs:24*7*32,nativeForwardRowsExecuted:0,heldDataUsedForSelection:false}};
}
if(typeof module!=='undefined')module.exports={replay};
