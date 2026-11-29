// Continuation of actual PR68 ridge heads on fresh token rows.
function run(C,w,prev,id){
 const start=Date.now(),p=C.panels03(),used=new Set([...p.train,...p.cal,...p.exam].map(r=>r.t.join(','))),all=C.allRows();let seed=50219;
 function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
 function shuffle(a){a=a.filter(r=>!used.has(r.t.join(',')));for(let i=a.length-1;i>0;i--){let j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const fam=shuffle(all.fam),un=shuffle(all.un),rows=[...fam.slice(0,384),...un.slice(0,128)],N=rows.length;
 const avg=a=>a.reduce((s,v)=>s+v,0)/a.length, dot=(a,b)=>a.reduce((s,v,j)=>s+v*b[j],0),clip=x=>Math.max(-4,Math.min(4,x)),ids=(s,n)=>Array.from({length:n},(_,i)=>s+i);
 function features(r){let v=C.baseState(w,r);return {x:Array.from(v.r,(a,j)=>(a-prev.normalization[j].mu)/prev.normalization[j].sd),old:C.argmax(v.old)}}
 const pb=prev.fits.filter(f=>f.tag.startsWith('primitive')).map(f=>f.b),sb=prev.fits.filter(f=>f.tag.startsWith('sham')).map(f=>f.b);
 function prior(x,arm){let a=[...x,1],bs=arm==='sham'?sb:pb,s=bs.map(b=>dot(a,b)),z=clip(s[0])*clip(s[1]),q=prev.extraNormalization[arm],g=[...x,(z-q.mu)/q.sd,1];return {primitive:s,outputs:prev.ends[arm].map(b=>dot(g,b))}}
 const check=p.exam.map(features),oldChanges=check.filter((r,i)=>r.old!==prev.old.exam[i]).length;let primitiveError=0,downstreamError=0;
 for(let i=0;i<128;i++){const q=prior(check[i].x,'reuse');for(let k=0;k<2;k++)primitiveError=Math.max(primitiveError,Math.abs(q.primitive[k]-prev.primitive[k].exam[i]));for(let arm of ['reuse','sham'])for(let k=0;k<3;k++){const expected=prev.records.find(r=>r.arm===arm&&r.k===k+2&&r.n===32).exam[i];downstreamError=Math.max(downstreamError,Math.abs(prior(check[i].x,arm).outputs[k]-expected))}}
 if(oldChanges||primitiveError>1e-10||downstreamError>1e-10)throw Error('historical reload mismatch '+id+' '+oldChanges+' '+primitiveError+' '+downstreamError);
 const fs=rows.map(features),X=fs.map(q=>q.x),P=X.map(x=>prior(x,'reuse')),S=X.map(x=>prior(x,'sham'));
 const labels=rows.map(r=>{let t=r.t,rev=t[1]>=16,M=(rev?t[3]:t[0])*[1,5,8][(rev?t[4]:t[1])-13]%13,A=(rev?t[0]:t[3])*[1,2,7][(rev?t[1]:t[4])-16]%13,S=[1,11,6][t[6]-19],a=M%2===1,b=A%2===1,u=(a!==b)&&S===1;return [u?1:-1,(u!==(a&&b))?1:-1,M>A?1:-1]});
 function norm(v){const a=v.slice(0,192),mu=avg(a),sd=Math.max(1e-8,Math.sqrt(avg(a.map(x=>(x-mu)**2))));return {mu,sd,v:v.map(x=>(x-mu)/sd)}}
 function bank(a,b){a=a.map(clip);b=b.map(clip);let ns=[norm(a),norm(b),norm(a.map((v,i)=>v*b[i]))];return {F:X.map((x,i)=>[...x,...ns.map(q=>q.v[i]),1]),norm:ns.map(({mu,sd})=>({mu,sd}))}}
 const zero={F:X.map(x=>[...x,0,0,0,1]),norm:[]},dirs=Array.from({length:8},()=>Array.from({length:2},()=>Array.from({length:64},()=>rand()<.5?-.125:.125))),generic=dirs.map(d=>bank(X.map(x=>dot(x,d[0])),X.map(x=>dot(x,d[1]))));
 let fitCalls=0,fitLabels=0;
 function ridge(F,ii,y){let d=68,A=Array.from({length:d},(_,i)=>Array.from({length:d+1},(_,j)=>Number(i===j)));fitCalls++;fitLabels+=ii.length;
 for(let k of ii){let x=F[k];for(let i=0;i<d;i++){for(let j=0;j<d;j++)A[i][j]+=x[i]*x[j];A[i][d]+=x[i]*y[k]}}
 for(let i=0;i<d;i++){let q=i;for(let j=i+1;j<d;j++)if(Math.abs(A[j][i])>Math.abs(A[q][i]))q=j;[A[i],A[q]]=[A[q],A[i]];let s=A[i][i];if(!Number.isFinite(s)||Math.abs(s)<1e-14)throw Error('ridge');for(let k=i;k<=d;k++)A[i][k]/=s;for(let j=0;j<d;j++)if(j!==i){let v=A[j][i];for(let k=i;k<=d;k++)A[j][k]-=v*A[i][k]}}
 return A.map(r=>r[d])}
 function metric(v,y,s,e){let pos=0,neg=0,tp=0,tn=0,mse=0;for(let i=s;i<e;i++){let a=y[i]>0,b=v[i]>=0;if(a){pos++;tp+=Number(b)}else{neg++;tn+=Number(!b)}mse+=(v[i]-y[i])**2}return {pos,neg,tp,tn,accuracy:(tp+tn)/(e-s),balanced:(tp/pos+tn/neg)/2,mse:mse/(e-s)}}
 const met=(v,y)=>({cal:metric(v,y,192,256),fam:metric(v,y,256,384),un:metric(v,y,384,512),exam:metric(v,y,256,512)});
 const rec=[],end={},route={};
 for(let k=0;k<3;k++){
  let y=labels.map(x=>x[k]);if(k===0){route.history=bank(P.map(q=>q.outputs[0]),P.map(q=>q.outputs[2]));route.alternative=bank(S.map(q=>q.outputs[0]),S.map(q=>q.outputs[2]));route.primitive=bank(P.map(q=>-clip(q.primitive[0])*clip(q.primitive[1])),P.map(q=>q.outputs[2]))}
  if(k===1){route.history=bank(end.history.pred,P.map(q=>q.outputs[1]));route.alternative=bank(end.alternative.pred,S.map(q=>q.outputs[1]));route.primitive=bank(end.primitive.pred,P.map(q=>Math.min(...q.primitive)))}
  for(let n of [32,64])for(let arm of ['zero','generic','history','alternative','primitive']){
   let candidates=arm==='generic'?generic:[arm==='zero'?zero:route[arm]],ii=ids(k*64,n),trials=candidates.map((q,j)=>{let b=ridge(q.F,ii,y),pred=q.F.map(x=>dot(x,b)),cal=metric(pred,y,192,256);return {j,b,pred,cal,norm:q.norm}}),best=trials.reduce((a,b)=>b.cal.balanced>a.cal.balanced?b:a),q=candidates[best.j],abl=best.pred.map((v,i)=>v-q.F[i].slice(64,67).reduce((a,x,j)=>a+x*best.b[64+j],0));
   rec.push({k:k+6,n,arm,j:best.j,metrics:met(best.pred,y),ablation:met(abl,y),exam:best.pred.slice(256),ablationExam:abl.slice(256),b:best.b,norm:best.norm,calCandidates:trials.map(t=>({j:t.j,cal:t.cal,b:t.b,norm:t.norm}))});
   if(n===64)end[arm]=best;
  }
 }
 let recheck=p.exam.map(features),oldAfter=recheck.filter((r,i)=>r.old!==check[i].old).length,primitiveAfter=0,downstreamAfter=0;
 for(let i=0;i<128;i++)for(let arm of ['reuse','sham']){let a=prior(recheck[i].x,arm),b=prior(check[i].x,arm);for(let j=0;j<2;j++)primitiveAfter=Math.max(primitiveAfter,Math.abs(a.primitive[j]-b.primitive[j]));for(let j=0;j<3;j++)downstreamAfter=Math.max(downstreamAfter,Math.abs(a.outputs[j]-b.outputs[j]))}
 return {id,ms:Date.now()-start,forwardRows:N+256,fitCalls,fitLabels,oldChanges,primitiveError,downstreamError,oldAfter,primitiveAfter,downstreamAfter,priorBlob:prev.parentBlob,oldExam:fs.slice(256).map(r=>r.old),examTokens:rows.slice(256).map(r=>r.t),examLabels:labels.slice(256),trainTokens:rows.slice(0,192).map(r=>r.t),calTokens:rows.slice(192,256).map(r=>r.t),dirs,records:rec};
}
if(typeof module!=='undefined')module.exports={run};