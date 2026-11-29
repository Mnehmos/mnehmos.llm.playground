// U05 checkpoint 3. Requires exact PR63 core and PR68 raw states.
function run(C,w,P){
 const start=Date.now(),clip=x=>Math.max(-4,Math.min(4,x)),avg=a=>a.reduce((s,x)=>s+x,0)/a.length,dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 let p=C.panels03(),used=new Set([...p.train,...p.cal,...p.exam].map(r=>r.t.join(','))),all=C.allRows(),seed=650031;
 function rnd(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed}
 function shuffle(a){a=a.filter(r=>!used.has(r.t.join(',')));for(let i=a.length-1;i>0;i--){let j=rnd()%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
 const rows=[...shuffle(all.fam).slice(0,96),...shuffle(all.un).slice(0,64)];
 const prim=P.fits.filter(f=>f.tag.startsWith('primitive')).map(f=>f.b),ends=P.ends.reuse,norm=P.normalization,en=P.extraNormalization.reuse;
 if(prim.length!==2||ends.length!==3||norm.length!==64)throw Error('prior state invalid');
 function state(r){let z=C.baseState(w,r),x=Array.from(z.r,(v,i)=>(v-norm[i].mu)/norm[i].sd),u=dot([...x,1],prim[0]),v=dot([...x,1],prim[1]),a=(clip(u)*clip(v)-en.mu)/en.sd,prior=ends.map(b=>dot([...x,a,1],b));return {x,u,v,prior,old:C.argmax(z.old)}}
 let before=p.exam.map(state),X=rows.map(state);
 // Random signs generated from high bit of LCG, not its alternating low bit.
 let signs=Array.from({length:4},()=>Array.from({length:2},()=>Array.from({length:64},()=>rnd()>=2147483648?1/8:-1/8)));
 let features={reuse:[X.map(q=>clip(q.u)*clip(q.v)),X.map(q=>clip(q.prior[0])**2),X.map(q=>clip(q.prior[1])*clip(q.u)),X.map(q=>clip(q.prior[1])*clip(q.v))],random:signs.map(([a,b])=>X.map(q=>clip(dot(q.x,a))*clip(dot(q.x,b)))),zero:[X.map(()=>0)]};
 let fn={};for(let [bank,fs] of Object.entries(features))fn[bank]=fs.map(f=>{let mu=avg(f.slice(0,16)),sd=Math.max(1e-8,Math.sqrt(avg(f.slice(0,16).map(v=>(v-mu)**2))));return {mu,sd,F:X.map((q,i)=>[...q.x,(f[i]-mu)/sd,1])}});
 const labels=rows.map(r=>{let t=r.t,rev=t[1]>=16,m=rev?t[3]:t[0],mu=(rev?t[4]:t[1])-13,a=rev?t[0]:t[3],au=(rev?t[1]:t[4])-16,M=m*[1,5,8][mu]%13,A=a*[1,2,7][au]%13;return [M%2===A%2,!(M%2)||!!(A%2),!!((M+A)%13%2),M>A].map(v=>v?1:-1)});
 function ridge(F,Y){let d=66,A=Array.from({length:d},(_,i)=>Array.from({length:d+1},(_,j)=>i===j?1:0));for(let k=0;k<16;k++)for(let i=0;i<d;i++){for(let j=0;j<d;j++)A[i][j]+=F[k][i]*F[k][j];A[i][d]+=F[k][i]*Y[k]}
 for(let i=0;i<d;i++){let q=i;for(let j=i+1;j<d;j++)if(Math.abs(A[j][i])>Math.abs(A[q][i]))q=j;[A[i],A[q]]=[A[q],A[i]];let s=A[i][i];if(!Number.isFinite(s)||Math.abs(s)<1e-14)throw Error('pivot');for(let k=i;k<=d;k++)A[i][k]/=s;for(let j=0;j<d;j++)if(j!==i){let v=A[j][i];for(let k=i;k<=d;k++)A[j][k]-=v*A[i][k]}}
 return A.map(r=>r[d])}
 function metrics(pred,y,s,e){return {correct:pred.slice(s,e).reduce((a,x,i)=>a+Number((x>=0)===(y[i+s]>=0)),0),n:e-s,mse:avg(pred.slice(s,e).map((v,i)=>(v-y[i+s])**2))}}
 let records=[];for(let k=0;k<4;k++){let y=labels.map(x=>x[k]);for(let [bank,fs] of Object.entries(fn)){let candidates=fs.map(({F,mu,sd},i)=>{let b=ridge(F,y),pred=F.map(x=>dot(x,b));return {i,b,mu,sd,cal:metrics(pred,y,16,32),familiar:metrics(pred,y,32,96),unseen:metrics(pred,y,96,160),pred}});let selected=candidates.reduce((a,b)=>b.cal.mse<a.cal.mse?b:a).i,oracle=candidates.reduce((a,b)=>b.familiar.mse+b.unseen.mse<a.familiar.mse+a.unseen.mse?b:a).i;records.push({k,bank,selected,oracle,candidates})}}
 let after=p.exam.map(state),retention=before.reduce((n,q,i)=>n+Number(q.old!==after[i].old)+Number(q.u!==after[i].u)+Number(q.v!==after[i].v)+q.prior.reduce((a,v,j)=>a+Number(v!==after[i].prior[j]),0),0);
 let historical=before.reduce((n,q,i)=>n+Number(q.old!==P.old.exam[i])+Number(q.u!==P.primitive[0].exam[i])+Number(q.v!==P.primitive[1].exam[i])+q.prior.reduce((a,v,j)=>a+Number(v!==P.records.find(r=>r.arm==='reuse'&&r.k===j+2&&r.n===32).exam[i]),0),0);
 return {id:P.id,ms:Date.now()-start,forwardRows:416,fitCount:36,fitLabels:576,selectionLabelSlots:128,distinctTaskLabels:128,retention,historical,signs,rows:rows.map(r=>r.t),labels,records};
}
if(typeof module!=='undefined')module.exports={run};