// U05.5; pinned native core, PR68/78/83 external states.
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length,dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),clip=x=>Math.max(-4,Math.min(4,x)),mv=(A,x)=>A.map(r=>dot(r,x));
function inv(A){let n=A.length,B=A.map((r,i)=>[...r,...Array.from({length:n},(_,j)=>+(i===j))]);for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(B[j][i])>Math.abs(B[k][i]))k=j;[B[k],B[i]]=[B[i],B[k]];let s=B[i][i];if(!Number.isFinite(s)||Math.abs(s)<1e-14)throw Error('pivot');for(let j=i;j<2*n;j++)B[i][j]/=s;for(let k=0;k<n;k++)if(k!==i){let q=B[k][i];for(let j=i;j<2*n;j++)B[k][j]-=q*B[i][j]}}return B.map(r=>r.slice(n))}
function desc(id,i){return [1,+(i<=8),+(id==='T307'),+(id==='H6301'),((i-1)%8+1)/8]}
function learn(hist){let rows=[];for(let H of hist)for(let r of H.records)for(let c of r.cands.slice(1)){let i=c.i<=4?c.i:c.i+4; // old 4 reuse and 4 random indices map into first four positions per new bank
 // Rescale old index within its four-slot bank to the same [0,1] fractional position.
 let f=[1,+(c.i<=4),+(H.id==='T307'),+(H.id==='H6301'),((c.i-1)%4+1)/4];
 rows.push({id:H.id,k:r.k,i:c.i,f,target:r.cands[0].cal.mse-c.cal.mse-.02})}
 let A=Array.from({length:5},(_,i)=>Array.from({length:5},(_,j)=>+(i===j)+rows.reduce((s,r)=>s+r.f[i]*r.f[j],0))),b=Array.from({length:5},(_,i)=>rows.reduce((s,r)=>s+r.f[i]*r.target,0));return {coef:mv(inv(A),b),rows}}
function run(C,w,P,H,J,sib,hist){
 let start=Date.now(),p=C.panels03(),used=new Set([...p.train,...p.cal,...p.exam].map(r=>r.t.join(',')));for(let t of [...H.rows,...J.rows,...sib.trainTokens,...sib.calTokens,...sib.examTokens])used.add(t.join(','));
 let seed=650051;function rnd(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed}function shuffle(a){a=a.filter(r=>!used.has(r.t.join(',')));for(let i=a.length-1;i>0;i--){let j=rnd()%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
 let all=C.allRows(),rows=[...shuffle(all.fam).slice(0,176),...shuffle(all.un).slice(0,80)];
 let prim=P.fits.filter(f=>f.tag.startsWith('primitive')).map(f=>f.b),old=P.ends.reuse,en=P.extraNormalization.reuse;
 let hsel=Array.from({length:4},(_,k)=>{let r=H.records.find(r=>r.k===k&&r.bank==='reuse');return r.candidates[r.selected]});
 let jsel=J.records.map(r=>r.cands[r.decisions.exhaustive.chosen]);
 let cnt=()=>({featureTrain:0,featureCal:0,featureHeld:0,primitiveCalls:0,pr68HeadCalls:0,pr78HeadCalls:0,pr83HeadCalls:0,projectionDotCalls:0,previews:0,materializations:0,calScores:0,heldScores:0,trainLabelSlots:0,previewLabelSlots:0,baseAlphaMatvecs:1});
 function native(t){let z=C.baseState(w,{t});return {x:Array.from(z.r,(v,i)=>(v-P.normalization[i].mu)/P.normalization[i].sd),old:C.argmax(z.old)}}
 function primitive(x,k,c){c.primitiveCalls++;return dot([...x,1],prim[k])}
 function prior(x,k,c){c.pr68HeadCalls++;let u=primitive(x,0,c),v=primitive(x,1,c);return dot([...x,(clip(u)*clip(v)-en.mu)/en.sd,1],old[k])}
 function head78(x,k,c){c.pr78HeadCalls++;let a=hsel[k],f;switch(a.i){case 0:f=clip(primitive(x,0,c))*clip(primitive(x,1,c));break;case 1:f=clip(prior(x,0,c))**2;break;case 2:f=clip(prior(x,1,c))*clip(primitive(x,0,c));break;case 3:f=clip(prior(x,1,c))*clip(primitive(x,1,c));break;default:throw Error('head78')}
 return dot([...x,(f-a.mu)/a.sd,1],a.b)}
 function project(x,ab,c){c.projectionDotCalls+=2;return clip(dot(x,ab[0]))*clip(dot(x,ab[1]))}
 function head83(x,k,c){c.pr83HeadCalls++;let a=jsel[k],f=a.i===0?0:a.i<=4?clip(head78(x,a.i-1,c)):project(x,J.dirs[a.i-5],c);return dot(x,a.b.slice(0,64))+((f-a.mu)/a.sd)*a.b[64]+a.b[65]}
 function snapshot(){let c=cnt(),scores=J.rows.map(t=>{let q=native(t),x=q.x;return [q.old,...[0,1].map(k=>primitive(x,k,c)),...[0,1,2].map(k=>prior(x,k,c)),...[0,1,2,3].map(k=>head78(x,k,c)),...jsel.map((_,k)=>head83(x,k,c))]});return {scores,c}}
 let pre=snapshot(),histErr=0;for(let i=0;i<J.rows.length;i++)for(let k=0;k<8;k++)histErr=Math.max(histErr,Math.abs(pre.scores[i][10+k]-jsel[k].pred[i]));if(histErr>1e-9)throw Error('prior mismatch '+histErr);
 let X=rows.map(r=>native(r.t).x),F=X.map(x=>[...x,1]),tr=F.slice(0,32),K=tr.map((a,i)=>tr.map((b,j)=>dot(a,b)+ +(i===j))),Ki=inv(K),dirs=Array.from({length:8},()=>Array.from({length:2},()=>Array.from({length:64},()=>rnd()>=2147483648?1/8:-1/8)));
 let labels=rows.map(r=>{let t=r.t,rev=t[1]>=16,m=rev?t[3]:t[0],mu=(rev?t[4]:t[1])-13,a=rev?t[0]:t[3],au=(rev?t[1]:t[4])-16,M=m*[1,5,8][mu]%13,A=a*[1,2,7][au]%13,S=[1,11,6][t[6]-19];return [!!((M+A+S)%13%2),(M*A)%13>=6,(M%2===0)===(A>=6),S===1?M>A:M<A,Math.abs(M-A)%2===0&&M+A>=13,!!((M*M+A)%13%2),M>=A&&S!==1,M+A>=13?!!(M%2):!!(A%2)].map(v=>v?1:-1)});
 let L=learn(hist),ids=Array.from({length:16},(_,i)=>i+1),rank=[...ids].sort((a,b)=>dot(L.coef,desc(J.id,b))-dot(L.coef,desc(J.id,a))||a-b),records=[];
 function metric(pred,y){let p=y.filter(v=>v===1).length,n=y.length-p,tp=pred.filter((v,i)=>v>=0&&y[i]===1).length,tn=pred.filter((v,i)=>v<0&&y[i]===-1).length;return {n:y.length,pos:p,correct:tp+tn,balanced:p&&n?(tp/p+tn/n)/2:null,mse:avg(pred.map((v,i)=>(v-y[i])**2))}}
 function coeff(alpha,s){let b=Array.from({length:65},(_,j)=>tr.reduce((a,r,i)=>a+r[j]*alpha[i],0));return [...b.slice(0,64),s,b[64]]}
 for(let k=0;k<8;k++){let y=labels.map(r=>r[k]),yt=y.slice(0,32),out={};
 for(let name of ['exhaustive','exact','fixedReuse','fixedRandom','learned4','learned8','programmed','hybrid','zero']){
 let ts=Date.now(),c=cnt(),alpha=mv(Ki,yt),cache=new Map(),trace=[],best=Infinity,chosen=null;
 function raw(i,j){if(j<32)c.featureTrain++;else if(j<96)c.featureCal++;else c.featureHeld++;return i<=8?clip(head83(X[j],i-1,c)):project(X[j],dirs[i-9],c)}
 function preview(i){if(cache.has(i))return cache.get(i);let a=Array.from({length:32},(_,j)=>raw(i,j)),mu=avg(a),sd=Math.max(1e-8,Math.sqrt(avg(a.map(v=>(v-mu)**2)))),z=a.map(v=>(v-mu)/sd),v=mv(Ki,z),den=1+dot(z,v),s=dot(z,alpha)/den,q={i,mu,sd,z,v,s,g:s*s*den/32};cache.set(i,q);c.previews++;c.previewLabelSlots+=32;return q}
 function trial(i){let q=i===0?{i,mu:0,sd:1,s:0}:preview(i),a=i===0?alpha:alpha.map((v,j)=>v-q.v[j]*q.s),b=coeff(a,q.s);c.materializations++;c.trainLabelSlots+=32;let sum=i===0?0:64*.02,n=0;
 function pred(j){let z=i===0?0:j<32?q.z[j]:(raw(i,j)-q.mu)/q.sd;return dot(X[j],b.slice(0,64))+z*b[64]+b[65]}
 for(let j=32;j<96;j++){let e=pred(j)-y[j];sum+=e*e;n++;c.calScores++;if(name==='exact'&&sum>best+1e-10)break}
 trace.push({i,g:q.g??0,n,lower:sum/64,complete:n===64,mu:q.mu,sd:q.sd,b});if(n===64&&(sum<best||(sum===best&&i<chosen.i))){best=sum;chosen={i,mu:q.mu,sd:q.sd,b,pred}}}
 trial(0);let order=[];
 if(name==='exhaustive'||name==='exact')order=ids;
 if(name==='fixedReuse')order=ids.slice(0,4);
 if(name==='fixedRandom')order=ids.slice(8,12);
 if(name==='learned4')order=rank.slice(0,4);
 if(name==='learned8')order=rank.slice(0,8);
 if(name==='programmed'||name==='hybrid'){let ps=(name==='programmed'?ids:rank.slice(0,8)).map(preview);order=ps.sort((a,b)=>b.g-a.g||a.i-b.i).slice(0,4).map(q=>q.i)}
 for(let i of order)trial(i);
 let held=Array.from({length:160},(_,i)=>chosen.pred(i+96));c.heldScores=160;let {pred,...state}=chosen;
 out[name]={chosen:state,score:best/64,order,previews:[...cache.values()].map(({i,mu,sd,g})=>({i,mu,sd,g})),trace,heldPred:held,held:metric(held,y.slice(96)),familiar:metric(held.slice(0,80),y.slice(96,176)),unseen:metric(held.slice(80),y.slice(176)),counts:c,ms:Date.now()-ts};
 }
 for(let d of Object.values(out))d.calRegret=d.score-out.exhaustive.score;
 if(out.exact.chosen.i!==out.exhaustive.chosen.i||Math.abs(out.exact.score-out.exhaustive.score)>1e-10)throw Error('exact preflight mismatch');
 records.push({k,policies:out});
 }
 let post=snapshot(),changes=pre.scores.reduce((s,q,i)=>s+q.reduce((a,v,j)=>a+Number(v!==post.scores[i][j]),0),0);
 return {id:J.id,ms:Date.now()-start,forwardRows:656,priorMaxError:histErr,retentionChanges:changes,retentionComparisons:pre.scores.length*pre.scores[0].length,retentionAuditCounts:[pre.c,post.c],rows:rows.map(r=>r.t),labels,dirs,selector:L,rank,records};
}
if(typeof module!=='undefined')module.exports={run,learn};