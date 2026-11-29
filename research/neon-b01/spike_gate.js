function study(extraGate=0){
const P=65537,g=3,D=6,S=8,mod=x=>((x%P)+P)%P;
function pow(a,b){let r=1;for(;b;b=Math.floor(b/2),a=mod(a*a))if(b%2)r=mod(r*a);return r}
const inv=a=>pow(a,P-2);
if(pow(g,65536)!==1||pow(g,32768)===1)throw Error("generator");
let setupStart=Date.now(),terms=[];function gen(a,left){if(a.length===D){if(!left)terms.push(a);return}for(let i=0;i<=left;i++)gen([...a,i],left-i)}
for(let d=0;d<=4;d++)gen([],d);
const key=x=>x.join(","),index=new Map(terms.map((a,i)=>[key(a),i])),exp=a=>a.reduce((s,v,i)=>s+v*5**i,0),roots=terms.map(a=>pow(g,exp(a)));
if(new Set(roots).size!==terms.length)throw Error("collision");
const bin=(n,k)=>{let r=1;for(let j=1;j<=k;j++)r=mod(r*mod(n-j+1)*inv(j)%P);return r};
const stencil=terms.map(a=>{let out=[];function go(b,c){if(b.length===D){out.push([index.get(key(b)),c]);return}let k=a[b.length];for(let j=0;j<=k;j++)go([...b,j],mod(c*bin(k,j)*((-1)**(k-j))))}go([],1);return out});
const moments=Array.from({length:2*S+2},(_,j)=>Array.from({length:D},(_,i)=>pow(g,j*5**i)));
const mono=(a,x)=>a.reduce((r,k,i)=>mod(r*pow(x[i],k)),1);
const newton=(a,x)=>a.reduce((r,k,i)=>mod(r*bin(x[i],k)),1);
const setupMs=Date.now()-setupStart;
function solve(A,y,stat){let n=y.length,m=A.map((r,i)=>[...r,y[i]]);for(let j=0;j<n;j++){let p=j;while(p<n&&!m[p][j])p++;if(p===n)return null;[m[j],m[p]]=[m[p],m[j]];let v=inv(m[j][j]);for(let k=j;k<=n;k++){m[j][k]=mod(m[j][k]*v);stat.elim++}for(let i=0;i<n;i++)if(i!==j){let v=m[i][j];for(let k=j;k<=n;k++){m[i][k]=mod(m[i][k]-v*m[j][k]);stat.elim++}}}return m.map(r=>r[n])}
function coefficients(ids,y,stat){if(!ids.length)return [];return solve(ids.map((_,j)=>ids.map(i=>pow(roots[i],j))),y.slice(0,ids.length),stat)}
function verifies(ids,c,y,stat){if(!c)return false;for(let j=0;j<y.length;j++){let v=0;for(let k=0;k<ids.length;k++){v=mod(v+c[k]*pow(roots[ids[k]],j));stat.certTerms++}if(v!==y[j])return false}return true}

let rows=[],aliasEvidence=[];
const aliasIds=Array.from({length:19},(_,i)=>i),aliasWeights=aliasIds.map(i=>inv(aliasIds.reduce((v,j)=>i===j?v:mod(v*mod(roots[i]-roots[j])),1)));
let aliasMoments=Array.from({length:19},(_,j)=>aliasIds.reduce((v,i)=>mod(v+aliasWeights[i]*pow(roots[i],j)),0));
if(aliasMoments.slice(0,18).some(x=>x!==0)||aliasMoments[18]!==1)throw Error("alias");
for(let rep=0;rep<8;rep++){let seed=96181+rep*1427;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>8}let tasks=[],clusterA=Array.from({length:8},(_,i)=>20+(rep%4)*9+i),clusterB=Array.from({length:8},(_,i)=>100+(rep%4)*9+i);
for(let j=0;j<44;j++){let regime=j<12?"cluster":j<24?"random":j<36?"return":"adverse",type=j<36?"sparse":j<40?"alias":j<42?"outside":"spike",n=regime==="cluster"||regime==="return"?1+(Math.floor(j/4)+rep)%8:1+(j+rep)%8,ids=[],c=[];
if(type==="alias"){ids=aliasIds.slice(0,11);c=aliasWeights.slice(0,11)}else{let pool=regime==="cluster"?clusterA:regime==="return"?clusterB:null;if(pool)ids=pool.slice(0,n);else while(ids.length<n){let i=rand()%terms.length;if(!ids.includes(i))ids.push(i)}c=ids.map(()=>{let z=1+rand()%31;return mod(rand()%2?z:-z)})}
const spike=[42,42,42,42,42,42],audit=Array.from({length:8},()=>Array.from({length:D},()=>rand()%P)),held=Array.from({length:64},()=>Array.from({length:D},()=>rand()%P));held.push(spike);
let target=x=>{let y=ids.reduce((v,i,k)=>mod(v+c[k]*mono(terms[i],x)),0);if(type==="outside")y=mod(y+pow(x[0],5));if(type==="spike"&&key(x)===key(spike))y=mod(y+13);return y};
tasks.push({j,regime,type,ids,c,audit,held,target})}
let policies=["fixed8","adaptive","preflight","preflight-always","preflight-gated","preflight-certified"];policies=policies.slice(rep).concat(policies.slice(0,rep));
for(let policy of policies){let prior=[],history=[],taskCount=0;for(let task of tasks){let stat={queries:0,targetTerms:0,elim:0,rootTests:0,rootSteps:0,certTerms:0,priorAttempts:0,priorHits:0,auditFailures:0,extraFailures:0,recurrences:0},cache=new Map(),y=[],start=Date.now(),candidate=null,gate=false;function q(x){let k=key(x);if(!cache.has(k)){cache.set(k,task.target(x));stat.queries++;stat.targetTerms+=task.ids.length+(task.type==="outside"?1:0)}return cache.get(k)}
function extend(n){while(y.length<n)y.push(q(moments[y.length]));return y}
function predict(c,x){return c.ids.reduce((v,i,j)=>mod(v+c.c[j]*mono(terms[i],x)),0)}
function validate(ids,c,extra){if(!c||!verifies(ids,c,y,stat))return null;let effective=ids.filter((_,i)=>c[i]!==0).length;extend(extra);if(!verifies(ids,c,y,stat)){stat.extraFailures++;return null}
let m={ids:ids.filter((_,i)=>c[i]!==0),c:c.filter(x=>x!==0)};if(policy==="preflight-certified"){extend(8+effective);if(!verifies(ids,c,y,stat)){stat.extraFailures++;return null}}
let ok=true;for(let x of task.audit)if(predict(m,x)!==q(x))ok=false;if(!ok){stat.auditFailures++;return null}return m}
function recover(t,extra){stat.recurrences++;if(t===0)return y.every(v=>!v)?validate([],[],extra):null;let H=Array.from({length:t},(_,i)=>y.slice(i,i+t)),rhs=y.slice(t,2*t).map(v=>mod(-v)),c=solve(H,rhs,stat);if(!c)return null;if(policy.startsWith("preflight"))extend(extra);for(let j=0;j<y.length-t;j++){let v=y[j+t];for(let k=0;k<t;k++){v=mod(v+c[k]*y[j+k]);stat.certTerms++}if(v)return null}let ids=[];for(let i=0;i<roots.length;i++){stat.rootTests++;let v=1;for(let k=t-1;k>=0;k--){v=mod(v*roots[i]+c[k]);stat.rootSteps++}if(!v)ids.push(i)}if(ids.length!==t)return null;return validate(ids,coefficients(ids,y,stat),extra)}
if(policy==="fixed4"||policy==="fixed8"){let s=policy==="fixed4"?4:8;extend(2*s+2);for(let t=0;t<=s&&!candidate;t++)candidate=recover(t,y.length)}else{
if(prior.length&&(policy==="preflight-always"||policy==="preflight-gated")){gate=policy==="preflight-always"||history.length===0||history.reduce((a,b)=>a+b,0)*4>=history.length||taskCount%5===0;if(gate){stat.priorAttempts++;extend(2*prior.length);let c=coefficients(prior,y,stat);candidate=validate(prior,c,2*prior.length+2);stat.priorHits+=+!!candidate;history.push(+!!candidate);if(history.length>4)history.shift()}}
for(let t=0;t<=8&&!candidate;t++){extend(Math.max(2,2*t));candidate=recover(t,2*t+2)}}
let fresh=0,gateFail=false;
if(candidate && extraGate){let a=(20261129+rep*100003+task.j*991)>>>0;function uniform(){let u;do{a=(Math.imul(a,1664525)+1013904223)>>>0;u=a}while(u>=Math.floor(4294967296/P)*P);return u%P}
for(let j=0;j<extraGate;j++){let x=Array.from({length:D},uniform);let before=stat.queries;if(predict(candidate,x)!==q(x))gateFail=true;fresh+=stat.queries-before}if(gateFail)candidate=null}
stat.fresh=fresh;stat.gateFail=+gateFail;
let ms=Date.now()-start,err=candidate?task.held.reduce((v,x)=>v+ +(predict(candidate,x)!==task.target(x)),0):task.held.length;
if(candidate)prior=candidate.ids.slice();taskCount++;
rows.push({rep,policy,j:task.j,regime:task.regime,type:task.type,trueTerms:task.ids.length,foundTerms:candidate?.ids.length??null,accepted:!!candidate,err,moments:y.length,boundCertificate:!!candidate&&y.length>=8+candidate.ids.length,ms,...stat})}}
}
let summary={};for(let a of rows){let k=a.policy+"/"+(a.type==="sparse"?a.regime:a.type),v=summary[k]??={tasks:0,accepted:0,exact:0,false:0,certified:0,queries:0,moments:0,targetTerms:0,elim:0,rootTests:0,rootSteps:0,certTerms:0,priorAttempts:0,priorHits:0,auditFailures:0,extraFailures:0,recurrences:0,ms:0};v.tasks++;v.accepted+=+a.accepted;v.exact+=+(a.accepted&&!a.err);v.false+=+(a.accepted&&a.err>0);v.certified+=+a.boundCertificate;for(let k of ["queries","moments","targetTerms","elim","rootTests","rootSteps","certTerms","priorAttempts","priorHits","auditFailures","extraFailures","recurrences","ms"])v[k]+=a[k]}
return {P,g,terms:terms.length,setupMs,aliasMoments,aliasIds,aliasWeights,summary,rows}
}

function run(study){const outcomes=[];for(const m of [0,8,32,128]){const r=study(m);const by={};for(const a of r.rows){let k=a.policy+"/"+a.type;let v=by[k]??={n:0,exact:0,false:0,queries:0,fresh:0,gateFail:0,ms:0};v.n++;v.exact+=+(a.accepted&&!a.err);v.false+=+(a.accepted&&a.err>0);for(const k of ["queries","fresh","gateFail","ms"])v[k]+=a[k]}outcomes.push({m,by,rows:r.rows.filter(a=>["preflight-gated","preflight-certified"].includes(a.policy))})}return outcomes}
console.log(JSON.stringify(run(study)));
