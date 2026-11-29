function study(){
const P=65537,g=3,D=6,S=4,mod=x=>((x%P)+P)%P;
function pow(a,b){let r=1;for(;b;b=Math.floor(b/2),a=mod(a*a))if(b%2)r=mod(r*a);return r}
const inv=a=>pow(a,P-2);
if(pow(g,65536)!==1||pow(g,32768)===1)throw Error("generator");
let setupStart=Date.now(),terms=[];function gen(a,left){if(a.length===D){if(!left)terms.push(a);return}for(let i=0;i<=left;i++)gen([...a,i],left-i)}
for(let d=0;d<=4;d++)gen([],d);
const key=x=>x.join(","),index=new Map(terms.map((a,i)=>[key(a),i])),exp=a=>a.reduce((s,v,i)=>s+v*5**i,0),roots=terms.map(a=>pow(g,exp(a)));
if(new Set(roots).size!==terms.length)throw Error("collision");
const bin=(n,k)=>{let r=1;for(let j=1;j<=k;j++)r=mod(r*mod(n-j+1)*inv(j)%P);return r};
const stencil=terms.map(a=>{let out=[];function go(b,c){if(b.length===D){out.push([index.get(key(b)),c]);return}let k=a[b.length];for(let j=0;j<=k;j++)go([...b,j],mod(c*bin(k,j)*((-1)**(k-j))))}go([],1);return out});
const moments=Array.from({length:2*S},(_,j)=>Array.from({length:D},(_,i)=>pow(g,j*5**i)));
const mono=(a,x)=>a.reduce((r,k,i)=>mod(r*pow(x[i],k)),1);
const newton=(a,x)=>a.reduce((r,k,i)=>mod(r*bin(x[i],k)),1);
const setupMs=Date.now()-setupStart;
function solve(A,y,stat){let n=y.length,m=A.map((r,i)=>[...r,y[i]]);for(let j=0;j<n;j++){let p=j;while(p<n&&!m[p][j])p++;if(p===n)return null;[m[j],m[p]]=[m[p],m[j]];let v=inv(m[j][j]);for(let k=j;k<=n;k++){m[j][k]=mod(m[j][k]*v);stat.elim++}for(let i=0;i<n;i++)if(i!==j){let v=m[i][j];for(let k=j;k<=n;k++){m[i][k]=mod(m[i][k]-v*m[j][k]);stat.elim++}}}return m.map(r=>r[n])}
function coefficients(ids,y,stat){if(!ids.length)return [];return solve(ids.map((_,j)=>ids.map(i=>pow(roots[i],j))),y.slice(0,ids.length),stat)}
function verifies(ids,c,y,stat){if(!c)return false;for(let j=0;j<y.length;j++){let v=0;for(let k=0;k<ids.length;k++){v=mod(v+c[k]*pow(roots[ids[k]],j));stat.certTerms++}if(v!==y[j])return false}return true}
let rows=[];
for(let rep=0;rep<12;rep++){let seed=86231+rep*1237;function r(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>8}
let shared=Array.from({length:4},(_,i)=>i+1+rep*9),tasks=[];
for(let j=0;j<32;j++){let type=j<24?"sparse":j<28?"oversparse":j<30?"outside":"spike",n=type==="oversparse"?6:1+j%4,ids=[];while(ids.length<n){let i=rep%2===0&&j<12?shared[r()%shared.length]:r()%terms.length;if(!ids.includes(i))ids.push(i)}let c=ids.map(()=>{let z=1+r()%31;return mod(r()%2?z:-z)}),spike=[42,42,42,42,42,42],audit=Array.from({length:8},()=>Array.from({length:D},()=>r()%P)),held=Array.from({length:64},()=>Array.from({length:D},()=>r()%P));held.push(spike);
let target=x=>{let v=ids.reduce((s,i,k)=>mod(s+c[k]*mono(terms[i],x)),0);if(type==="outside")v=mod(v+pow(x[0],5));if(type==="spike"&&key(x)===key(spike))v=mod(v+13);return v};tasks.push({j,type,ids,c,audit,held,target})}
for(let policy of (rep%2?["persistent","sparse"]:["sparse","persistent"])){let freq=new Map();for(let task of tasks){let stat={queries:0,targetTerms:0,elim:0,rootTests:0,rootSteps:0,certTerms:0,stencilTerms:0,priorHits:0,priorAttempts:0},cache=new Map(),start=Date.now(),q=x=>{let k=key(x);if(!cache.has(k)){cache.set(k,task.target(x));stat.queries++;stat.targetTerms+=task.ids.length+(task.type==="outside"?1:0)}return cache.get(k)},predict=null,ids=[],coef=[],certificate=false;
if(policy==="dense"){let y=terms.map(q);coef=stencil.map(st=>st.reduce((s,[i,w])=>{stat.stencilTerms++;return mod(s+w*y[i])},0));ids=coef.map((c,i)=>i).filter(i=>coef[i]);predict=x=>ids.reduce((s,i)=>mod(s+coef[i]*newton(terms[i],x)),0);certificate=true}
else {let y=moments.map(q);
if(policy==="persistent"&&freq.size){stat.priorAttempts++;let p=[...freq.keys()].sort((a,b)=>freq.get(b)-freq.get(a)||a-b).slice(0,S),c=coefficients(p,y,stat);if(verifies(p,c,y,stat)){ids=p;coef=c;certificate=true;stat.priorHits++}}
if(!certificate){for(let t=0;t<=S;t++){if(t===0){if(y.every(v=>!v)){certificate=true;break}continue}let a=Array.from({length:t},(_,i)=>y.slice(i,i+t)),b=y.slice(t,2*t).map(v=>mod(-v)),c=solve(a,b,stat);if(!c)continue;let ok=true;for(let j=0;j<y.length-t;j++){let v=y[j+t];for(let k=0;k<t;k++){v=mod(v+c[k]*y[j+k]);stat.certTerms++}if(v){ok=false;break}}if(!ok)continue;let p=[];for(let i=0;i<roots.length;i++){stat.rootTests++;let v=1;for(let k=t-1;k>=0;k--){v=mod(v*roots[i]+c[k]);stat.rootSteps++}if(!v)p.push(i)}if(p.length!==t)continue;let cc=coefficients(p,y,stat);if(verifies(p,cc,y,stat)){ids=p;coef=cc;certificate=true;break}}}
if(certificate){predict=x=>ids.reduce((s,i,k)=>mod(s+coef[k]*mono(terms[i],x)),0)}}
let preAudit=stat.queries,accepted=!!predict;if(predict){for(let x of task.audit){let v=q(x);if(predict(x)!==v)accepted=false}}
let ms=Date.now()-start,err=0;if(predict)for(let x of task.held)err+=+(predict(x)!==task.target(x));else err=task.held.length;
if(policy==="persistent"&&accepted)for(let k=0;k<ids.length;k++)if(coef[k])freq.set(ids[k],(freq.get(ids[k])||0)+1);
rows.push({rep,j:task.j,type:task.type,policy,accepted,certificate,err,preAudit,ms,...stat})}}
}
let summary={};for(let a of rows){let k=a.policy+"/"+a.type,v=summary[k]??={tasks:0,accepted:0,exact:0,false:0,queries:0,targetTerms:0,elim:0,rootTests:0,rootSteps:0,certTerms:0,stencilTerms:0,priorHits:0,priorAttempts:0,ms:0};v.tasks++;v.accepted+=+a.accepted;v.exact+=+(a.accepted&&!a.err);v.false+=+(a.accepted&&a.err>0);for(let k of ["queries","targetTerms","elim","rootTests","rootSteps","certTerms","stencilTerms","priorHits","priorAttempts","ms"])v[k]+=a[k]}
return {P,g,terms:terms.length,setupMs,summary,rows}}
console.log(JSON.stringify(study()));