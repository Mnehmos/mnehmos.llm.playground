// U06.8: exact cross-task coloring certificates.
const policies=['cold','labeled','transfer','hybrid'];
const pop=x=>{let n=0;while(x){x&=x-1;n++}return n};
function panel(held){let out=[];for(let seed of [11,29,47,61]){let s=seed+(held?1000:0),prev=null;const rnd=()=>s=(Math.imul(s,1664525)+1013904223)>>>0;for(let k=0;k<24;k++){let n=(held?8:6)+ +(k>=12),a=Array(n).fill(0),kind='fresh';function edge(i,j){a[i]^=1<<j;a[j]^=1<<i}
if(prev&&prev.length===n&&k%3===2){kind='relabel';let p=Array.from({length:n},(_,i)=>i);for(let i=n-1;i>0;i--){let j=(rnd()>>>8)%(i+1);[p[i],p[j]]=[p[j],p[i]]}for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(prev[i]>>j&1)edge(p[i],p[j])}
else if(prev&&prev.length===n&&k%4===3){kind='perturb';a=prev.slice();let i=(rnd()>>>8)%n,j=(rnd()>>>8)%(n-1);if(j>=i)j++;edge(i,j)}
else{let structured=k%2===0,q=2+(rnd()>>>8)%3,parts=Array.from({length:n},()=> (rnd()>>>8)%q),density=.15+((rnd()>>>8)%70)/100;for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if((!structured||parts[i]!==parts[j])&&rnd()/4294967296<density)edge(i,j)}
out.push({seed,k,n,a,kind});prev=a}}return out}
function counters(){return {nodes:0,subsets:0,certChecks:0,edgeChecks:0,cacheHits:0,archiveScans:0,cheapClosed:0,transferClosed:0,cliqueClosed:0,searchCalls:0,lookups:0}}
function degreeOrder(a){return a.map((_,i)=>i).sort((i,j)=>pop(a[j])-pop(a[i])||i-j)}
function greedy(a,ord){let c=Array(a.length).fill(-1);for(let i of ord){let used=0;for(let j=0;j<a.length;j++)if((a[i]>>j&1)&&c[j]>=0)used|=1<<c[j];let q=0;while(used>>q&1)q++;c[i]=q}return c}
function greedyClique(a,ord){let q=[];for(let i of ord)if(q.every(j=>a[i]>>j&1))q.push(i);return q}
function validClique(a,q,c){c.certChecks++;for(let i=0;i<q.length;i++)for(let j=i+1;j<q.length;j++){c.edgeChecks++;if(!(a[q[i]]>>q[j]&1))return false}return true}
function validColor(a,b,c){c.certChecks++;for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++){c.edgeChecks++;if((a[i]>>j&1)&&b[i]===b[j])return false}return true}
function exactClique(a,q,c){let best=q;for(let s=1;s<1<<a.length;s++){c.subsets++;if(pop(s)<=best.length)continue;let ok=true;for(let i=0;i<a.length;i++)if((s>>i&1)&&((s&~(1<<i))&~a[i])){ok=false;break}if(ok)best=Array.from({length:a.length},(_,i)=>i).filter(i=>s>>i&1)}return best}
function exactColor(a,upper,lower,c){c.searchCalls++;let best=upper.slice(),ub=1+Math.max(...best),n=a.length,colors=Array(n).fill(-1);
function rec(left,used){c.nodes++;if(ub===lower||used>=ub)return;if(!left){ub=used;best=colors.slice();return}
let i=-1,sat=-1,deg=-1,mask=0;for(let v=0;v<n;v++)if(colors[v]<0){let m=0;for(let j=0;j<n;j++)if((a[v]>>j&1)&&colors[j]>=0)m|=1<<colors[j];let s=pop(m),d=pop(a[v]);if(s>sat||(s===sat&&d>deg)){i=v;sat=s;deg=d;mask=m}}
for(let k=0;k<=used&&k<ub;k++){if(mask>>k&1)continue;colors[i]=k;rec(left-1,Math.max(used,k+1));colors[i]=-1;if(ub===lower)break}}
rec(n,0);return best}
function solve(t,policy,state){let a=t.a,n=a.length,c=counters(),ord=degreeOrder(a),key=n+':'+a.join(','),archive=state.archive.get(n)||[],q=greedyClique(a,ord),b=greedy(a,ord),ub=1+Math.max(...b),source='cheap',initialGap=q.length<ub;
if(policy==='labeled'){c.lookups++;let v=state.cache.get(key);if(v){c.cacheHits++;if(!validColor(a,v.b,c)||!validClique(a,v.q,c))throw Error('cache invalid');return {k:v.k,b:v.b,q:v.q,c,source:'cache'}}}
if((policy==='transfer'||policy==='hybrid')&&(policy==='transfer'||q.length<ub)){
for(let v of archive){c.archiveScans++;for(let map of [Array.from({length:n},(_,i)=>i),(()=>{let p=[];v.ord.forEach((i,j)=>p[i]=ord[j]);return p})()]){
let qq=v.q.map(i=>map[i]),bb=Array(n);v.b.forEach((z,i)=>bb[map[i]]=z);
if(qq.length>q.length&&validClique(a,qq,c))q=qq;let u=1+Math.max(...bb);if(u<ub&&validColor(a,bb,c)){b=bb;ub=u}
}if(q.length===ub)break}
if(initialGap&&q.length===ub){source='transfer';c.transferClosed++}
}
if(q.length===ub){if(source==='cheap')c.cheapClosed++}else{q=exactClique(a,q,c);if(q.length===ub){source='clique';c.cliqueClosed++}else{source='search';b=exactColor(a,b,q.length,c);ub=1+Math.max(...b)}}
if(!validColor(a,b,c)||!validClique(a,q,c)||q.length>ub)throw Error('bad witness');
let v={k:ub,b,q,ord};if(policy==='labeled')state.cache.set(key,v);if(policy==='transfer'||policy==='hybrid'){archive.push(v);if(archive.length>16)archive.shift();state.archive.set(n,archive)}
return {...v,c,source}}
function reference(a){let n=a.length,N=1<<n,ind=Array(N).fill(false),dp=Array(N).fill(n);ind[0]=true;dp[0]=0;for(let s=1;s<N;s++){let bit=s&-s,i=31-Math.clz32(bit);ind[s]=ind[s^bit]&&!(a[i]&(s^bit));if(ind[s])dp[s]=1;else for(let t=s;t;t=(t-1)&s)if((t&bit)&&ind[t])dp[s]=Math.min(dp[s],1+dp[s^t])}return dp[N-1]}
function bench(){let train=panel(false),held=panel(true),all=[...train,...held],ref=all.map(t=>reference(t.a)),out={};function run(policy){let state={cache:new Map(),archive:new Map()},rows=[],times=[];for(let ts of [train,held]){let start=Date.now();for(let t of ts){let v=solve(t,policy,state);rows.push({seed:t.seed,k:t.k,n:t.n,a:t.a,kind:t.kind,...v,taskK:t.k})}times.push(Date.now()-start)}for(let i=0;i<rows.length;i++)if(rows[i].k!==ref[i])throw Error('reference mismatch');return {rows,times,entries:state.cache.size+[...state.archive.values()].reduce((s,a)=>s+a.length,0)}}
for(let p of policies){run(p);out[p]={times:[]}}
for(let rep=0;rep<3;rep++)for(let p of(rep%2?[...policies].reverse():policies)){let r=run(p);out[p].times.push(r.times);out[p].rows=r.rows;out[p].entries=r.entries}
return {out,ref}}
if(typeof module!=='undefined')module.exports={bench,reference,solve,panel};