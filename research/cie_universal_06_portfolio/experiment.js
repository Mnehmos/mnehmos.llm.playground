const pop=x=>{let n=0;while(x){x&=x-1;n++}return n};
const bit=x=>31-Math.clz32(x&-x);
const order=a=>a.map((_,i)=>i).sort((i,j)=>pop(a[j])-pop(a[i])||i-j);
function edge(a,i,j){a[i]|=1<<j;a[j]|=1<<i}
function cycle(n){let a=Array(n).fill(0);for(let i=0;i<n;i++)edge(a,i,(i+1)%n);return a}
function myc(a){let n=a.length,b=Array(2*n+1).fill(0);for(let i=0;i<n;i++){edge(b,i+n,2*n);for(let j=i+1;j<n;j++)if(a[i]>>j&1){edge(b,i,j);edge(b,i,j+n);edge(b,j,i+n)}}return b}
const cores=[cycle(5),myc(cycle(3)),myc(cycle(5))];
function panel(held){let out=[];for(let seed of(held?[97,101,103,107]:[11,29,47,61])){let s=seed,prev=null;const rnd=()=>s=(Math.imul(s,1664525)+1013904223)>>>0;
function shuffle(a){for(let i=a.length-1;i>0;i--){let j=(rnd()>>>8)%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
function random(n,structured){let a=Array(n).fill(0),p=.18+((rnd()>>>8)%47)/100,groups=Array.from({length:n},()=> (rnd()>>>8)%4);for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if((!structured||groups[i]!==groups[j])&&rnd()/4294967296<p)edge(a,i,j);return a}
function relabel(a){let p=shuffle(a.map((_,i)=>i)),b=Array(a.length).fill(0);for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++)if(a[i]>>j&1)edge(b,p[i],p[j]);return b}
for(let k=0;k<24;k++){let n=(held?14:10)+(rnd()>>>8)%(held?5:4),a,kind;
if(!held&&k<3){a=cores[k].slice();kind='core'}
else if(k%2===1||(!held&&k===3)){a=random(n,k%4===1);kind='fresh';if(held&&k%8===1){let h=cores[(rnd()>>>8)%3];let z=random(n-h.length,false);a=[...h,...z.map(v=>v<<h.length)];a=relabel(a);kind='disjoint'}}
else if(k%6===0&&prev){a=relabel(prev);kind='relabel'}
else if(k%6===2&&prev){a=prev.slice();let i=(rnd()>>>8)%a.length,j=(rnd()>>>8)%(a.length-1);if(j>=i)j++;a[i]^=1<<j;a[j]^=1<<i;kind='perturb'}
else{let h=cores[(rnd()>>>8)%3];n=Math.max(n,h.length+1);a=Array(n).fill(0);h.forEach((v,i)=>a[i]=v);for(let i=h.length;i<n;i++)for(let j=0;j<i;j++)if(rnd()/4294967296<.19)edge(a,i,j);a=relabel(a);kind='padded'}
out.push({seed,k,a,kind});prev=a}}return out}
function cnt(){return {cliqueNodes:0,colorNodes:0,bipEdges:0,archiveEntries:0,bucketChecks:0,degreeChecks:0,mapAttempts:0,mapNodes:0,mapEdgeChecks:0,mapCaps:0,verifyEdges:0,stores:0,evictions:0,cacheHits:0,transferClosures:0,lowerRaises:0,crossSizeRaises:0}}
function greedy(a){let c=Array(a.length).fill(-1);for(let i of order(a)){let mask=0;for(let j=0;j<a.length;j++)if((a[i]>>j&1)&&c[j]>=0)mask|=1<<c[j];let k=0;while(mask>>k&1)k++;c[i]=k}return c}
function clique(a,c){let best=0;function rec(s,k){c.cliqueNodes++;while(s){if(k+pop(s)<=best)return;let i=bit(s);s^=1<<i;rec(s&a[i],k+1)}best=Math.max(best,k)}rec((1<<a.length)-1,0);return best}
function bip(a,c){let b=Array(a.length).fill(-1);for(let i=0;i<a.length;i++)if(b[i]<0){b[i]=0;let q=[i];while(q.length){let v=q.pop();for(let s=a[v];s;s&=s-1){let j=bit(s);c.bipEdges++;if(b[j]===b[v])return false;if(b[j]<0){b[j]=1-b[v];q.push(j)}}}}return true}

const freshPanel=(function panel(held){let out=[];for(let seed of(held?[109,113,127,131]:[11,29,47,61])){let s=seed,prev=null;const rnd=()=>s=(Math.imul(s,1664525)+1013904223)>>>0;
function shuffle(a){for(let i=a.length-1;i>0;i--){let j=(rnd()>>>8)%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
function random(n,structured){let a=Array(n).fill(0),p=.18+((rnd()>>>8)%47)/100,groups=Array.from({length:n},()=> (rnd()>>>8)%4);for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if((!structured||groups[i]!==groups[j])&&rnd()/4294967296<p)edge(a,i,j);return a}
function relabel(a){let p=shuffle(a.map((_,i)=>i)),b=Array(a.length).fill(0);for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++)if(a[i]>>j&1)edge(b,p[i],p[j]);return b}
for(let k=0;k<24;k++){let n=(held?14:10)+(rnd()>>>8)%(held?5:4),a,kind;
if(!held&&k<3){a=cores[k].slice();kind='core'}
else if(k%2===1||(!held&&k===3)){a=random(n,k%4===1);kind='fresh';if(held&&k%8===1){let h=cores[(rnd()>>>8)%3];let z=random(n-h.length,false);a=[...h,...z.map(v=>v<<h.length)];a=relabel(a);kind='disjoint'}}
else if(k%6===0&&prev){a=relabel(prev);kind='relabel'}
else if(k%6===2&&prev){a=prev.slice();let i=(rnd()>>>8)%a.length,j=(rnd()>>>8)%(a.length-1);if(j>=i)j++;a[i]^=1<<j;a[j]^=1<<i;kind='perturb'}
else{let h=cores[(rnd()>>>8)%3];n=Math.max(n,h.length+1);a=Array(n).fill(0);h.forEach((v,i)=>a[i]=v);for(let i=h.length;i<n;i++)for(let j=0;j<i;j++)if(rnd()/4294967296<.19)edge(a,i,j);a=relabel(a);kind='padded'}
out.push({seed,k,a,kind});prev=a}}return out});
function ref(a){let n=a.length,ord=order(a),col=Array(n).fill(-1);for(let k=1;k<=n;k++){function rec(i,used){if(i===n)return true;let v=ord[i],bad=0;for(let s=a[v];s;s&=s-1){let x=col[bit(s)];if(x>=0)bad|=1<<x}for(let q=0;q<Math.min(k,used+1);q++)if(!(bad>>q&1)){col[v]=q;if(rec(i+1,Math.max(used,q+1)))return true;col[v]=-1}return false}if(rec(0,0))return k;col.fill(-1)}throw Error('ref')}

function* cold(a,b,lb,trace){let ub=1+Math.max(...b),best=b.slice(),n=a.length,v=Array(n).fill(-1);
function* rec(left,used){trace.push(v.join(',')+':'+left+':'+used+':'+ub);yield;
if(used>=ub||lb===ub)return;if(!left){ub=used;best=v.slice();return}let i=-1,sat=-1,deg=-1,mask=0;
for(let j=0;j<n;j++)if(v[j]<0){let m=0;for(let s=a[j];s;s&=s-1){let w=v[bit(s)];if(w>=0)m|=1<<w}let z=pop(m),d=pop(a[j]);if(z>sat||(z===sat&&d>deg)){i=j;sat=z;deg=d;mask=m}}
for(let k=0;k<=used&&k<ub;k++){if(mask>>k&1)continue;v[i]=k;yield* rec(left-1,Math.max(used,k+1));v[i]=-1;if(lb===ub)break}}
yield* rec(n,0);return {k:ub,b:best,source:'cold'}}
function validColor(a,b){return b.length===a.length&&b.every(x=>Number.isInteger(x)&&x>=0)&&a.every((m,i)=>{for(let j=i+1;j<a.length;j++)if((m>>j&1)&&b[i]===b[j])return false;return true})}
function validMap(h,a,p){return p.length===h.length&&new Set(p).size===h.length&&p.every(x=>Number.isInteger(x)&&x>=0&&x<a.length)&&h.every((m,i)=>{for(let j=i+1;j<h.length;j++)if((m>>j&1)&&!(a[p[i]]>>p[j]&1))return false;return true})}
function* auxiliary(a,b,lb,archive,c){let ub=1+Math.max(...b),go=order(a),gd=a.map(pop),gds=go.map(i=>gd[i]),ge=gd.reduce((s,x)=>s+x,0);
for(let z=archive.length-1;z>=0;z--){let h=archive[z];c.scans++;yield;
if(h.k!==ub||h.k<=lb||h.a.length>a.length||h.e>ge||h.d.some((d,i)=>d>gds[i]))continue;
c.attempts++;let ho=order(h.a),p=Array(h.a.length).fill(-1),hd=h.a.map(pop);
function* rec(k,used){c.mapNodes++;yield;if(k===ho.length)return true;let i=ho[k];for(let j of go){if((used>>j&1)||gd[j]<hd[i])continue;let ok=true;for(let l=0;l<k;l++){let u=ho[l];if(h.a[i]>>u&1){c.mapEdges++;if(!(a[j]>>p[u]&1)){ok=false;break}}}if(ok){p[i]=j;if(yield* rec(k+1,used|1<<j))return true;p[i]=-1}}return false}
if(yield* rec(0,0)){c.verifications++;yield;if(!validMap(h.a,a,p)||!validColor(a,b))throw Error('bad certificate');return {k:ub,b:b.slice(),source:'aux',proof:{id:h.id,map:p.slice()}}}}
return null}
function stress(){let out=[],s=404;const rnd=()=>s=(Math.imul(s,1664525)+1013904223)>>>0;for(let k=0;k<24;k++){let h=cores[1+(Math.floor(k/12)%2)],n=k%12===0?h.length:Math.max(h.length,12+k%7),a=Array(n).fill(0);h.forEach((v,i)=>a[i]=v);for(let i=h.length;i<n;i++)for(let j=h.length;j<i;j++)if((rnd()>>>8)%5===0)edge(a,i,j);
let p=a.map((_,i)=>i);for(let i=n-1;i>0;i--){let j=(rnd()>>>8)%(i+1);[p[i],p[j]]=[p[j],p[i]]}let q=Array(n).fill(0);for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(a[i]>>j&1)edge(q,p[i],p[j]);out.push({seed:404,k,a:q,kind:'stress'})}return out}
function solve(t,eps,archive,retain,id){let a=t.a,c=cnt(),b=greedy(a),ub=1+Math.max(...b),lb=clique(a,c);if(lb<3&&!bip(a,c))lb=3;
let trace=[],ac={scans:0,attempts:0,mapNodes:0,mapEdges:0,verifications:0},ct=0,at=0,stops=0,r={k:ub,b,source:'cheap'};
if(lb<ub){let g=cold(a,b,lb,trace),h=eps>0?auxiliary(a,b,lb,archive,ac):null;while(true){ct++;let q=g.next();if(q.done){r=q.value;break}
while(h&&at<Math.floor(eps*ct)){at++;let z=h.next();if(z.done){h=null;if(z.value){r=z.value;stops=1;break}}}if(at>Math.floor(eps*ct))throw Error('budget');if(stops)break}}
if(!validColor(a,r.b)||1+Math.max(...r.b)!==r.k)throw Error('invalid result');
let stores=0,evictions=0;if(retain){let d=a.map(pop).sort((x,y)=>y-x);archive.push({id,a:a.slice(),k:r.k,d,e:d.reduce((s,x)=>s+x,0)});stores++;if(archive.length>32){archive.shift();evictions++}}
return {id,...r,ct,at,total:ct+at,trace,ac,common:{cliqueNodes:c.cliqueNodes,bipEdges:c.bipEdges,stores,evictions}}}
function bench(){let panels=[panel(true),freshPanel(true),stress()],all=panels.flat(),truth=all.map(t=>ref(t.a)),policies=['cold','0','0.25','1','4'],out={};function run(p,base){let archive=[],rows=[],times=[],id=0,eps=p==='cold'?0:+p;
for(let ts of panels){let start=Date.now();for(let t of ts){let r=solve(t,eps,archive,p!=='cold',id++);rows.push({...t,...r,task:t.k})}times.push(Date.now()-start)}
for(let i=0;i<rows.length;i++){let r=rows[i];if(r.k!==truth[i])throw Error('reference');if(base){let b=base[i];if(r.total>(1+eps)*b.ct||r.at>Math.floor(eps*r.ct)||r.trace.some((x,j)=>x!==b.trace[j])||r.ct>b.ct)throw Error('bound/prefix')}}
return {rows,times}}
let base=run('cold',null).rows;for(let p of policies){run(p,base);out[p]={times:[]}}
for(let rep=0;rep<3;rep++)for(let p of(rep%2?[...policies].reverse():policies)){let r=run(p,base);out[p].times.push(r.times);out[p].rows=r.rows.map(({trace,...x})=>({...x,traceLength:trace.length}));}
return {out,truth}}
if(typeof module!=='undefined')module.exports={bench};