const pop=x=>{let n=0;while(x){x&=x-1;n++}return n};
const bit=x=>31-Math.clz32(x&-x);
const order=a=>a.map((_,i)=>i).sort((i,j)=>pop(a[j])-pop(a[i])||i-j);
function edge(a,i,j){a[i]|=1<<j;a[j]|=1<<i}
function cycle(n){let a=Array(n).fill(0);for(let i=0;i<n;i++)edge(a,i,(i+1)%n);return a}
function myc(a){let n=a.length,b=Array(2*n+1).fill(0);for(let i=0;i<n;i++){edge(b,i+n,2*n);for(let j=i+1;j<n;j++)if(a[i]>>j&1){edge(b,i,j);edge(b,i,j+n);edge(b,j,i+n)}}return b}
const cores=[cycle(5),myc(cycle(3)),myc(cycle(5))];
function panel(held){let out=[];for(let seed of(held?[73,79,83,89]:[11,29,47,61])){let s=seed,prev=null;const rnd=()=>s=(Math.imul(s,1664525)+1013904223)>>>0;
function shuffle(a){for(let i=a.length-1;i>0;i--){let j=(rnd()>>>8)%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
function random(n,structured){let a=Array(n).fill(0),p=.18+((rnd()>>>8)%47)/100,groups=Array.from({length:n},()=> (rnd()>>>8)%4);for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if((!structured||groups[i]!==groups[j])&&rnd()/4294967296<p)edge(a,i,j);return a}
function relabel(a){let p=shuffle(a.map((_,i)=>i)),b=Array(a.length).fill(0);for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++)if(a[i]>>j&1)edge(b,p[i],p[j]);return b}
for(let k=0;k<24;k++){let n=(held?12:10)+(rnd()>>>8)%(held?5:4),a,kind;
if(!held&&k<3){a=cores[k].slice();kind='core'}
else if(k%2===1||(!held&&k===3)){a=random(n,k%4===1);kind='fresh'}
else if(k%6===0&&prev){a=relabel(prev);kind='relabel'}
else if(k%6===2&&prev){a=prev.slice();let i=(rnd()>>>8)%a.length,j=(rnd()>>>8)%(a.length-1);if(j>=i)j++;a[i]^=1<<j;a[j]^=1<<i;kind='perturb'}
else{let h=cores[(rnd()>>>8)%3];n=Math.max(n,h.length+1);a=Array(n).fill(0);h.forEach((v,i)=>a[i]=v);for(let i=h.length;i<n;i++)for(let j=0;j<i;j++)if(rnd()/4294967296<.19)edge(a,i,j);a=relabel(a);kind='padded'}
out.push({seed,k,a,kind});prev=a}}return out}
function cnt(){return {cliqueNodes:0,colorNodes:0,bipEdges:0,archiveEntries:0,bucketChecks:0,degreeChecks:0,mapAttempts:0,mapNodes:0,mapEdgeChecks:0,mapCaps:0,verifyEdges:0,stores:0,evictions:0,cacheHits:0,transferClosures:0,lowerRaises:0,crossSizeRaises:0}}
function greedy(a){let c=Array(a.length).fill(-1);for(let i of order(a)){let mask=0;for(let j=0;j<a.length;j++)if((a[i]>>j&1)&&c[j]>=0)mask|=1<<c[j];let k=0;while(mask>>k&1)k++;c[i]=k}return c}
function clique(a,c){let best=0;function rec(s,k){c.cliqueNodes++;while(s){if(k+pop(s)<=best)return;let i=bit(s);s^=1<<i;rec(s&a[i],k+1)}best=Math.max(best,k)}rec((1<<a.length)-1,0);return best}
function bip(a,c){let b=Array(a.length).fill(-1);for(let i=0;i<a.length;i++)if(b[i]<0){b[i]=0;let q=[i];while(q.length){let v=q.pop();for(let s=a[v];s;s&=s-1){let j=bit(s);c.bipEdges++;if(b[j]===b[v])return false;if(b[j]<0){b[j]=1-b[v];q.push(j)}}}}return true}
function color(a,b,lb,c){let ub=1+Math.max(...b),best=b.slice(),n=a.length,v=Array(n).fill(-1);
function rec(left,used){c.colorNodes++;if(used>=ub||lb===ub)return;if(!left){ub=used;best=v.slice();return}let i=-1,sat=-1,deg=-1,mask=0;for(let j=0;j<n;j++)if(v[j]<0){let m=0;for(let s=a[j];s;s&=s-1){let w=v[bit(s)];if(w>=0)m|=1<<w}let z=pop(m),d=pop(a[j]);if(z>sat||(z===sat&&d>deg)){i=j;sat=z;deg=d;mask=m}}
for(let k=0;k<=used&&k<ub;k++){if(mask>>k&1)continue;v[i]=k;rec(left-1,Math.max(used,k+1));v[i]=-1;if(lb===ub)break}}
if(lb<ub)rec(n,0);return best}
function info(a){let d=order(a).map(i=>pop(a[i]));return {n:a.length,e:d.reduce((s,x)=>s+x,0)/2,d}}
function embed(h,g,c,budget){c.mapAttempts++;let n=h.length,m=g.length;if(n>m)return null;let ho=order(h),go=order(g),map=Array(n).fill(-1),hd=h.map(pop),gd=g.map(pop),start=c.mapNodes,cap=false;
function rec(k,used){if(c.mapNodes-start>=budget){cap=true;return false}c.mapNodes++;if(k===n)return true;let i=ho[k];for(let j of go){if((used>>j&1)||gd[j]<hd[i])continue;let ok=true;for(let l=0;l<k;l++){let u=ho[l];if(h[i]>>u&1){c.mapEdgeChecks++;if(!(g[j]>>map[u]&1)){ok=false;break}}}if(ok){map[i]=j;if(rec(k+1,used|1<<j))return true;map[i]=-1;if(cap)return false}}return false}
let yes=rec(0,0);if(cap)c.mapCaps++;return yes?map:null}
function verifyMap(h,g,p,c){if(new Set(p).size!==h.length||p.some(i=>i<0||i>=g.length))return false;for(let i=0;i<h.length;i++)for(let j=i+1;j<h.length;j++)if(h[i]>>j&1){c.verifyEdges++;if(!(g[p[i]]>>p[j]&1))return false}return true}
function verifyColor(a,b,c){if(b.length!==a.length||b.some(x=>x<0))return false;for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++)if(a[i]>>j&1){c.verifyEdges++;if(b[i]===b[j])return false}return true}
function state(){return {a:[],index:new Map(),cache:new Map(),next:0}}
function store(st,v,policy,c){c.stores++;if(policy==='labeled'){st.cache.set(v.key,v);return}let key=v.k+':'+v.n+':'+v.e;v.bucket=key;st.a.push(v);if(policy==='indexed'){let ar=st.index.get(key)||[];ar.push(v);st.index.set(key,ar)}if(st.a.length>32){c.evictions++;let old=st.a.shift();if(policy==='indexed'){let ar=st.index.get(old.bucket);ar.shift();if(!ar.length)st.index.delete(old.bucket)}}}
function solve(t,policy,st){let a=t.a,c=cnt(),key=a.join(','),b=greedy(a),ub=1+Math.max(...b),lb=clique(a,c);if(lb<3&&!bip(a,c))lb=3;let initial=lb,source=lb===ub?'cheap':'search',proof=[];
if(policy==='labeled'&&st.cache.has(key)){let h=st.cache.get(key);c.cacheHits++;b=h.b.slice();ub=h.k;source='cache'}
else if(lb<ub&&(policy==='scan'||policy==='indexed')){let entries=[],g=info(a);
if(policy==='scan'){for(let h of st.a){c.archiveEntries++;if(h.k>lb&&h.k<=ub)entries.push(h)}}
else{for(let ar of st.index.values()){c.bucketChecks++;let h=ar[0];if(h.k>lb&&h.k<=ub&&h.n<=g.n&&h.e<=g.e)for(let v of ar){c.archiveEntries++;let ok=true;for(let i=0;i<v.n;i++){c.degreeChecks++;if(v.d[i]>g.d[i]){ok=false;break}}if(ok)entries.push(v)}}}
entries.sort((x,y)=>y.id-x.id);
for(let h of entries){if(h.k<=lb||c.mapNodes>=6000)continue;let p=embed(h.a,a,c,Math.min(1500,6000-c.mapNodes));if(p){if(!verifyMap(h.a,a,p,c))throw Error('mapping');lb=h.k;c.lowerRaises++;c.crossSizeRaises+=+(h.n<a.length);proof.push({id:h.id,k:h.k,n:h.n,map:p});if(lb===ub){source='transfer';c.transferClosures++;break}}}
if(lb<ub){b=color(a,b,lb,c);ub=1+Math.max(...b)}}
else if(lb<ub){b=color(a,b,lb,c);ub=1+Math.max(...b)}
if(!verifyColor(a,b,c)||ub<lb)throw Error('color');
let id=st.next++;if(policy!=='cold')store(st,{...info(a),a:a.slice(),b:b.slice(),k:ub,id,key},policy,c);
return {id,k:ub,b,source,initial,proof,c}}
function ref(a){let n=a.length,ord=order(a),col=Array(n).fill(-1);for(let k=1;k<=n;k++){function rec(i,used){if(i===n)return true;let v=ord[i],bad=0;for(let s=a[v];s;s&=s-1){let x=col[bit(s)];if(x>=0)bad|=1<<x}for(let q=0;q<Math.min(k,used+1);q++)if(!(bad>>q&1)){col[v]=q;if(rec(i+1,Math.max(used,q+1)))return true;col[v]=-1}return false}if(rec(0,0))return k;col.fill(-1)}throw Error('ref')}
function bench(){let panels=[panel(false),panel(true)],all=panels.flat(),truth=all.map(t=>ref(t.a)),policies=['cold','labeled','scan','indexed'],out={};function run(p){let st=state(),rows=[],time=[];for(let ts of panels){let start=Date.now();for(let t of ts){let v=solve(t,p,st);rows.push({seed:t.seed,task:t.k,kind:t.kind,a:t.a,...v})}time.push(Date.now()-start)}for(let i=0;i<rows.length;i++)if(rows[i].k!==truth[i])throw Error('parity');return {rows,time,entries:st.a.length+st.cache.size}}
for(let p of policies){run(p);out[p]={times:[]}}
for(let rep=0;rep<3;rep++)for(let p of(rep%2?[...policies].reverse():policies)){let r=run(p);out[p].times.push(r.time);out[p].rows=r.rows;out[p].entries=r.entries}
return {out,truth}}
if(typeof module!=='undefined')module.exports={bench};