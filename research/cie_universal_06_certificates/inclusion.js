function inclusionBench(core){
const {panel,reference,solve,degreeOrder,greedy,greedyClique,validColor,counters}=core;
let ts=panel(true),stress=[];
function make(n,edges){let a=Array(n).fill(0);for(let [i,j] of edges){a[i]|=1<<j;a[j]|=1<<i}return a}
let cycle=[[0,1],[1,2],[2,3],[3,4],[4,0]],base=make(8,cycle);
for(let [k,a] of [base,make(8,[...cycle,[0,2]]),base,make(8,cycle.map(([i,j])=>[(i+1)%8,(j+1)%8])),make(8,[[0,1],[1,2],[2,3],[3,4]]),make(9,[...cycle,[5,6],[6,7],[7,8],[8,5]])].entries())stress.push({seed:0,k,n:a.length,a,kind:'constructed'});
function run(tasks,policy){let archive=new Map(),out=[],state={cache:new Map(),archive:new Map()},scans=0,relations=0,relationRows=0;
for(let t of tasks){let a=t.a,n=a.length,ord=degreeOrder(a),b=greedy(a,ord),ub=1+Math.max(...b),lb=greedyClique(a,ord).length,source='cheap',v;
if(policy==='inclusion'&&lb<ub){for(let h of archive.get(n)||[]){scans++;for(let p of [a.map((_,i)=>i),(()=>{let p=[];h.ord.forEach((i,j)=>p[i]=ord[j]);return p})()]){
let mapped=Array(n).fill(0);for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(h.a[i]>>j&1)mapped[p[i]]|=1<<p[j];
relations++;let sub=true,sup=true;for(let i=0;i<n;i++){relationRows++;if(mapped[i]&~a[i])sub=false;if(a[i]&~mapped[i])sup=false}
if(sub)lb=Math.max(lb,h.k);if(sup&&h.k<ub){let c=Array(n);h.b.forEach((z,i)=>c[p[i]]=z);b=c;ub=h.k}
if(lb===ub)break}if(lb===ub)break}if(lb===ub)source='inclusion'}
if(lb<ub){v=solve(t,'cold',state);b=v.b;ub=v.k;source='fallback'}
if(!validColor(a,b,counters()))throw Error('invalid coloring');
if(policy==='inclusion'){let ar=archive.get(n)||[];ar.push({a:a.slice(),b:b.slice(),ord,k:ub});if(ar.length>16)ar.shift();archive.set(n,ar)}
out.push({seed:t.seed,taskK:t.k,n,k:ub,source,b})}
return {out,scans,relations,relationRows}}
let results={};for(let [name,tasks] of [['fresh',ts],['stress',stress]]){let ref=tasks.map(t=>reference(t.a));let x={};for(let p of ['cold','inclusion']){let r=run(tasks,p);if(r.out.some((t,i)=>t.k!==ref[i]))throw Error('reference');x[p]={...r,times:[]};for(let i=0;i<3;i++){let start=Date.now();for(let j=0;j<20;j++)run(tasks,p);x[p].times.push(Date.now()-start)}}results[name]=x}return results}
if(typeof module!=='undefined')module.exports={inclusionBench};