function audit(){
const atoms=[0xaaaa,0xcccc,0xf0f0,0xff00], [a,b,c,d]=atoms,p=a^b,q=c&d,r=a|c,u=p^c,v=q&b,w=r^d,targets=[p,q,r,u,v,w,u|d,v^a,w&b,(a&d)^(b|c)];
const levels=[atoms],seen=new Set(atoms);
for(let n=1;n<=6;n++){const next=new Set();for(let i=0;i<n;i++){let j=n-1-i;if(i>j)continue;for(let x of levels[i])for(let y of levels[j])for(let m of [x&y,x|y,x^y])if(!seen.has(m))next.add(m);}levels.push([...next]);for(let m of next)seen.add(m);}
const rows=[];let full=0,incremental=0;
for(let [origin,missing] of [['T307',[5]],['H6301',[6,11]],['P_C',[11]]])for(let k=0;k<10;k++){
let t=targets[k],mask=65535;for(let i of missing)mask^=1<<i;
let start=k<3?1:k<6?2:3, survivors=[],history=[];
for(let cap=start;cap<=6;cap++){let all=levels.slice(0,cap+1).flat(),fresh=cap===start?all:levels[cap],test=m=>(m&mask)===(t&mask);let baseline=all.filter(test);survivors.push(...fresh.filter(test));if(baseline.join()!=survivors.join())throw Error('mismatch');full+=all.length;incremental+=fresh.length;history.push({cap,full:all.length,incremental:fresh.length,survivors:survivors.length});}
let valid=[];for(let s=0;s<1<<missing.length;s++){let probe=0;for(let j=0;j<missing.length;j++)if(s>>j&1)probe|=1<<missing[j];if(survivors.every(m=>((m^t)&probe)!==0||m===t))valid.push(missing.filter((_,j)=>s>>j&1));}
valid.sort((a,b)=>a.length-b.length);rows.push({origin,k,history,survivors,minimumProbes:valid[0],allOptimal:valid.filter(x=>x.length===valid[0].length)});}
return {levels:levels.map(x=>x.length),full,incremental,rows};}
console.log(JSON.stringify(audit(),null,2));