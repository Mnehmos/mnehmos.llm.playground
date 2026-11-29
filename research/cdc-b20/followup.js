"use strict";
function followB20(fresh,history,saved,primaryRows){
 const ids=Array.from({length:169},(_,i)=>i),grid=ids.map(i=>[Math.floor(i/13),i%13]),mod=x=>(x%13+13)%13;
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const consumers=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 const actions=[];for(let o=0;o<6;o++)for(let side=0;side<2;side++)for(let reverse=0;reverse<2;reverse++)actions.push({o,side,reverse});
 const bits=Array.from({length:36},(_,i)=>1n<<BigInt(i)),seqs=[[[0,[]]]];
 for(let d=1;d<=3;d++)seqs.push(seqs[d-1].flatMap(([c,s])=>actions.map((_,i)=>[c*25+i+1,[...s,i]])));
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function bin(o,a,b,c){c.binary++;return ops[o](a,b)}
 function app(o,side,reverse,z,x,y,c){let w=side?y:x;return reverse?bin(o,w,z,c):bin(o,z,w,c)}
 function output(g,z,x,y,c){c.consumer++;return consumers[g](z,x,y)}
 function prefix(t,p,k,c){let [x,y]=grid[k],s=t.a.steps[1],z=bin(Math.floor(p/6),x,y,c);return app(p%6,s.s,s.r,z,x,y,c)}
 function predict(t,n,k,c){let p=Math.floor(n/100000),rest=n%100000,g=Math.floor(rest/16000),seq=[],code=rest%16000;for(;code;code=Math.floor(code/25))seq.unshift(code%25-1);let [x,y]=grid[k],z=prefix(t,p,k,c);for(let i of seq){let a=actions[i];z=app(a.o,a.side,a.reverse,z,x,y,c)}return output(g,z,x,y,c)}
 function backwards(t,obs){
 const c={binary:0,consumer:0,maskLookups:0,maskHits:0,maskEntries:0,inverseLookups:0,inverseHits:0,inverseEntries:0,indexBuilds:0,indexEntries:0,unionLookups:0,unionHits:0,unionEntries:0,bitUnions:0,bitIntersections:0,stateTests:0,groups:0,pairs:0,rowTests:0,outputDecodes:0};
 const row=obs.map(k=>({k,xy:grid[k],label:t.y[k],masks:new Map(),inv:new Map(),unions:new Map(),index:null}));
 function maskAt(r,g,seq,code){let cacheKey=g*16000+code;c.maskLookups++;if(r.masks.has(cacheKey)){c.maskHits++;return r.masks.get(cacheKey)}
 let [x,y]=r.xy,m=0;if(seq.length===0){for(let z=0;z<13;z++){c.stateTests++;if(output(g,z,x,y,c)===r.label)m|=1<<z}}else{
 let i=seq[0],tail=code%25**(seq.length-1),target=maskAt(r,g,seq.slice(1),tail);
 if(target){const key=i*8192+target;c.inverseLookups++;if(r.inv.has(key)){c.inverseHits++;m=r.inv.get(key)}else{let a=actions[i];for(let z=0;z<13;z++){c.stateTests++;if((1<<app(a.o,a.side,a.reverse,z,x,y,c))&target)m|=1<<z}r.inv.set(key,m);c.inverseEntries++}}}
 r.masks.set(cacheKey,m);c.maskEntries++;return m}
 function indexUnion(r,m){c.unionLookups++;if(r.unions.has(m)){c.unionHits++;return r.unions.get(m)}
 if(r.index===null){r.index=Array(13).fill(0n);for(let p=0;p<36;p++){r.index[prefix(t,p,r.k,c)]|=bits[p];c.bitUnions++}c.indexBuilds++;c.indexEntries+=13}
 let b=0n;for(let z=0;z<13;z++)if(m&(1<<z)){b|=r.index[z];c.bitUnions++}r.unions.set(m,b);c.unionEntries++;return b}
 let found=[];
 for(let len=0;len<=3;len++)for(let g=0;g<6;g++){let budget=3-len-Number(g!==t.a.g);if(budget<0)continue;
 let eligible=[];for(let p=0;p<36;p++){if(Number(Math.floor(p/6)!==t.a.steps[0].o)+Number(p%6!==t.a.steps[1].o)<=budget)eligible.push(p)}
 let start=eligible.reduce((m,p)=>m|bits[p],0n);
 for(let [code,seq] of seqs[len]){c.groups++;c.pairs+=eligible.length;let possible=start;
 for(let r of row){c.rowTests++;possible&=indexUnion(r,maskAt(r,g,seq,code));c.bitIntersections++;if(!possible)break}
 if(possible)for(let p of eligible){c.outputDecodes++;if(possible&bits[p])found.push(p*100000+g*16000+code)}}}
 found.sort((a,b)=>a-b);return {found,c}}
 const rows=[],replay=[],refinement=[];
 for(const record of saved){
 const panel=record.split==="fresh"?fresh:history,t=panel[record.j],obs=shuffle(ids,rng(t.seed)).slice(0,16),remaining=ids.filter(k=>!obs.includes(k));
 const pRow=primaryRows.find(x=>x.split===record.split&&x.j===record.j&&x.mode==="hybrid");if(!pRow)throw Error("missing primary");
 if(record.split==="B19-replay"){let result=backwards(t,obs);if(result.found.length!==record.ids.length||result.found.some((v,i)=>v!==record.ids[i]))throw Error("backward replay mismatch");replay.push({j:record.j,seed:t.seed,depth:t.depth,...result.c})}
 const compute={binary:0,consumer:0},classes=new Map();let trueSyntax=0;
 for(let n of record.ids){let pred=remaining.map(k=>predict(t,n,k,compute)),key=pred.join(",");if(!classes.has(key))classes.set(key,{pred,n:0});classes.get(key).n++;if(pred.every((v,i)=>v===t.y[remaining[i]]))trueSyntax++}
 if(classes.size!==pRow.behaviors||trueSyntax!==pRow.truth)throw Error("behavior replay mismatch");
 const models=[...classes.values()],pool=shuffle(remaining,rng(t.seed+820021)).slice(0,48),terminal=remaining.filter(k=>!pool.includes(k)),ind=new Map(remaining.map((k,i)=>[k,i]));
 function evaluate(a){return {classes:a.length,correct:a.length===1&&remaining.every((k,i)=>a[0].pred[i]===t.y[k]),terminalCorrect:a.length===1&&terminal.every(k=>a[0].pred[ind.get(k)]===t.y[k])}}
 for(let mode of ["random","entropy"]){let active=models.slice(),available=pool.slice(),labels=0,scoreReads=0,filterReads=0,entropyScores=0,trace=[],snap=[{cap:0,labels,...evaluate(active),scoreReads,filterReads,entropyScores}];
 for(let n=1;n<=8;n++){if(active.length){let q=available[0];
 if(mode==="entropy"&&active.length>1){let best=-1;for(let k of available){let hist=Array(13).fill(0);for(let m of active){hist[m.pred[ind.get(k)]]++;scoreReads++}let score=0;for(let f of hist)if(f){let p=f/active.length;score-=p*Math.log(p)}entropyScores++;if(score>best){best=score;q=k}}}
 let y=t.y[q];labels++;available=available.filter(k=>k!==q);active=active.filter(m=>{filterReads++;return m.pred[ind.get(q)]===y});trace.push({q,y,remaining:active.length})}
 if([1,2,4,8].includes(n))snap.push({cap:n,labels,...evaluate(active),scoreReads,filterReads,entropyScores})}
 refinement.push({split:record.split,j:record.j,seed:t.seed,depth:t.depth,mode,trace,snap})}
 rows.push({split:record.split,j:record.j,seed:t.seed,depth:t.depth,syntax:record.ids.length,behaviors:classes.size,trueSyntax,compute})
 }
 let summary=[];for(let split of ["fresh","B19-replay","all"])for(let mode of ["random","entropy"])for(let cap of [0,1,2,4,8]){let a=refinement.filter(x=>(split==="all"||x.split===split)&&x.mode===mode).map(x=>({...x.snap.find(s=>s.cap===cap),depth:x.depth}));let sum=k=>a.reduce((s,x)=>s+Number(x[k]),0);summary.push({split,mode,cap,n:a.length,correct:sum("correct"),falseAccept:a.filter(x=>x.classes===1&&!x.correct).length,ambiguous:a.filter(x=>x.classes>1).length,empty:a.filter(x=>!x.classes).length,negativeFalse:a.filter(x=>x.depth===4&&x.classes===1&&!x.correct).length,labels:sum("labels"),scoreReads:sum("scoreReads"),filterReads:sum("filterReads"),entropyScores:sum("entropyScores")})}
 const rc={};for(let r of replay)for(let [k,v] of Object.entries(r))if(!["j","seed","depth"].includes(k))rc[k]=(rc[k]||0)+v;
 return {replayCount:replay.length,replayTotals:rc,predictionCosts:{binary:rows.reduce((s,x)=>s+x.compute.binary,0),consumer:rows.reduce((s,x)=>s+x.compute.consumer,0)},summary,replay,rows,refinement}
}
const h=require("../cdc-b19/targets.json");console.log(JSON.stringify(followB20(require("./fresh_targets.json"),h,[0,80].flatMap(i=>require("./survivor_sets_"+i+".json")),[0,80,160,240,320].flatMap(i=>require("./rows_"+i+".json"))),null,2));
