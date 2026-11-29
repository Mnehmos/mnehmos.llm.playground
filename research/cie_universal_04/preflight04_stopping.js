function preflight04(){
 let seed=4404;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
 const levels=[9,17,33,65,129,257],amps=[.04,.08,.097,.101,.13,.20],eps=.1,rows=[];
 function residual(kind,amp){const k=1+Math.floor(rand()*7),phase=rand()*Math.PI*2,c=.1+.8*rand(),width=.025+.175*rand(),b=2+10*rand();
 if(kind===0)return {L:amp*2*Math.PI*k,f:x=>amp*Math.sin(2*Math.PI*k*x+phase),spec:{kind,amp,k,phase}};
 if(kind===1)return {L:amp*b,f:x=>amp*Math.tanh(b*(x-c)),spec:{kind,amp,b,c}};
 if(kind===2)return {L:amp/width,f:x=>amp*Math.max(0,1-Math.abs(x-c)/width),spec:{kind,amp,c,width}};
 return {L:amp*(2*Math.PI*k+b)/2,f:x=>amp*(Math.sin(2*Math.PI*k*x+phase)+Math.tanh(b*(x-c)))/2,spec:{kind,amp,k,phase,b,c}};
 }
 function check(max,fs,n){if(max.some(v=>v>eps))return "reject";if(max.every((v,i)=>v+fs[i].L/(2*(n-1))<=eps))return "accept";return "abstain"}
 for(let i=0;i<96;i++)for(let j=0;j<6;j++){let fs=[residual(i%4,amps[j]),residual((i+j+1)%4,amps[(j+Math.floor(rand()*6))%6])],max=[0,0],adaptive=null,cost=0;
 for(let n of levels){for(let k=0;k<n;k++){if(n!==9&&k%2===0)continue;let x=k/(n-1);for(let f=0;f<2;f++)max[f]=Math.max(max[f],Math.abs(fs[f].f(x)));cost++}let d=check(max,fs,n);if(adaptive===null&&(d!=="abstain"||n===257)){adaptive={decision:d,cost,n};break}}
 const fixedMax=[0,0];for(let k=0;k<257;k++)for(let f=0;f<2;f++)fixedMax[f]=Math.max(fixedMax[f],Math.abs(fs[f].f(k/256)));const fixed=check(fixedMax,fs,257),dense=[0,0];for(let k=-1;k<=4096;k++){let x=k<0?0:k===4096?1:(k+.5)/4096;for(let f=0;f<2;f++)dense[f]=Math.max(dense[f],Math.abs(fs[f].f(x)))}
 const exam=dense.every(v=>v<=eps)?"accept":"reject";rows.push({i,j,fs:fs.map(f=>({L:f.L,...f.spec})),...adaptive,fixed,dense,exam})}
 const counts=a=>Object.fromEntries(["accept","reject","abstain"].map(k=>[k,a.filter(v=>v===k).length]));
 return {summary:{n:rows.length,adaptive:counts(rows.map(r=>r.decision)),fixed:counts(rows.map(r=>r.fixed)),exam:counts(rows.map(r=>r.exam)),same:rows.filter(r=>r.decision===r.fixed).length,adaptiveEvals:rows.reduce((s,r)=>s+r.cost,0),fixedEvals:rows.length*257,examEvals:rows.length*4098,falseAccept:rows.filter(r=>r.decision==="accept"&&r.exam==="reject").length,falseReject:rows.filter(r=>r.decision==="reject"&&r.exam==="accept").length,abstainExamAccept:rows.filter(r=>r.decision==="abstain"&&r.exam==="accept").length,byLevel:levels.map(n=>[n,rows.filter(r=>r.n===n).length])},rows};
}
if(typeof module!=="undefined"){module.exports={preflight04};if(require.main===module)console.log(JSON.stringify(preflight04(),null,2));}
