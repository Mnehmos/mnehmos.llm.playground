function witnesses04(){
 const obs=[0,.25,.5,.75,1],bump=x=>Math.max(0,1-16*Math.abs(x-.375)),s=[0,.125,.25,.375,.5,.75,1],out=[];
 for(const a of [.9,1,1.01]){let x=0,y=0,b=0;for(let t=1;t<=512;t++){x=a*x;y=a*y+1e-6;b=Math.abs(a)*b+1e-6;if([1,8,32,128,512].includes(t))out.push({a,t,error:Math.abs(y-x),bound:b})}}
 const r={singular:[0,.01,.1,1].map(t=>({t,linearPredictedOld:0,oldActual:t*t,newLoss:(t-1)**2})),circle:[0,.1,1,Math.PI].map(t=>({t,old:Math.cos(t)**2+Math.sin(t)**2,new:Math.sin(t),targetResidual:2-Math.sin(t)})),disconnected:{start:1,endpoint:-1,old:1,minimumBarrier:1},observations:obs.map(x=>[x,bump(x)]),unseenBump:s.map(x=>[x,bump(x)]),consumer:{fiber:[[0,-1],[0,1]],old:[0,0],future:[-1,1],minimaxError:1},recurrence:out,outputCollision:{initialOutputs:[0,0],states:[[0,-1],[0,1]],nextOutputs:[-1,1]}};
 if(r.observations.some(x=>x[1]!==0)||out.some(x=>x.error>x.bound+1e-12))throw Error("witness failed");return r;
}
if(typeof module!=="undefined"){module.exports={witnesses04};if(require.main===module)console.log(JSON.stringify(witnesses04(),null,2));}
