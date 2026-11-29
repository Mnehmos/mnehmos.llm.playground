function algebra(prior){
const pop=m=>m.toString(2).replace(/0/g,"").length,targets=Array.from({length:65536},(_,m)=>m).filter(m=>prior.tables.cold[m]!==".");
let out=[];
for(let s of prior.summaries){
 let leaves=s.prefix,k=s.k,mon=new Uint16Array(1<<k),ops=0,basisXors=0,solveXors=0,provenanceXors=0,solveProvenanceXors=0,piv=Array(16).fill(null),selected=[],rows=[],checks=0;
 mon[0]=65535;for(let m=1;m<mon.length;m++){let bit=m&-m,j=31-Math.clz32(bit),rest=m^bit;if(rest){mon[m]=mon[rest]&leaves[j];ops++;}else mon[m]=leaves[j];}
 let order=Array.from({length:mon.length-1},(_,i)=>i+1).sort((a,b)=>pop(a)-pop(b)||a-b);
 for(let m of order){let v=mon[m],c=0;for(let bit=15;bit>=0;bit--)if(v>>bit&1){if(piv[bit]){v^=piv[bit].v;c^=piv[bit].c;basisXors++;provenanceXors++;}else{c^=1<<selected.length;selected.push(m);piv[bit]={v,c};break;}}}
 let successes=0,fail=0,unreachableClosed=0,maxCost=0,totalCost=0,totalExact=0,comparable=0,below=0,equal=0,above=0,examples=[],hist={};
 for(let m of targets){let v=m,c=0;for(let bit=15;bit>=0;bit--)if(v>>bit&1){if(!piv[bit])break;v^=piv[bit].v;c^=piv[bit].c;solveXors++;solveProvenanceXors++;}
 if(v){fail++;rows.push([m,-1,0]);continue;}
 let terms=selected.filter((_,i)=>c>>i&1),cost=terms.length?terms.reduce((sum,t)=>sum+pop(t)-1,0)+terms.length-1:1;
 for(let x=0;x<16;x++){let value=0;for(let t of terms){let prod=1;for(let j=0;j<k;j++)if(t>>j&1)prod&=leaves[j]>>x&1;value^=prod;}if(value!==(m>>x&1))throw Error("algebra mismatch");checks++;}
 successes++;totalCost+=cost;maxCost=Math.max(cost,maxCost);let exact=prior.tables["only"+k][m];if(exact==="."){unreachableClosed++;if(examples.length<5)examples.push({m,cost,terms});}else{let e=Number(exact);totalExact+=e;comparable++;if(cost<e)throw Error("optimal contradiction");if(cost===e)equal++;else above++;}
 hist[cost]=(hist[cost]||0)+1;rows.push([m,cost,c]);}
 if(successes!==s.only.sufficientCount||unreachableClosed!==s.only.unreachable)throw Error("sufficiency mismatch");
 out.push({k,rank:selected.length,selected,monomialAND:ops,basisXors,provenanceXors,solveXors,solveProvenanceXors,successes,fail,unreachableClosed,checks,maxCost,totalCost,totalExact,comparable,equal,above,examples,hist,rows});
}
return out;}

const prior=require('./results.json');prior.summaries=[{k:4,prefix:[43690,52428,61680,65280],only:{sufficientCount:22648,unreachable:0}}];prior.tables.only4=prior.tables.cold;console.log(JSON.stringify(algebra(prior)));