// Exact dyadic finite horizon audit; no neural training.
// node research/cie_n02_capacity/audit.js
function audit(){
 function law(t,p){let a=[1];for(let i=0;i<t;i++){let b=Array(a.length+1).fill(0);a.forEach((v,j)=>{b[j]+=v*(4-p);b[j+1]+=v*p});a=b}return a}
 function calc(t1,t2,c,k,p1,p2,g1,g2){
  let w=4**(t1+t2),a=law(t1,p1),b=law(t2,p2),base=0,res=0,lost=0,late=0;
  for(let x=0;x<a.length;x++)for(let y=0;y<b.length;y++){
   let m=a[x]*b[y],e=Math.min(c,x),f=Math.min(c-k,x),u=Math.min(c-e,y),v=Math.min(c-f,y);
   base+=m*(g1*e+g2*u);res+=m*(g1*f+g2*v);lost+=m*(e-f);late+=m*(v-u);
  }
  // Independent timeline recursion. At each attempt an unseen Bernoulli outcome
  // consumes a unit only on success. Integer numerator with remaining denominator 4^n.
  let T=t1+t2,cache=new Map();
  function rec(i,s,mode){if(i===T)return 0;let key=[i,s,mode].join();if(cache.has(key))return cache.get(key);
   let p=i<t1?p1:p2,g=i<t1?g1:g2,skip=4*rec(i+1,s,mode);
   let take=s===0?skip:p*(g*4**(T-i-1)+rec(i+1,s-1,mode))+(4-p)*rec(i+1,s,mode);
   let val=mode==='dp'?Math.max(skip,take):s===0||(mode==='reserve'&&i<t1&&s<=k)?skip:take;
   cache.set(key,val);return val;
  }
  let oracle=rec(0,c,'dp');
  if(base!==rec(0,c,'all')||res!==rec(0,c,'reserve')||res-base!==g2*late-g1*lost||oracle<res||oracle<base)throw Error('parity');
  return {base:base/w,res:res/w,lost:lost/w,late:late/w,delta:(res-base)/w,dp:oracle/w};
 }
 let n=0,win=0,lose=0,tie=0,short=0,maxRegret=0;
 for(let t1=1;t1<=4;t1++)for(let t2=1;t2<=4;t2++)for(let c=1;c<=4;c++)for(let k=0;k<=c;k++)for(let p1=1;p1<=4;p1++)for(let p2=1;p2<=4;p2++)for(let g1 of [1,2])for(let g2 of [3,8]){
  let z=calc(t1,t2,c,k,p1,p2,g1,g2);n++;if(z.delta>0)win++;else if(z.delta<0)lose++;else tie++;
  if(k>0&&p1*t1>4*c&&z.delta<0)short++;
  maxRegret=Math.max(maxRegret,z.dp-z.res);
 }
 // Certain early supply, insufficient late supply despite larger per-success payoff.
 let shortage=calc(3,1,2,1,4,1,2,6),certain=calc(4,4,2,1,4,4,2,12);
 // Numerical tolerance does not imply argmax preservation, and vice versa.
 let pred=x=>x.indexOf(Math.max(...x));
 let a=[0.500001,0.5],b=[0.5,0.500001],d=[10,0.5];
 let preservation={smallChange:Math.max(...a.map((v,i)=>Math.abs(v-b[i]))),smallFlip:pred(a)!==pred(b),largeChange:Math.max(...a.map((v,i)=>Math.abs(v-d[i]))),largeSame:pred(a)===pred(d)};
 return {n,win,lose,tie,short,maxRegret,shortage,certain,preservation};
}
if(require.main===module) console.log(JSON.stringify(audit(),null,2));
module.exports={audit};