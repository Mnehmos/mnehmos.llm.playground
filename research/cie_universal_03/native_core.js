function decode(s){let t="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",b=new Uint8Array(Math.floor(s.length*3/4)),a=0,v=0,i=0;for(let c of s){let q=t.indexOf(c);if(q<0)continue;v=(v<<6)|q;a+=6;if(a>=8){a-=8;b[i++]=(v>>>a)&255}}return b.subarray(0,i)}

function unpack(bytes){let d=new DataView(bytes.buffer,bytes.byteOffset,bytes.length),e=bytes.length-22;while(e>0&&d.getUint32(e,true)!==0x06054b50)e--;if(!e)throw Error("ZIP EOCD");let o=d.getUint32(e+16,true),n=d.getUint16(e+10,true),out=[],pickle="",sizes=[64,64,1600,64,448,7,512,12288,192,4096,64,12288,192,4096,64,16384,256,16384,64,832];for(let j=0;j<n;j++){let size=d.getUint32(o+24,true),len=d.getUint16(o+28,true),ext=d.getUint16(o+30,true),comm=d.getUint16(o+32,true),loc=d.getUint32(o+42,true),name=String.fromCharCode(...bytes.slice(o+46,o+46+len)),start=loc+30+d.getUint16(loc+26,true)+d.getUint16(loc+28,true);let m=name.match(/\/data\/(\d+)$/);if(name.endsWith("/data.pkl"))pickle=String.fromCharCode(...bytes.slice(start,start+Math.min(size,3000)));if(m&&+m[1]<20){let i=+m[1];if(size!==4*sizes[i]||d.getUint16(o+10,true)!==0)throw Error("storage "+i);out[i]=Float64Array.from({length:sizes[i]},(_,k)=>d.getFloat32(start+4*k,true))}o+=46+len+ext+comm}let names=["mask_c","mask_t","E_c.weight","E_t.weight","aux.weight","aux.bias","E_p.weight","attn1.qkv.weight","attn1.qkv.bias","attn1.o.weight","attn1.o.bias","attn2.qkv.weight","attn2.qkv.bias","attn2.o.weight","attn2.o.bias","W_in.weight","W_in.bias","W_out.weight","W_out.bias","W_U.weight"];let last=-1;for(let k of names){let p=pickle.indexOf(k,last+1);if(p<0)throw Error("pickle "+k);last=p}if(out.filter(Boolean).length!==20)throw Error("missing tensors");return out}

function linear(x,W,b,n){let r=new Float64Array(n),m=x.length;for(let i=0;i<n;i++){let z=b?b[i]:0,k=i*m;for(let j=0;j<m;j++)z+=W[k+j]*x[j];r[i]=z}return r}

function encode(w,tok){let x=tok.map((v,p)=>Float64Array.from({length:64},(_,j)=>w[2][v*64+j]*w[0][j]+w[3][j]*w[1][j]+w[6][p*64+j]));for(let a of [7,11]){let q=x.map(v=>linear(v,w[a],w[a+1],192));let next=[];for(let i=0;i<8;i++){let z=new Float64Array(64);for(let h=0;h<4;h++){let r=16*h,s=new Float64Array(8),max=-Infinity;for(let j=0;j<8;j++){let v=0;for(let k=0;k<16;k++)v+=q[i][r+k]*q[j][64+r+k];s[j]=v/4;max=Math.max(max,s[j])}let den=0;for(let j=0;j<8;j++){s[j]=Math.exp(s[j]-max);den+=s[j]}for(let j=0;j<8;j++){let p=s[j]/den;for(let k=0;k<16;k++)z[r+k]+=p*q[j][128+r+k]}}let o=linear(z,w[a+2],w[a+3],64);for(let j=0;j<64;j++)o[j]+=x[i][j];next.push(o)}x=next}return x[7]}

function makeP(kind){
 const sizes=[64,64,1600,64,448,7,512,12288,192,4096,64,12288,192,4096,64,16384,256,16384,64,832];
 let w=sizes.map(n=>new Float64Array(n));w[0].fill(1);w[1].fill(1);
 const set=(i,r,c,v)=>w[i][r*64+c]=Math.fround(v), dlog=Array(13).fill(0);
 for(let i=0,v=1;i<12;i++,v=v*2%13)dlog[v]=i;
 const theta=2*Math.PI/8;
 const pos=(a,b)=>{for(let i=0;i<8;i++){set(6,i,a,Math.cos(theta*i));set(6,i,b,Math.sin(theta*i));}};
 const rotary=(h,a,b)=>{let r=16*h;set(7,r,a,4000*Math.cos(theta));set(7,r,b,4000*Math.sin(theta));set(7,r+1,a,-4000*Math.sin(theta));set(7,r+1,b,4000*Math.cos(theta));set(7,64+r,a,1);set(7,65+r,b,1);};
 const srcs=[1,5,8],acc=[1,2,7],sinv=[1,11,6];
 function hats(tmax,out,infn,gate){
  let B=tmax+10;
  for(let j=-1;j<=tmax+1;j++){let u=j+1;infn(u,B);w[16][u]=-j;}
  for(let k=0,v=1;k<=tmax;k++,v=v*2%13){let i=(out+v)*256;w[17][i+k]+=1;w[17][i+k+1]-=2;w[17][i+k+2]+=1;}
  let u=tmax+3;gate(u);gate(u+1);w[16][u+1]=-1;w[17][out*256+u]=1;w[17][out*256+u+1]=-1;
  for(let c=0;c<13;c++)set(19,c,out+c,1);
 }
 if(kind==="C"){
  for(let i=0;i<13;i++)set(2,i,i,1);
  for(let i=0;i<3;i++){set(2,13+i,29+i,1);set(2,16+i,32+i,1);set(2,19+i,26+i,1);}
  set(2,22,35,1);pos(36,37);
  for(let h=0;h<4;h++){let r=16*h;rotary(h,36,37);for(let i=0;i<13;i++){set(7,128+r+i,i,1);if(h===0)set(9,i,r+i,1);}
   if(h){let flag=[30,31,33][h-1],scale=[5,8,2][h-1];set(7,r+2,flag,-12000);w[8][r+2]=12000;set(7,64+r+2,35,1);
     for(let j=0;j<13;j++)for(let i=0;i<13;i++)set(9,i,r+j,Number(i===j*scale%13)-Number(i===j));}
  }
  w[12][0]=2000;for(let i of [29,30,31,26,27,28])set(11,64,i,1);
  for(let i=0;i<13;i++){set(11,128+i,i,1);set(13,i,i,2);set(11,144+i,i,1);set(13,13+i,16+i,1);set(11,160+i,i,1);}
  for(let i=0;i<3;i++){set(11,141+i,26+i,1);set(13,26+i,13+i,2);set(11,80,32+i,1);}
  w[12][16]=2000;w[12][32]=2000;w[12][33]=1000;set(11,96,34,1);set(11,97,35,1);
  for(let j=0;j<13;j++)for(let i=0;i<13;i++)set(13,13+i,32+j,Number(i===j*7%13)-Number(i===j));
  let tmax=22+Math.max(...sinv.map(v=>dlog[v]));
  hats(tmax,38,(u,B)=>{for(let i=0;i<13;i++){set(15,u,i,dlog[i]);set(15,u,13+i,dlog[i]);}for(let i=0;i<3;i++)set(15,u,26+i,dlog[sinv[i]]);set(15,u,0,-B);set(15,u,13,-B);},u=>{set(15,u,0,1);set(15,u,13,1)});
 }else{
  for(let i=0;i<13;i++){set(2,i,0,dlog[i]);set(2,i,1,Number(i===0));}
  for(let i=0;i<3;i++){set(2,13+i,2,dlog[srcs[i]]);set(2,13+i,9,1);set(2,16+i,3,dlog[acc[i]]);set(2,16+i,10,1);set(2,19+i,4,dlog[sinv[i]]);}
  set(2,22,11,1);pos(12,13);
  for(let h=0;h<2;h++){let r=16*h;rotary(h,12,13);set(7,r+2,9+h,-12000);w[8][r+2]=12000;set(7,64+r+2,11,1);set(7,128+r,0,1);set(7,129+r,1,1);set(9,5+2*h,r,1);set(9,6+2*h,r+1,1);}
  [[[5,2],14],[[6],15],[[7,3],16],[[8],17],[[4],18]].forEach(([ins,out],r)=>{for(let i of ins)set(11,128+r,i,1);set(13,out,r,8);});
  hats(55,19,(u,B)=>{for(let i of [14,16,18])set(15,u,i,1);for(let i of [15,17])set(15,u,i,-B);},u=>{set(15,u,15,1);set(15,u,17,1);});
 }return w;
}
const sparseCache=new WeakMap();
function sparseLinear(x,W,b,n){let lists=sparseCache.get(W);if(!lists){lists=Array.from({length:n},(_,i)=>{let a=[];for(let j=0;j<x.length;j++){let v=W[i*x.length+j];if(v!==0)a.push(j,v);}return a;});sparseCache.set(W,lists);}let r=new Float64Array(n);for(let i=0;i<n;i++){let z=b?b[i]:0,a=lists[i];for(let j=0;j<a.length;j+=2)z+=x[a[j]]*a[j+1];r[i]=z;}return r;}
function allRows(){let fam=[],un=[];for(let m=0;m<13;m++)for(let mu=0;mu<3;mu++)for(let a=0;a<13;a++)for(let au=0;au<3;au++)for(let fu=0;fu<3;fu++)for(let order=0;order<2;order++){
 let t=order?[a,16+au,22,m,13+mu,23,19+fu,24]:[m,13+mu,22,a,16+au,23,19+fu,24],M=m*[1,5,8][mu]%13,A=a*[1,2,7][au]%13,S=[1,11,6][fu];
 ((mu===2&&m>=9)||(au===2&&a>=9)?un:fam).push({t,y:M*A*S%13,alien:(M+A+S)%13});}return {fam,un};}
function panels03(){let {fam,un}=allRows(),s=630031;function shuffle(a){for(let i=a.length-1;i>0;i--){s=(Math.imul(s,1664525)+1013904223)>>>0;let j=s%(i+1);[a[i],a[j]]=[a[j],a[i]]}}shuffle(fam);shuffle(un);return {train:fam.slice(0,128),cal:fam.slice(128,176),exam:[...fam.slice(176,240),...un.slice(0,64)]};}
function rebalanced(w){let q=w.map(x=>x.slice());for(let a of [7,11])for(let h=0;h<4;h++){let m=[0,0];for(let k=0;k<2;k++)for(let i=16*h+64*k;i<16*h+64*k+16;i++){m[k]=Math.max(m[k],Math.abs(q[a+1][i]));for(let j=0;j<64;j++)m[k]=Math.max(m[k],Math.abs(q[a][i*64+j]));}if(m[0]&&m[1]){let c=Math.fround(Math.sqrt(m[1]/m[0]));for(let k=0;k<2;k++)for(let i=16*h+64*k;i<16*h+64*k+16;i++){q[a+1][i]=Math.fround(k?q[a+1][i]/c:q[a+1][i]*c);for(let j=0;j<64;j++)q[a][i*64+j]=Math.fround(k?q[a][i*64+j]/c:q[a][i*64+j]*c);}}}return q;}
function gain(w,g){let q=w.slice();for(let a of [7,11]){q[a]=w[a].slice();q[a+1]=w[a+1].slice();for(let i=0;i<4096;i++)q[a][i]=Math.fround(q[a][i]*g);for(let i=0;i<64;i++)q[a+1][i]=Math.fround(q[a+1][i]*g);}return q;}
function argmax(x){let j=0;for(let i=1;i<x.length;i++)if(x[i]>x[j])j=i;return j;}
function baseState(w,p,lin=linear,enc=encode){let h=enc(w,p.t),z=lin(h,w[15],w[16],256),r=lin(z.map(x=>Math.max(0,x)),w[17],w[18],64);for(let j=0;j<64;j++)r[j]+=h[j];return {...p,h,z,r,old:lin(r,w[19],null,13)};}

const encodeSparse=function(w,tok){let x=tok.map((v,p)=>Float64Array.from({length:64},(_,j)=>w[2][v*64+j]*w[0][j]+w[3][j]*w[1][j]+w[6][p*64+j]));for(let a of [7,11]){let q=x.map(v=>sparseLinear(v,w[a],w[a+1],192));let next=[];for(let i=0;i<8;i++){let z=new Float64Array(64);for(let h=0;h<4;h++){let r=16*h,s=new Float64Array(8),max=-Infinity;for(let j=0;j<8;j++){let v=0;for(let k=0;k<16;k++)v+=q[i][r+k]*q[j][64+r+k];s[j]=v/4;max=Math.max(max,s[j])}let den=0;for(let j=0;j<8;j++){s[j]=Math.exp(s[j]-max);den+=s[j]}for(let j=0;j<8;j++){let p=s[j]/den;for(let k=0;k<16;k++)z[r+k]+=p*q[j][128+r+k]}}let o=sparseLinear(z,w[a+2],w[a+3],64);for(let j=0;j<64;j++)o[j]+=x[i][j];next.push(o)}x=next}return x[7]};
if(typeof module!=="undefined")module.exports={decode,unpack,linear,encode,encodeSparse,makeP,allRows,panels03,rebalanced,gain,argmax,baseState,sparseLinear};
