// Lecture 18, 2026 page. Diffusion as a VAE with K hidden layers, in one dimension, computed on a grid (no sampling, no network).
// Data: demos pass a mug on the left or right. q adds noise in K steps until nothing is left. p undoes it, one bell curve per step.
export const MU=.75,SD=.13,L=3.6,N=181,H=2*L/(N-1),grid=Float64Array.from({length:N},(_,i)=>-L+i*H);
const g=(x,m,v)=>Math.exp(-((x-m)**2)/(2*v))/Math.sqrt(2*Math.PI*v);
// share of the data left after layer k of K (alpha-bar). Layers are evenly spaced in log(signal/noise), the last one is always the same.
const A0=.995,AK=.0025;export const left=(k,K)=>{if(k===0)return 1;if(K===1)return AK;const l=(a)=>Math.log(a/(1-a)),t=(k-1)/(K-1),v=l(A0)+(l(AK)-l(A0))*t;return 1/(1+Math.exp(-v))};
export const q0=x=>.5*g(x,-MU,SD*SD)+.5*g(x,MU,SD*SD);
export const qk=(x,k,K)=>{const a=left(k,K),v=a*SD*SD+1-a,m=Math.sqrt(a)*MU;return.5*g(x,-m,v)+.5*g(x,m,v)};
// exact mean and variance of q(a_{k-1} | a_k): per hump a product of bells, then mixed
export function back(y,k,K){const a=left(k,K),b=left(k-1,K),r=a/b,n=1-r,vb=b*SD*SD+1-b;let W=0,m=0,s=0;const c=[];
  for(const sgn of[-1,1]){const mb=sgn*Math.sqrt(b)*MU,vy=r*vb+n,w=g(y,Math.sqrt(r)*mb,vy),gain=Math.sqrt(r)*vb/vy,pm=mb+gain*(y-Math.sqrt(r)*mb),pv=vb*n/vy;W+=w;m+=w*pm;s+=w*(pv+pm*pm);c.push([w,pm,pv])}
  if(W<1e-300){const side=y>0?1:0;return{m:c[side][1],v:c[side][2],c:[[side?0:1,c[0][1],c[0][2]],[side?1:0,c[1][1],c[1][2]]]}}
  m/=W;return{m,v:s/W-m*m,c:c.map(([w,a1,b1])=>[w/W,a1,b1])}}
export function model(K){const layers=[];let p=grid.map(x=>g(x,0,1));layers[K]=p;let kl=0;const steps=[];
  {let s=0;for(let i=0;i<N;i++){const q=qk(grid[i],K,K);if(q>1e-200)s+=q*Math.log(q/p[i])*H}kl+=s}
  for(let k=K;k>=1;k--){const nx=new Float64Array(N),post=[];let s=0;
    for(let j=0;j<N;j++){const o=back(grid[j],k,K);post.push(o);const w=p[j]*H;if(w>1e-14){const sd=Math.sqrt(o.v),lo=Math.max(0,Math.floor((o.m-7*sd+L)/H)),hi=Math.min(N-1,Math.ceil((o.m+7*sd+L)/H));let t=0;const row=[];for(let i=lo;i<=hi;i++){const d=g(grid[i],o.m,o.v);row.push(d);t+=d*H}const fix=sd<H?1/t:1;for(let i=lo;i<=hi;i++)nx[i]+=w*row[i-lo]*fix}
      const qw=qk(grid[j],k,K)*H;if(qw>1e-8){let e=0,sd=Math.sqrt(o.v),h=sd/8;for(let z=o.m-6*sd;z<=o.m+6*sd;z+=h){const d=o.c[0][0]*g(z,o.c[0][1],o.c[0][2])+o.c[1][0]*g(z,o.c[1][1],o.c[1][2]);if(d>1e-200)e+=d*Math.log(d/g(z,o.m,o.v))*h}s+=qw*e}}
    kl+=s;steps[k]={post,kl:s};p=nx;layers[k-1]=p}
  let best=0,ll=0;for(let i=0;i<N;i++){const q=q0(grid[i]);if(q>1e-200){best+=q*Math.log(q)*H;ll+=q*Math.log(Math.max(p[i],1e-300))*H}}
  let mug=0;for(let i=0;i<N;i++)if(Math.abs(grid[i])<.35)mug+=p[i]*H;
  return{K,layers,steps,best,ll,bound:best-kl,mug}}
// one sampled chain, from noise a_K to an action a_0
export function chain(M,u){let a=u.normal();const out=[a];for(let k=M.K;k>=1;k--){const o=back(a,k,M.K);a=o.m+Math.sqrt(o.v)*u.normal();out.push(a)}return out}
