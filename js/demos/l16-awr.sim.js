// Advantage weighting on logged grips along a tool. x = where the hand closed, -1.5 to 1.5. r = what the grip was worth, with luck in it.
export const LO=-1.5,HI=1.5,NG=121,xs=Array.from({length:NG},(_,i)=>LO+(HI-LO)*i/(NG-1)),dx=(HI-LO)/(NG-1),LUCK=.35;
// true average result: fine near the handle at 0.7, poor in the middle, fair at -0.7
export const real=x=>.3*Math.exp(-(((x+.75)/.3)**2))+.9*Math.exp(-(((x-.7)/.22)**2));
export function logs(n,u){return Array.from({length:n},()=>{const g=u(),x=Math.max(LO,Math.min(HI,g<.6?-.6+.38*u.normal():.45+.35*u.normal()));return{x,r:real(x)+LUCK*u.normal()}})}
const K=(d,h)=>Math.exp(-.5*(d/h)**2);
// Critic: a smooth fit of the results (ridge regression on 13 bumps). It averages the luck of neighbours away.
export function critic(D){const m=13,c=Array.from({length:m},(_,i)=>LO+(HI-LO)*i/(m-1)),f=x=>c.map(k=>K(x-k,.2)),A=Array.from({length:m},(_,i)=>Array.from({length:m+1},(_,j)=>i===j?.15:0));for(const d of D){const p=f(d.x);for(let i=0;i<m;i++){for(let j=0;j<m;j++)A[i][j]+=p[i]*p[j];A[i][m]+=p[i]*d.r}}
  for(let i=0;i<m;i++)for(let k=0;k<m;k++)if(k!==i){const t=A[k][i]/A[i][i];for(let j=i;j<=m;j++)A[k][j]-=t*A[i][j]}const w=A.map((r,i)=>r[m]/r[i]);return x=>f(x).reduce((v,p,i)=>v+p*w[i],0)}
// weights exp(A / lambda), with A = result - V, or A = Q(x) - V from the critic. V = average result here, since there is one situation.
export function weights(D,lam,Q){const q=D.map(d=>Q?Q(d.x):d.r),V=q.reduce((a,b)=>a+b)/q.length,A=q.map(v=>v-V),m=Math.max(...A),w=A.map(a=>Math.exp((a-m)/lam)),s=w.reduce((a,b)=>a+b);return{V,A,w:w.map(v=>v/s),ess:s*s/w.reduce((a,b)=>a+b*b,0)}}
// The policy: weighted maximum likelihood for a smooth density (a bump of width h on every grip, times its weight).
export function policy(D,w,h=.07){const p=xs.map(x=>D.reduce((a,d,i)=>a+w[i]*K(x-d.x,h),0)),z=p.reduce((a,b)=>a+b)*dx;return p.map(v=>v/z)}
export const value=p=>p.reduce((a,v,i)=>a+v*real(xs[i])*dx,0);
