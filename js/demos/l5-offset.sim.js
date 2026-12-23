// Clip 2: one-number action a ~ N(m, s^2). theta = (m, log s). The reward is a hill plus a constant c.
export const HILL=.9,W=.55,START={m:0,s:.6},ALPHA=.2;
export const base=a=>2*Math.exp(-((a-HILL)**2)/(2*W*W))-1;           // from -1 (bad) to 1 (good)
export const weight=(a,c,ml)=>ml?1:base(a)+c;                        // what each sample's grad log pi gets multiplied by
export const score=(a,{m,s})=>[(a-m)/(s*s),((a-m)/s)**2-1];          // grad of log pi for m and for log s
export function gradient(A,c,ml,p=START){let g=0,h=0;for(const a of A){const w=weight(a,c,ml),[x,y]=score(a,p);g+=w*x/A.length;h+=w*y/A.length}return[g,h]}
export const draw=(N,u,p=START)=>Array.from({length:N},()=>p.m+p.s*u.normal());
export const step=(g,p=START,al=ALPHA)=>({m:p.m+al*g[0],s:Math.max(.12,Math.min(2,p.s*Math.exp(Math.max(-1.2,Math.min(1.2,al*g[1])))))});
// Exact mean and variance of one sample's push on m, by summing over a fine grid of actions.
export function exact(c,ml,p=START){let e=0,q=0;for(let i=-600;i<=600;i++){const z=i/100,a=p.m+p.s*z,d=Math.exp(-z*z/2)/Math.sqrt(2*Math.PI)/100,v=weight(a,c,ml)*z/p.s;e+=d*v;q+=d*v*v}return{mean:e,sd:Math.sqrt(q-e*e)}}
// The slide's three samples: one poor, two good.
export const TRIO=[-.75,.62,1.05];
