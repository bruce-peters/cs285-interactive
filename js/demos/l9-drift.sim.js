// Clip 2: 41 time steps, 9 lanes. In every lane the old policy steps left, stays or steps right. The new policy takes a share eps of that
// away and gives it to "right", so the two differ by a total variation of exactly eps in every state. No sampling: the chances are pushed forward exactly.
export const L=9,MID=4,T=40;
// steer: chance to step back toward the middle when off it. noise: chance of a random side step, shared by both policies.
export function policy(i,steer,noise){const p=[noise/2,1-noise,noise/2];if(i>MID){p[0]+=steer*p[1];p[1]*=1-steer}if(i<MID){p[2]+=steer*p[1];p[1]*=1-steer}return p}
export function shift(p,eps){const q=[...p];let e=eps;for(const k of[1,0]){const m=Math.min(e,q[k]);q[k]-=m;q[2]+=m;e-=m}return q}
export function forward(eps,steer,noise){const D=[Array.from({length:L},(_,i)=>+(i===MID))];
  for(let t=0;t<T;t++){const d=D[t],n=Array(L).fill(0);for(let i=0;i<L;i++){const p=shift(policy(i,steer,noise),eps);p.forEach((q,k)=>{n[Math.max(0,Math.min(L-1,i+k-1))]+=d[i]*q})}D.push(n)}return D}
export const tv=(a,b)=>a.reduce((m,x,i)=>m+Math.abs(x-b[i]),0)/2;
export const exactBound=(eps,t)=>1-(1-eps)**t;
