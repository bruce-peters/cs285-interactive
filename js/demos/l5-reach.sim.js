// Clips 3 and 4: a T-step reach. theta = w, the point on the table the policy steers to.
// a_t ~ N(K (w - s_t), SG^2 I), s_{t+1} = s_t + a_t, and each step costs the distance to the goal.
export const K=.2,SG=.09,S0=[-1.5,.75],GOAL=[1.1,-.45],W0=[.1,.35];
export function rollout(w,T,u){let x=S0[0],z=S0[1];const S=[[x,z]],E=[],R=[];for(let t=0;t<T;t++){const e=u.normal(),f=u.normal();x+=K*(w[0]-x)+SG*e;z+=K*(w[1]-z)+SG*f;S.push([x,z]);E.push([e,f]);R.push(-Math.hypot(x-GOAL[0],z-GOAL[1]))}return{S,E,R}}
// grad of log pi(a_t|s_t) for w is K (a_t - mean) / SG^2 = (K / SG) * noise_t
const G=K/SG;
export const credit=(R,togo)=>{const T=R.length,Q=new Array(T);let q=0;for(let t=T-1;t>=0;t--){q+=R[t];Q[t]=q}return togo?Q:Q.map(()=>Q[0])};
export function grad(r,Q){let a=0,b=0;for(let t=0;t<Q.length;t++){a+=G*r.E[t][0]*Q[t];b+=G*r.E[t][1]*Q[t]}return[a,b]}
// Average credit at each step: the simple baseline. 
export const meanCredit=C=>C[0].map((_,t)=>C.reduce((a,c)=>a+c[t],0)/C.length);
