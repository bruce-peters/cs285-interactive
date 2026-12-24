// A 60-step job. At every step the arm picks one of two grips, and the right one pays 1. Each step has its own setting theta_t, as if every step were a new state.
// The gap between the two grips' Q values is exactly 1 at every step, so the exact gradient for theta_t is weight_t * p(1-p).
export const T=60;
export const weight=(t,g,opt)=>opt==='two'?g**(t-1):1;
export function train(g,opt,n,lr=.1){return Array.from({length:T},(_,i)=>{let th=0;const w=weight(i+1,g,opt);for(let k=0;k<n;k++){const p=1/(1+Math.exp(-th));th+=lr*w*p*(1-p)}return 1/(1+Math.exp(-th))})}
// The other reading of gamma: at every step the robot survives with chance gamma. Share of n robots still running at step t.
export function alive(g,n,u){const A=new Float64Array(T);for(let k=0;k<n;k++)for(let t=0;t<T;t++){if(t&&u()>=g)break;A[t]+=1/n}return A}
export const total=(p,g)=>p.reduce((s,x,i)=>s+x*g**i,0);
