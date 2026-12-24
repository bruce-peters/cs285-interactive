// Lecture 19 clip 1. An arm slides a part from left to right in T steps. The state is the sideways position z on a grid.
// One grid step is CM = 2 cm. Each time step it shifts by a in {-2..2} grid steps. Reward: r = -w*CA*a^2 per step, and -w*CG*z^2 at the end (miss of the goal at z = 0).
// p(O_t | s, a) = exp(r) and a uniform prior over a, so p(path | O) is proportional to exp(sum of rewards).
export const T=20,A=[-2,-1,0,1,2],Z=11,CM=2,CA=.15,CG=.5,N=2*Z+1;
export const ret=(z,w)=>{let r=-w*CG*z[z.length-1]**2;for(let t=1;t<z.length;t++)r-=w*CA*(z[t]-z[t-1])**2;return r};
// Backward messages b[t][i] = p(O from step t on | z = i - Z), then sample forward from the exact posterior.
export function messages(w){const b=Array.from({length:T+1},()=>new Float64Array(N));for(let i=0;i<N;i++)b[T][i]=Math.exp(-w*CG*(i-Z)**2);
  for(let t=T-1;t>=0;t--)for(let i=0;i<N;i++){let s=0;for(const a of A){const j=i+a;if(j>=0&&j<N)s+=Math.exp(-w*CA*a*a)*b[t+1][j]/A.length}b[t][i]=s}return b}
export function sample(b,w,u){let i=Z;const z=[0];for(let t=0;t<T;t++){const p=A.map(a=>{const j=i+a;return j>=0&&j<N?Math.exp(-w*CA*a*a)*b[t+1][j]:0});let k=0,v=u()*p.reduce((x,y)=>x+y,0);while(k<A.length-1&&(v-=p[k])>0)k++;i+=A[k];z.push(i-Z)}return z}
// Exact spread (standard deviation in cm) of the runs at every step: forward pass under the posterior policy.
export function spread(b,w){let f=new Float64Array(N);f[Z]=1;const out=[0];for(let t=0;t<T;t++){const g=new Float64Array(N);for(let i=0;i<N;i++){if(!f[i])continue;let s=0;const p=A.map(a=>{const j=i+a,q=j>=0&&j<N?Math.exp(-w*CA*a*a)*b[t+1][j]:0;s+=q;return q});A.forEach((a,k)=>{if(p[k])g[i+a]+=f[i]*p[k]/s})}f=g;let m=0,v=0;for(let i=0;i<N;i++){m+=f[i]*(i-Z);v+=f[i]*(i-Z)**2}out.push(CM*Math.sqrt(v-m*m))}return out}
// The reader's own path: a detour of mid cm halfway, and a miss of end cm at the goal (it drifts there over the second half).
export const mine=(mid,end)=>Array.from({length:T+1},(_,t)=>(mid*Math.sin(Math.PI*t/T)+end*Math.max(0,(t-T/2)/(T/2)))/CM);
