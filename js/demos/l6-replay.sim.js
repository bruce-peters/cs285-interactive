// Critic half: a rail with 9 positions. Action right or left, both work 90% of the time. The right end pays 10, the left end 0. gamma 0.95.
export const N=9,G=.95,PAY=10,OK=.9;
const go=(s,a,u)=>{const n=s+((u()<OK)===(a===1)?1:-1);return{n,r:n===N?PAY:0,end:n<0||n===N}};
export function truth(p){let V=new Float64Array(N);const Q=(s,a)=>[1,-1].reduce((x,d)=>{const n=s+d,w=(d===1)===(a===1)?OK:1-OK;return x+w*(n===N?PAY:n<0?0:G*V[n])},0);for(let k=0;k<3000;k++)for(let s=0;s<N;s++)V[s]=p*Q(s,1)+(1-p)*Q(s,0);return V}
// Buffer of transitions (s, a, r, s', and the action the collecting policy took next). share = part collected by the old policy.
export function buffer(n,share,pOld,pNew,u){const B=[];for(let i=0;i<n;i++){const p=u()<share?pOld:pNew,s=Math.floor(u()*N),a=u()<p?1:0,{n:s2,r,end}=go(s,a,u);B.push({s,a,r,s2,end,a2:u()<p?1:0})}return B}
// Fit to convergence. mode: 'V' (state values, target r+gV(s')), 'Qbuf' (Q, next action from the buffer), 'Q' (Q, next action from the current policy).
export function fit(B,mode,p){const v=mode==='V',C=v?N:2*N,k=b=>v?b.s:2*b.s+b.a,cnt=new Float64Array(C),R=new Float64Array(C),M=Array.from({length:C},()=>new Map());
  for(const b of B){const i=k(b);cnt[i]++;R[i]+=b.r;if(b.end)continue;const put=(j,w)=>M[i].set(j,(M[i].get(j)??0)+w);if(v)put(b.s2,1);else if(mode==='Qbuf')put(2*b.s2+b.a2,1);else{put(2*b.s2+1,p);put(2*b.s2,1-p)}}
  const X=new Float64Array(C);for(let t=0;t<600;t++)for(let i=0;i<C;i++){if(!cnt[i])continue;let y=R[i];for(const[j,w]of M[i])y+=G*w*X[j];X[i]=y/cnt[i]}
  return{X,V:v?[...X]:Array.from({length:N},(_,s)=>p*X[2*s+1]+(1-p)*X[2*s])}}
export const rms=(a,b)=>Math.sqrt(a.reduce((s,x,i)=>s+(x-b[i])**2,0)/a.length);

// Actor half: one number to choose, such as a grip force. Q(a) = -(a-BEST)^2 is known exactly, so any failure comes from the actor update.
export const BEST=5,SIG=.6,Q=a=>-((a-BEST)**2),Vpi=m=>-((m-BEST)**2)-SIG*SIG;
// Average over a batch of (a-mu)/sigma^2 * (Q(a)-V(pi)). acts: the actions used in the update.
export const grad=(mu,acts)=>acts.reduce((s,a)=>s+(a-mu)/SIG**2*(Q(a)-Vpi(mu)),0)/acts.length;
export const olds=(m,n,u)=>Array.from({length:n},()=>m+.5*u.normal());
export function step(mu,old,own,u,lr=.02){const acts=own?old.map(()=>mu+SIG*u.normal()):old,g=grad(mu,acts);return{mu:mu+Math.max(-.12,Math.min(.12,lr*g)),g,acts}}
