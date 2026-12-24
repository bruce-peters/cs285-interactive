// 2026 extra, lecture 9: one batch of tries, K gradient steps on it. The policy is a Gaussian over spots on the table with a center and a width per direction.
export const START={m:[-.75,.35],s:[.42,.42]},X=[-1.8,1.8],Z=[-1.15,1.15],FLOOR=.03;
const BUMPS=[[.2,-.15,.5,1],[-1.2,-.7,.45,-.6]];
export const reward=(x,z)=>BUMPS.reduce((r,[a,b,w,h])=>r+h*Math.exp(-((x-a)**2+(z-b)**2)/(2*w*w)),0);
// average reward in closed form (a Gaussian bump averaged over a Gaussian policy)
export const J=({m,s})=>BUMPS.reduce((r,[a,b,w,h])=>{const p=w*w+s[0]*s[0],q=w*w+s[1]*s[1];return r+h*w*w/Math.sqrt(p*q)*Math.exp(-((m[0]-a)**2)/(2*p)-((m[1]-b)**2)/(2*q))},0);
export const NOISE=.5;                                  // scores are noisy: a poor spot can look good once
export function tries(u,n,P0=START){const {m,s}=P0,P=Array.from({length:n},()=>[m[0]+s[0]*u.normal(),m[1]+s[1]*u.normal()]),R=P.map(q=>reward(...q)+NOISE*u.normal()),b=R.reduce((a,x)=>a+x,0)/n,sd=Math.sqrt(R.reduce((a,x)=>a+(x-b)**2,0)/n);return P.map((q,i)=>({a:q,r:R[i],A:(R[i]-b)/sd}))}
const logp=({m,s},a)=>-((a[0]-m[0])**2)/(2*s[0]**2)-((a[1]-m[1])**2)/(2*s[1]**2)-Math.log(s[0]*s[1]);
export const ratio=(p,a,old=START)=>Math.exp(logp(p,a)-logp(old,a));
export const clip=(w,e)=>Math.max(1-e,Math.min(1+e,w));
// value of one try in the objective, and whether it still pushes the policy
export const term=(w,A,e,mode)=>mode==='none'?w*A:mode==='clip'?clip(w,e)*A:Math.min(w*A,clip(w,e)*A);
export const pushes=(w,A,e,mode)=>mode==='none'||(Math.abs(w-1)<e)||(mode==='ppo'&&(A>0?w<1:w>1));
export const objective=(D,p,e,mode,old=START)=>D.reduce((t,d)=>t+term(ratio(p,d.a,old),d.A,e,mode),0)/D.length;
export const LR=.03;
// Math.exp and Math.log differ in the last digit between browsers. A run without the clip blows such a difference up until the curves look different, so each step is rounded to 1e-5.
const rnd=v=>Math.round(v*1e5)/1e5;
export function step(D,p,e,mode,old=START,lr=LR){const g=[0,0,0,0];for(const{a,A}of D){const w=ratio(p,a,old);if(!pushes(w,A,e,mode))continue;for(const j of[0,1]){const z=(a[j]-p.m[j])/p.s[j];g[j]+=w*A*z/p.s[j]/D.length;g[2+j]+=w*A*(z*z-1)/D.length}}
  const L=Math.hypot(...g),c=Math.min(1,.12/(lr*L||1));return{m:p.m.map((v,j)=>rnd(v+lr*c*g[j])),s:p.s.map((v,j)=>rnd(Math.max(FLOOR,Math.min(1.5,v*Math.exp(lr*c*g[2+j])))))}}
// K steps on one batch: the list of policies on the way
export function train(D,K,e,mode,old=START){const H=[old];for(let i=0;i<K;i++)H.push(step(D,H.at(-1),e,mode,old));return H}
// many batches in a row, n fresh tries each: average reward after every batch
export function career(u,batches,n,K,e,mode){let p=START;const y=[J(p)];for(let i=0;i<batches;i++){p=train(tries(u,n,p),K,e,mode,p).at(-1);y.push(J(p))}return y}
export const kl=(p,o=START)=>[0,1].reduce((t,j)=>t+Math.log(p.s[j]/o.s[j])+(o.s[j]**2+(p.m[j]-o.m[j])**2)/(2*p.s[j]**2)-.5,0); // KL(old || new)
export const worth=(D,p,o=START)=>{const w=D.map(d=>ratio(p,d.a,o)),a=w.reduce((x,y)=>x+y,0),b=w.reduce((x,y)=>x+y*y,0);return a*a/b};
