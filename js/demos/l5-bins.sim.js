// Clip 5: which of five bins to pick from. Policy = softmax(theta), reward 1 if the pick works, 0 if not.
export const WORKS=[.35,.55,.85,.6,.25],BEST=2;
export const softmax=t=>{const m=Math.max(...t),e=t.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b);return e.map(v=>v/s)};
export const success=p=>p.reduce((a,v,i)=>a+v*WORKS[i],0);
// One batch of N picks: [bin, reward]
export const batch=(p,N,u)=>Array.from({length:N},()=>{let r=u(),a=0;while(a<4&&(r-=p[a])>0)a++;return[a,+(u()<WORKS[a])]});
// The weight q on each sample: the raw reward, or the reward after subtracting the batch mean and dividing by the batch std.
export function weights(B,norm){const n=B.length,m=B.reduce((a,b)=>a+b[1],0)/n;if(!norm)return B.map(b=>b[1]);const s=Math.sqrt(B.reduce((a,b)=>a+(b[1]-m)**2,0)/n);return B.map(b=>(b[1]-m)/(s+1e-8))}
// loss = -(1/N) sum q log pi(a). Its gradient for logit k is -(1/N) sum q (1[a=k] - p_k).
export const loss=(B,q,p)=>-B.reduce((s,b,i)=>s+q[i]*Math.log(Math.max(1e-12,p[b[0]])),0)/B.length;
export function descend(t,B,q,lr){const p=softmax(t),n=B.length,g=[0,0,0,0,0];B.forEach((b,i)=>{for(let k=0;k<5;k++)g[k]-=q[i]*((b[0]===k)-p[k])/n});return t.map((v,k)=>v-lr*g[k])}
export const ITERS=80;
// A full training run: theta, probabilities, success rate and loss at every iteration.
export function train(N,lr,norm,u,iters=ITERS){let t=[0,0,0,0,0];const out=[];for(let i=0;i<=iters;i++){const p=softmax(t),B=batch(p,N,u),q=weights(B,norm);out.push({p,J:success(p),L:loss(B,q,p),B,q});t=descend(t,B,q,lr)}return out}
export const settled=run=>{const p=run.at(-1).p,i=p.indexOf(Math.max(...p));return p[i]>.9?i:-1};
