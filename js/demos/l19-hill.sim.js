// Lecture 19 clip 3, second demo. f(q) = sum_a q(a) Q(a) + alpha * H(q) over all policies for three actions. The top is the softmax.
export const lse=(Q,al)=>{const m=Math.max(...Q);return m+al*Math.log(Q.reduce((s,q)=>s+Math.exp((q-m)/al),0))};
export const soft=(Q,al)=>{const v=lse(Q,al);return Q.map(q=>Math.exp((q-v)/al))};
export const H=q=>-q.reduce((s,x)=>s+(x>1e-12?x*Math.log(x):0),0);
export const f=(q,Q,al)=>q.reduce((s,x,i)=>s+x*Q[i],0)+al*H(q);
export const kl=(q,p)=>q.reduce((s,x,i)=>s+(x>1e-12?x*Math.log(x/p[i]):0),0);
// Policy as softmax of logits u. One gradient step on f: df/du_i = q_i (g_i - sum_j q_j g_j), g_i = Q_i - alpha log q_i.
export const ofU=u=>soft(u,1);
export function step(u,Q,al,lr){const q=ofU(u),g=Q.map((x,i)=>x-al*Math.log(q[i])),m=q.reduce((s,x,i)=>s+x*g[i],0);return u.map((x,i)=>x+lr*q[i]*(g[i]-m))}
