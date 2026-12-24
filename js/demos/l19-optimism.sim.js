// Lecture 19 clip 3. One choice with luck in it. The gap between two mugs is short, but only works with chance p. Around is longer and always works.
// Rewards: gap, clean pass 0. Gap, knock a mug: -k. Around: -d.
export const DEF={p:.5,k:10,d:2};
export const qExact=({p,k,d})=>[Math.log(p+(1-p)*Math.exp(-k)),-d];      // r + log E[exp V]
export const qVar=({p,k,d})=>[-(1-p)*k,-d];                               // r + E[V]
export const lse=Q=>{const m=Math.max(...Q);return m+Math.log(Q.reduce((s,q)=>s+Math.exp(q-m),0))};
export const pi=Q=>{const v=lse(Q);return Q.map(q=>Math.exp(q-v))};
// What exact inference believes about the gap once you tell it that the run was optimal: p(clean | gap, O).
export const belief=({p,k})=>p/(p+(1-p)*Math.exp(-k));
// Expected reward plus entropy of a policy when the world keeps its real dynamics. This is the variational bound (action prior left out).
export const bound=(q,o)=>{const r=qVar(o);return q[0]*r[0]+q[1]*r[1]-q.reduce((s,x)=>s+(x>0?x*Math.log(x):0),0)};
export const real=(q,o)=>{const r=qVar(o);return q[0]*r[0]+q[1]*r[1]};
export const run=(q,o,u)=>u()<q[0]?(u()<o.p?'clean':'knock'):'around';
