// Lecture 19 clip 2. The soft maximum and the policy that comes with it.
export const softmax=(Q,al)=>{const m=Math.max(...Q);return m+al*Math.log(Q.reduce((s,q)=>s+Math.exp((q-m)/al),0))};
export const probs=(Q,al)=>{const v=softmax(Q,al);return Q.map(q=>Math.exp((q-v)/al))};
export const entropy=p=>-p.reduce((s,q)=>s+(q>0?q*Math.log(q):0),0);
// Four ways to grasp a part. The reader sets the first two, k multiplies all of them.
export const REST=[1.2,.4],qs=(a,b,k)=>[a,b,...REST].map(q=>q*k);
