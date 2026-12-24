// Guest talk 2. The hard problem of Zanette (2021), "Exponential lower bounds for batch RL", section 7, for actions in 3D.
// An action a is a push: a vector with length at most 1 and no negative parts. w is a hidden direction of length 1.
// After a push the run goes on with chance min(a.w / gamma, 1). A reward max(a.w - gamma, 0) appears only if a lies inside a small cap around w.
// In the twin problem (sign -) that reward is missing. A safe action pays 1/2 for sure.
export const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),len=a=>Math.sqrt(dot(a,a)),unit=a=>{const l=len(a);return a.map(v=>v/l)};
export const go=(a,w,g)=>Math.min(dot(a,w)/g,1),reward=(a,w,g,plus)=>plus?Math.max(dot(a,w)-g,0):0;
export const hidden=(u,d=3)=>unit(Array.from({length:d},()=>Math.abs(u.normal())));
// A dense, even set of directions in the positive corner of the sphere (Fibonacci points).
export const dense=(()=>{const P=[],n=6400;for(let i=0;i<n;i++){const y=1-2*(i+.5)/n,r=Math.sqrt(1-y*y),t=i*2.399963229728653,p=[r*Math.cos(t),y,r*Math.sin(t)];if(p.every(v=>v>=0))P.push(p)}return P})();
// A good log for this problem: spread n pushes so that the largest gap is as small as possible (farthest point first).
let plan=null;export function spread(n){if(!plan){const c=unit([1,1,1]),far=dense.map(()=>-1);plan=[c];for(let k=0;k<400;k++){const q=plan.at(-1);let b=0,m=2;dense.forEach((p,i)=>{far[i]=Math.max(far[i],dot(p,q));if(far[i]<m){m=far[i];b=i}});plan.push(dense[b])}}return plan.slice(0,n)}
// share of all hidden directions whose cap no logged push touches
export const missed=(A,g)=>dense.filter(w=>A.every(a=>dot(a,w)<g)).length/dense.length;
// The online learner: d careful pushes along the axes show w, one more push shows whether the reward is there.
export function online(w,g,plus){const d=w.length,log=[];for(let i=0;i<d;i++){const a=Array(d).fill(0);a[i]=g;log.push({a,p:go(a,w,g),r:reward(a,w,g,plus)})}const est=log.map(l=>l.p),b=est;log.push({a:b,p:go(b,w,g),r:reward(b,w,g,plus)});return{est,log,plus:log.at(-1).r>0}}
// Count from the paper's proof (Lemma 5): with fewer than 2^-d N logged pushes, some cap in the positive corner stays untouched. 1/N is the share of the whole sphere that one cap covers. Theorem 2 states half of this number.
export const capShare=(g,d)=>{const f=t=>Math.sin(t)**(d-2),I=(a,b,n=4000)=>{let s=0;for(let i=0;i<n;i++)s+=f(a+(b-a)*(i+.5)/n);return s*(b-a)/n};return I(0,Math.acos(g))/I(0,Math.PI)};
export const need=(g,d)=>Math.max(1,2**-d/capShare(g,d));
