// Two states. From either one the robot goes to state 2 and stays there. Every reward is 0, so the right values are V* = (0, 0).
// The "network" has one weight w and can only say V = (w, k w): a line through the origin, called Omega on the slides.
export const B=([,b],g)=>[g*b,g*b];                                   // Bellman backup: V(s) <- 0 + gamma V(s'), and s' is always state 2
export const project=([a,b],k)=>{const w=(a+k*b)/(1+k*k);return[w,k*w]}; // closest point on the line, plain least squares
export const maxnorm=(a,b=[0,0])=>Math.max(Math.abs(a[0]-b[0]),Math.abs(a[1]-b[1])),l2=(a,b=[0,0])=>Math.hypot(a[0]-b[0],a[1]-b[1]);
// w is multiplied by this number every round of fitted value iteration.
export const factor=(g,k)=>g*(k+k*k)/(1+k*k);
export function roll(V,g,k,mode,n){const P=[{V,by:'start'}];for(let i=0;i<n;i++){const b=B(P.at(-1).V,g);P.push({V:b,by:'B'});if(mode==='fit')P.push({V:project(b,k),by:'P'})}return P}
