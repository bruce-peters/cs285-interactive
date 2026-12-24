// Fitting a value function with too few features. Two states, V(s1) = w and V(s2) = k w. Every reward is 0, so w = 0 is right.
// s1 leads to s2, and s2 leads to itself. One round: targets y = gamma V(s'), then the least squares w for both targets.
export const targets=(w,k,g)=>[g*k*w,g*k*w],fit=(y,k)=>(y[0]+k*y[1])/(1+k*k),factor=(k,g)=>g*(k+k*k)/(1+k*k);
export function rounds(k,g,n,w=1){const o=[w];for(let i=0;i<n;i++)o.push(w=fit(targets(w,k,g),k));return o}
