// Clip 4: the largest of m noisy guesses is too high, even when every single guess is right on average.
export const BEST=.7;
// true values: the best candidate sits in the middle, the worst is `gap` lower
export const truth=(m,gap)=>{const b=Math.floor((m-1)/2),w=Math.max(1,b,m-1-b);return Array.from({length:m},(_,i)=>BEST-gap*Math.abs(i-b)/w)};
export const top=a=>{let k=0;for(let i=1;i<a.length;i++)if(a[i]>a[k])k=i;return k};
// one draw: A and B are two networks whose errors have correlation rho
export function draw(u,q,sigma,rho){const s=Math.sqrt(1-rho*rho),A=[],B=[];for(const v of q){const z=u.normal();A.push(v+sigma*z);B.push(v+sigma*(rho*z+s*u.normal()))}const k=top(A);return{A,B,k,single:A[k],double:B[k],real:q[k]}}
export function average(u,q,sigma,rho,n){const r={single:0,double:0,real:0};for(let i=0;i<n;i++){const d=draw(u,q,sigma,rho);for(const k in r)r[k]+=d[k]/n}return r}
