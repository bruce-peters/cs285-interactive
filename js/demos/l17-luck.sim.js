// Clip 1: how far off is a success rate that you measured with n tries? Exact, with the binomial distribution, next to Hoeffding's bound.
const LG=[0];const lg=n=>{for(let i=LG.length;i<=n;i++)LG.push(LG[i-1]+Math.log(i));return LG[n]};
export const pmf=(n,k,p)=>p<=0?+(k===0):p>=1?+(k===n):Math.exp(lg(n)-lg(k)-lg(n-k)+k*Math.log(p)+(n-k)*Math.log(1-p));
// chance that the measured rate k/n is off by eps or more
export const miss=(n,eps,p)=>{let t=0;for(let k=0;k<=n;k++)if(Math.abs(k/n-p)>=eps-1e-12)t+=pmf(n,k,p);return Math.min(1,t)};
export const hoeffding=(n,eps)=>2*Math.exp(-2*n*eps*eps);
export const needed=(eps,delta)=>Math.ceil(Math.log(2/delta)/(2*eps*eps)-1e-9);
export const measure=(u,n,p)=>{let k=0;for(let i=0;i<n;i++)k+=u()<p;return k/n};
