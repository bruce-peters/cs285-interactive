// One state, one continuous action. Q(a) is a smooth hill at a = 1.2, plus fine ripples the reader can turn on. pi = N(mu, sigma^2).
const F=22;
export const Q=(a,r=0)=>3*Math.exp(-((a-1.2)**2)/1.6)+r*.12*Math.sin(F*a),dQ=(a,r=0)=>-3*(a-1.2)/.8*Math.exp(-((a-1.2)**2)/1.6)+r*.12*F*Math.cos(F*a);
const grid=(f,n=1600)=>{let s=0;for(let i=0;i<n;i++){const e=-6+12*(i+.5)/n;s+=f(e)*Math.exp(-e*e/2)}return s*12/n/Math.sqrt(2*Math.PI)};
export const value=(m,s,r)=>grid(e=>Q(m+s*e,r)),slope=(m,s,r)=>grid(e=>dQ(m+s*e,r));
// Two one-sample estimates of d/dmu E[Q(a)], for the same action a = mu + sigma*eps.
export const score=(e,m,s,r,V)=>e/s*(Q(m+s*e,r)-V),reparam=(e,m,s,r)=>dQ(m+s*e,r);
export function spreads(m,s,r){const V=value(m,s,r),g=slope(m,s,r),sd=f=>Math.sqrt(Math.max(0,grid(e=>(f(e)-g)**2)));return{V,g,sf:sd(e=>score(e,m,s,r,V)),rp:sd(e=>reparam(e,m,s,r))}}
