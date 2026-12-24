// A part has to land on a narrow shelf: +1 on it, -1 off it. The policy aims at mu with spread sigma.
export const LO=-.35,HI=.35,r=a=>a>=LO&&a<=HI?1:-1;
export function cdf(x){const t=1/(1+.2316419*Math.abs(x)),d=.3989422804*Math.exp(-x*x/2),q=d*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return x>0?1-q:q}
const pdf=x=>Math.exp(-x*x/2)*.3989422804;
export const hit=(m,s)=>cdf((HI-m)/s)-cdf((LO-m)/s),J=(m,s)=>2*hit(m,s)-1;
// exact slope of the expected reward in mu
export const dJ=(m,s)=>2*(pdf((LO-m)/s)-pdf((HI-m)/s))/s;
// slope measured from n drops. It uses only the rewards we saw, never the slope of r.
export function drops(m,s,n,u){return Array.from({length:n},()=>{const a=m+s*u.normal();return[a,r(a)]})}
export function slope(D,m,s){const b=D.reduce((x,d)=>x+d[1],0)/D.length;return D.reduce((x,[a,q])=>x+(a-m)/(s*s)*(q-b),0)/D.length}
// Step size. It grows with the spread, so that one step is never much longer than the spread itself.
export const stepSize=s=>1.5*s*s;
