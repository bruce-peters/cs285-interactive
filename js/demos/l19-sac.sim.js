// Lecture 19 clip 5, second demo. The actor step of soft actor-critic in one state with one action number a in [-3, 3].
// Goal: minimise KL(pi || exp(Q/alpha)/Z), with pi a Gaussian. a = mu + sigma*eps, gradients through a (reparameterised).
export const LO=-3,HI=3,M=241,A=Array.from({length:M},(_,i)=>LO+(HI-LO)*i/(M-1)),DA=(HI-LO)/(M-1);
// Two good ways to do it: a wide good one on the left, a slightly better narrow one on the right. Soft walls keep a inside.
export const Q=a=>2*Math.exp(-((a+1.4)**2)/.5)+2.3*Math.exp(-((a-1.5)**2)/.18)-1.5*Math.max(0,Math.abs(a)-2.4)**2-1;
export const dQ=(a,h=1e-4)=>(Q(a+h)-Q(a-h))/(2*h);
// Z is summed over a much wider range than the picture shows, so nothing in the tails is missed.
const WIDE=Array.from({length:801},(_,i)=>-10+i*.025),QW=WIDE.map(Q);
export const target=al=>{const m=Math.max(...QW)/al,z=QW.reduce((s,q)=>s+Math.exp(q/al-m),0)*.025;return{p:A.map(a=>Math.exp(Q(a)/al-m)/z),logZ:m+Math.log(z)}};
export const gauss=(a,m,s)=>Math.exp(-.5*((a-m)/s)**2)/(s*Math.sqrt(2*Math.PI));
export const entropy=s=>Math.log(s*Math.sqrt(2*Math.PI*Math.E));
// Expected value under the Gaussian with a fixed, even set of 200 noise values (quantiles), so the numbers do not jump.
const inv=p=>{let lo=-6,hi=6;for(let i=0;i<50;i++){const m=(lo+hi)/2;let t=1/(1+.2316419*Math.abs(m)),d=.3989422804*Math.exp(-m*m/2),c=d*t*(.31938153+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));c=m>0?1-c:c;c<p?lo=m:hi=m}return(lo+hi)/2};
export const EPS=Array.from({length:200},(_,i)=>inv((i+.5)/200));
export const mean=(f,m,s)=>EPS.reduce((t,e)=>t+f(m+s*e),0)/EPS.length;
// KL(pi || target) = -H(pi) - E[Q]/alpha + log Z
export const KL=(m,s,al)=>-entropy(s)-mean(Q,m,s)/al+target(al).logZ;
// One stochastic gradient step on J = E[Q] + alpha*H, with n fresh noise samples. d/dmu = E[Q'(a)], d/dlog s = E[Q'(a) eps s] + alpha.
export function step(m,l,al,lr,u,n=16){let gm=0,gl=0;const s=Math.exp(l),as=[];for(let i=0;i<n;i++){const e=u.normal(),a=m+s*e,d=dQ(a);as.push(a);gm+=d/n;gl+=d*e*s/n}return{m:m+lr*gm,l:Math.max(Math.log(.03),Math.min(Math.log(3),l+lr*(gl+al))),as}}
// Share of the policy that lies on the left hump and on the right hump
export const split=(m,s)=>{const L=EPS.filter(e=>m+s*e<.2).length/EPS.length;return[L,1-L]};
