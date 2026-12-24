import {chol,solve} from './l15-gap.sim.js';
// One state, one action a: where to grip a long tool. The logs hold two ways of doing it: often at the left end, sometimes on the right handle.
// The Q-function is a small network (frozen random ReLU units, least squares) trained on the logs only.
export const LO=-2,HI=2,N=121,xs=Array.from({length:N},(_,i)=>LO+(HI-LO)*i/(N-1)),dx=(HI-LO)/(N-1);
export const pdf=(x,m,s)=>Math.exp(-((x-m)**2)/(2*s*s))/(s*2.5066282746);
export const beta=x=>.65*pdf(x,-1.0,.17)+.35*pdf(x,.75,.17);
// What really happens: fair at the left end, good on the right handle, better further out, and past 1.2 the tool slips out of the hand.
export const real=x=>x>1.2?-1:x<-1.45?-1:Math.max(-.6,.35*Math.exp(-(((x+1)/.35)**2)),(.55+.5*(x-.75))*Math.exp(-(((x-.85)/.42)**4)));
export const KF=24;
export function logs(n,u){return Array.from({length:n},()=>{const m=u()<.65?-1:.75,a=Math.max(-1.44,Math.min(1.19,m+.17*u.normal()));return[a,real(a)+.08*u.normal()]})}
export function fit(D,u,ridge=3e-4){const F=Array.from({length:KF-1},()=>{const c=LO+(HI-LO)*u();return[u()<.5?-1:1,c]}),phi=x=>[1,...F.map(([s,c])=>Math.max(0,s*(x-c)))],X=D.map(d=>phi(d[0])),A=Array.from({length:KF},()=>new Float64Array(KF)),b=new Float64Array(KF);
  X.forEach((x,i)=>{for(let j=0;j<KF;j++){b[j]+=x[j]*D[i][1]/D.length;for(let k=0;k<KF;k++)A[j][k]+=x[j]*x[k]/D.length}});for(let j=0;j<KF;j++)A[j][j]+=ridge;const w=solve(chol(A,KF),b,KF);return x=>phi(x).reduce((v,f,i)=>v+f*w[i],0)}
const B=xs.map(beta),LB=B.map(b=>Math.log(Math.max(b,1e-12)));export const EPS=.05;
const gauss=(m,s)=>{const p=xs.map(x=>pdf(x,m,s)),z=p.reduce((a,b)=>a+b)*dx;return p.map(v=>v/z)};
export const forward=(m,s)=>{const L=x=>-.5*((x-m)/s)**2-Math.log(s*2.5066282746);let v=0;xs.forEach((x,i)=>{if(B[i]>1e-9)v+=B[i]*(Math.log(B[i])-L(x))*dx});return v};
export const reverse=(m,s)=>{const p=gauss(m,s);let v=0;p.forEach((q,i)=>{if(q>1e-12)v+=q*(Math.log(q)-LB[i])*dx});return v};
export const outside=(m,s)=>{const p=gauss(m,s);let v=0;p.forEach((q,i)=>{if(B[i]<EPS)v+=q*dx});return v};
const R=xs.map(real),sum=(p,f)=>p.reduce((v,q,i)=>v+q*f[i]*dx,0),out=B.map(b=>+(b<EPS));
// Best one-bump (Gaussian) policy: maximise E_pi[Q] - lambda * D over a grid of centres and widths.
const MS=Array.from({length:61},(_,i)=>-1.8+3.6*i/60),SS=[.06,.09,.13,.17,.22,.3,.4,.55,.7,.85,1];let G=null;
export function bump(kind,lam,Qh){G??=MS.flatMap(m=>SS.map(s=>({m,s,p:gauss(m,s),f:forward(m,s),r:reverse(m,s),o:outside(m,s)})));const g=xs.map(Qh);let b=null,v=-1e9;for(const c of G){const q=sum(c.p,g),j=kind==='none'?q:kind==='fwd'?q-lam*c.f:kind==='rev'?q-lam*c.r:c.o<.02?q:-1e9;if(j>v){v=j;b=c}}return{...b,think:sum(b.p,g),get:sum(b.p,R)}}
// Best policy of any shape, solved exactly. Reverse KL: beta * exp(Q/lambda) / Z. Forward KL: lambda * beta / (c - Q), with c set so that it sums to 1.
export function free(kind,lam,Qh){const g=xs.map(Qh),top=Math.max(...g),norm=p=>{const z=p.reduce((a,b)=>a+b)*dx;return p.map(v=>v/z)};let p;
  if(kind==='none')p=g.map(v=>+(v===top));else if(kind==='sup'){const m=Math.max(...g.filter((_,i)=>!out[i]));p=g.map((v,i)=>+(!out[i]&&v===m))}
  else if(kind==='rev')p=g.map((v,i)=>B[i]*Math.exp((v-top)/lam));else{let lo=top+1e-9,hi=top+lam+50;for(let k=0;k<90;k++){const c=(lo+hi)/2;if(g.reduce((a,v,i)=>a+lam*B[i]/(c-v)*dx,0)>1)lo=c;else hi=c}p=g.map((v,i)=>lam*B[i]/(hi-v))}
  p=norm(p);return{p,o:sum(p,out),think:sum(p,g),get:sum(p,R)}}
export const operator=sum(B,R);
