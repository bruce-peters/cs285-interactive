// Lecture 18 clip 2. A peg leans by an unknown amount z ~ N(0,1) (minus = left, plus = right).
// The camera only sees how far its top has dropped, x = z^2/2 + noise of size s. Both leans give the same x.
export const N=(x,m,s)=>Math.exp(-((x-m)**2)/(2*s*s))/(s*Math.sqrt(2*Math.PI)),L2=Math.log(2*Math.PI);
export const logJoint=(x,z,s)=>-.5*L2-Math.log(s)-((x-z*z/2)**2)/(2*s*s)-.5*L2-z*z/2;
export const logPx=(x,s)=>{let t=0;const n=1200,h=10/n;for(let i=0;i<=n;i++)t+=Math.exp(logJoint(x,-5+i*h,s));return Math.log(t*h)};
export const posterior=(x,z,s,lp=logPx(x,s))=>Math.exp(logJoint(x,z,s)-lp);
export const entropy=v=>.5*(L2+1)+Math.log(v);
// q = N(m, v^2). E[z^2] and E[z^4] of a Gaussian are known, so the bound needs no sampling here.
export function parts(x,m,v,s){const z2=m*m+v*v,z4=m**4+6*m*m*v*v+3*v**4;return{fit:-L2/2-Math.log(s)-(x*x-x*z2+z4/4)/(2*s*s)-L2/2-z2/2,H:entropy(v)}}
export const elbo=(x,m,v,s)=>{const p=parts(x,m,v,s);return p.fit+p.H};
// gradient with respect to m and log v
export function grad(x,m,v,s){const c=1/(2*s*s);return[c*(2*x*m-(m**3+3*m*v*v))-m,v*(c*(2*x*v-(3*m*m*v+3*v**3))-v)+1]}
// one careful step uphill: halve the step until the bound goes up
export function climb(x,m,v,s,lr=.05){const[g,h]=grad(x,m,v,s),L=elbo(x,m,v,s);for(let k=0,a=lr;k<12;k++,a/=2){const m1=m+a*g,v1=v*Math.exp(Math.max(-.5,Math.min(.5,a*h)));if(elbo(x,m1,v1,s)>L)return[m1,v1]}return[m,v]}
// gradient of the bound with respect to the decoder's noise s, for a fixed q
export const best=(x,m,v,s,n=400)=>{for(let i=0;i<n;i++)[m,v]=climb(x,m,v,s);return[m,v]};
