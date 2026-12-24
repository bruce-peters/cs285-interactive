// Eight small networks fitted to the same few pushes. Each predicts a mean and a noise level (Gaussian likelihood), so both kinds of uncertainty can be read off.
import {MLP} from './l11-math.sim.js';
export const TRUE=x=>.75*Math.sin(2.6*x)+.25*x,N=8,HID=16;
export const spots=(n,u)=>Array.from({length:n},(_,i)=>i%2?-.95+.5*u():.15+.4*u()); // two clusters, a gap between, nothing on the right
export const data=(n,sig,u)=>spots(n,u).map(x=>[x,TRUE(x)+sig*u.normal()]);
export function team(D,mode,u){return Array.from({length:N},()=>({net:new MLP([1,HID,HID,2],u,2),D:mode==='same'?D:D.map(()=>D[Math.floor(u()*D.length)])}))}
const S=s=>Math.max(-7,Math.min(2,s));
const d2=new Float64Array(2),x1=new Float64Array(1);
// Adam on the Gaussian likelihood 1/2 (y-mu)^2/var + 1/2 log var, 32 examples per step
export function train(m,steps,u,lr=.01,B=32){for(let k=0;k<steps;k++){const n=Math.min(B,m.D.length);for(let b=0;b<n;b++){const[x,y]=m.D[n<B?b:Math.floor(u()*m.D.length)];x1[0]=x;const H=m.net.run(x1),o=H[H.length-1],s0=o[1],s=S(s0),e=o[0]-y,w=Math.exp(-s),g=.5*(1-w*e*e);d2[0]=w*e/n;d2[1]=(s===s0||(s0>2)===(g>0)?g:0)/n;m.net.back(H,d2)}m.net.adam(lr)}}
export const out=(m,x)=>{const[mu,s]=m.net.f([x]);return[mu,Math.exp(S(s)/2)]};
// law of total variance: noise = average predicted variance, model = variance of the means
export function split(T,x){const P=T.map(m=>out(m,x)),n=P.length,mean=P.reduce((a,p)=>a+p[0],0)/n;return{mean,noise:Math.sqrt(P.reduce((a,p)=>a+p[1]**2,0)/n),model:Math.sqrt(P.reduce((a,p)=>a+(p[0]-mean)**2,0)/n),P}}
