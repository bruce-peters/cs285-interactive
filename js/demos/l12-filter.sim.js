// A block slides from left to right at an unknown, slightly changing speed. A camera reports its position with noise, and nothing while a screen hides it.
// z = (position in cm, speed in cm per step). For this linear world with Gaussian noise the best encoder can be computed exactly:
// history = Kalman filter, whole run = Kalman smoother. frame = what one picture alone tells.
export const T=34,X0=-29,V0=1.75,SV=.25,Q=.05,S0=1.5; // start, average speed, spread of the speed between runs, change of speed per step, spread of the start
export const hidden=(x,w)=>Math.abs(x)<w/2;
export function world(u,so,w){const z=[[X0+S0*u.normal(),V0+SV*u.normal()]];for(let t=1;t<T;t++)z.push([z[t-1][0]+z[t-1][1],z[t-1][1]+Q*u.normal()]);return{z,o:z.map(([x])=>{const n=u.normal();return hidden(x,w)?null:x+so*n})}}
// one time step of the filter: predict with the dynamics, then correct with the picture if there is one
const predict=({m,P})=>({m:[m[0]+m[1],m[1]],P:[P[0]+2*P[1]+P[2],P[1]+P[2],P[2]+Q*Q]});
const correct=({m,P},o,r)=>{const s=P[0]+r,k=[P[0]/s,P[1]/s],e=o-m[0];return{m:[m[0]+k[0]*e,m[1]+k[1]*e],P:[P[0]-k[0]*P[0],P[1]-k[0]*P[1],P[2]-k[1]*P[1]]}};
export const prior=()=>({m:[X0,V0],P:[S0*S0,0,SV*SV]});
export function filter(o,so){const F=[];let b=prior();for(let t=0;t<T;t++){if(t)b=predict(b);if(o[t]!=null)b=correct(b,o[t],so*so);F.push(b)}return F}
export function smooth(o,so){const F=filter(o,so),S=[...F];for(let t=T-2;t>=0;t--){const f=F[t],p=predict(f),[a,b,c]=p.P,d=a*c-b*b,A=f.P[0]+f.P[1],B=f.P[1],C=f.P[1]+f.P[2],D=f.P[2]; // cov(z_t, z_t+1) = P F'
    const K=[(A*c-B*b)/d,(B*a-A*b)/d,(C*c-D*b)/d,(D*a-C*b)/d],n=S[t+1],e=[n.m[0]-p.m[0],n.m[1]-p.m[1]],G=[n.P[0]-a,n.P[1]-b,n.P[2]-c],r=[K[0]*G[0]+K[1]*G[1],K[0]*G[1]+K[1]*G[2],K[2]*G[0]+K[3]*G[1],K[2]*G[1]+K[3]*G[2]];
    S[t]={m:[f.m[0]+K[0]*e[0]+K[1]*e[1],f.m[1]+K[2]*e[0]+K[3]*e[1]],P:[f.P[0]+r[0]*K[0]+r[1]*K[1],f.P[1]+r[0]*K[2]+r[1]*K[3],f.P[2]+r[2]*K[2]+r[3]*K[3]]}}return S}
// one picture: the position it shows, or "somewhere behind the screen". The speed stays at the average with its full spread.
export const frame=(o,so,w)=>o.map(v=>({m:[v??0,V0],P:[v==null?w*w/12:so*so,0,SV*SV+Q*Q*T/2]}));
export const encode=(how,o,so,w)=>how==='frame'?frame(o,so,w):how==='history'?filter(o,so):smooth(o,so);
// mean errors over n runs: position at every step, position while hidden, speed (cm, cm, cm per step)
export function measure(so,w,n,rng){const o={};for(const h of['frame','history','all'])o[h]={at:Array(T).fill(0),hid:0,speed:0};let nh=0;for(let i=0;i<n;i++){const{z,o:O}=world(rng(i+1),so,w);nh+=O.filter(v=>v==null).length;for(const h in o)encode(h,O,so,w).forEach((q,t)=>{const e=Math.abs(q.m[0]-z[t][0]);o[h].at[t]+=e/n;if(O[t]==null)o[h].hid+=e;o[h].speed+=Math.abs(q.m[1]-z[t][1])/n/T})}for(const h in o){o[h].hid=nh?o[h].hid/nh:0;o[h].mean=o[h].at.reduce((a,b)=>a+b,0)/T}return o}
