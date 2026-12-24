// Planning through several learned models at once. The unknown is a sideways drag d(x) per move. Each model has its own guess of it.
// Two mugs stand behind the belt with a gap between them. Reward: end near the goal, move little, do not touch a mug.
import {ridge,dot} from './l11-math.sim.js';
export const CM=18.5,START=[-1.55,.1],GOAL=[1.55,0],T=12,MAX=.42,BELT=[-.75,.15],DRAG=.05,MUGS=[[.8,-.47],[.8,.43]],HIT=.33,NOISE=.004;
export const truth=x=>DRAG/(1+((x-(BELT[0]+BELT[1])/2)/((BELT[1]-BELT[0])/2))**8);
const K=16,CX=[...Array(K)].map((_,i)=>-1.8+i*3.6/(K-1)),WID=.24,phi=x=>CX.map(c=>Math.exp(-((x-c)**2)/(2*WID*WID))),G=121,GX=[...Array(G)].map((_,i)=>-1.9+i*3.8/(G-1));
export const SPREAD=.035; // how far apart the random starting guesses are
// Model i: starts from its own random weights and moves away from them only as far as its (resampled) data asks: min |phi w - d|^2 + reg |w - w0|^2
export function team(D,n,rng,seed){return Array.from({length:n},(_,i)=>{const u=rng(seed*101+i*13+5),w0=CX.map(()=>SPREAD*u.normal()*.8),B=D.map(()=>D[Math.floor(u()*D.length)]),X=B.map(d=>phi(d[0])),{W}=ridge(X,B.map((d,k)=>[d[1]-dot(X[k],w0)]),.01),w=w0.map((v,j)=>v+W[0][j]),f=GX.map(x=>dot(phi(x),w));f.at=x=>{const p=Math.max(0,Math.min(G-1.001,(x+1.9)/3.8*(G-1))),k=Math.floor(p);return f[k]+(p-k)*(f[k+1]-f[k])};return f})}
// data: [place on the table, sideways drag seen there]
export const first=(n,u)=>Array.from({length:n},()=>[-1.8+.95*u(),NOISE*u.normal()]).map(([x,e])=>[x,truth(x)+e]);
const segHit=(x0,z0,x1,z1)=>{for(const[mx,mz]of MUGS){const dx=x1-x0,dz=z1-z0,l=dx*dx+dz*dz||1e-9,t=Math.max(0,Math.min(1,((mx-x0)*dx+(mz-z0)*dz)/l));if(Math.hypot(x0+t*dx-mx,z0+t*dz-mz)<HIT)return true}return false};
export function roll(at,A){let[x,z]=START;const P=[[x,z]];let hit=false;for(const[ax,az]of A){const nx=x+ax,nz=z+az+at(x+ax/2);if(!hit&&segHit(x,z,nx,nz))hit=true;x=nx;z=nz;P.push([x,z])}const miss=Math.hypot(x-GOAL[0],z-GOAL[1]);return{P,hit,miss,off:P.some(p=>Math.abs(p[1])>1.25)}}
export const COST=8; // price of touching a mug or leaving the table, in the units of the reward (1 = 18.5 cm)
const H2=HIT*HIT;
export function ret(f,A,cost=COST){let[x,z]=START,l=0,hit=false,off=false;for(let t=0;t<T;t++){const ax=A[2*t],az=A[2*t+1],q=(x+ax/2+1.9)/3.8*(G-1),c=q<0?0:q>G-1.001?G-1.001:q,k=c|0,dz=az+f[k]+(c-k)*(f[k+1]-f[k]);l+=Math.sqrt(ax*ax+az*az);
    if(!hit&&x+ax>.4&&x<1.2){const L=ax*ax+dz*dz+1e-9;for(let i=0;i<2;i++){const mx=MUGS[i][0]-x,mz=MUGS[i][1]-z;let w=(mx*ax+mz*dz)/L;w=w<0?0:w>1?1:w;const p=w*ax-mx,r=w*dz-mz;if(p*p+r*r<H2)hit=true}}x+=ax;z+=dz;if(z>1.25||z<-1.25)off=true}
  const ex=x-GOAL[0],ez=z-GOAL[1];return-(2*Math.sqrt(ex*ex+ez*ez)+.5*l+(hit?cost:0)+(off?cost:0))}
const knots=5,expand=th=>{const A=new Float64Array(2*T);for(let t=0;t<T;t++){const p=t/(T-1)*(knots-1),k=Math.min(knots-2,p|0),f=p-k;let x=th[2*k]*(1-f)+th[2*k+2]*f,z=th[2*k+1]*(1-f)+th[2*k+3]*f;const n=Math.sqrt(x*x+z*z);if(n>MAX){x*=MAX/n;z*=MAX/n}A[2*t]=x;A[2*t+1]=z}return A};
export const moves=A=>Array.from({length:T},(_,t)=>[A[2*t],A[2*t+1]]);
// Cross-entropy method on the average reward over the models. Three starts: straight, behind the mugs, in front of them.
export function plan(models,rng,cost=COST,seed=7){let best=null;const n=models.length;for(const side of[0,-1,1]){const u=rng(seed+side*31+50),m=[],s=[];for(let k=0;k<knots;k++){m.push((GOAL[0]-START[0])/T,side*.17*(k<2?1:k>2?-1:0));s.push(.09,.12)}
    for(let it=0;it<12;it++){const C=[];for(let j=0;j<50;j++){const th=j?m.map((v,i)=>v+s[i]*u.normal()):m.slice(),A=expand(th);let v=0;for(const f of models)v+=ret(f,A,cost);C.push({v:v/n,th,A})}C.sort((a,b)=>b.v-a.v);const E=C.slice(0,7);if(!best||E[0].v>best.v)best={v:E[0].v,A:E[0].A};for(let i=0;i<m.length;i++){let w=0,q=0;for(const e of E)w+=e.th[i]/7;for(const e of E)q+=(e.th[i]-w)**2/7;s[i]=Math.sqrt(q)+.002;m[i]=w}}}
  return{v:best.v,A:moves(best.A)}}
// the run gives one drag reading per move
export const learn=(D,A,u)=>{let[x]=START;const N=[];for(const[ax]of A){N.push([x+ax/2,truth(x+ax/2)+NOISE*u.normal()]);x+=ax}return D.concat(N)};
