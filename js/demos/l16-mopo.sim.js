// Plan inside a learned model of a table, 23 x 15 cells. A model has learned, from logged runs only, what one step through each cell costs.
// True cost: 1 per cell, 3 on the sticky mat. A closed box stands in the middle: the arm stops there. No logged run went near it.
export const NX=23,NZ=15,CELL=.165,at=(i,j)=>[(i-(NX-1)/2)*CELL,(j-(NZ-1)/2)*CELL],START=[1,7],GOAL=[21,7];
export const inBox=(i,j)=>i>=9&&i<=13&&j>=5&&j<=9,mat=(i,j)=>i>=5&&i<=9&&j>=11;
export const cost=(i,j)=>mat(i,j)?3:1,id=(i,j)=>j*NX+i;
// Logged runs: around the front (some across the mat) and around the back, wide.
export function runs(u,n=6){const P=[[[1,7],[4,11],[8,12],[14,12],[18,10],[21,7]],[[1,7],[3,3],[8,1],[14,1],[19,3],[21,7]]];return Array.from({length:n},(_,k)=>{const c=P[k%2].map((p,q,a)=>q&&q<a.length-1?[p[0]+(u()-.5)*2,p[1]+(u()-.5)*1.6]:p),o=[];for(let s=0;s<c.length-1;s++)for(let t=0;t<1;t+=.04){const x=Math.round(c[s][0]+(c[s+1][0]-c[s][0])*t),z=Math.max(0,Math.min(NZ-1,Math.round(c[s][1]+(c[s+1][1]-c[s][1])*t)));const l=o.at(-1);if(!l||l[0]!==x||l[1]!==z)o.push([x,z])}o.push([21,7]);return o})}
import {chol,solve} from './l15-gap.sim.js';
const M=5,F=40;
// Ensemble of 5 small models. Each one has its own random features and random start, and is fitted to the same logged costs.
// Where there is data they agree. Elsewhere each keeps its own guess, so the spread shows what they do not know.
export function ensemble(D,u){const X=[],y=[];for(const r of D)for(const[i,j]of r){X.push([i,j]);y.push(cost(i,j)+.15*u.normal())}const pred=[];
  for(let m=0;m<M;m++){const W=Array.from({length:F},()=>[u.normal()*.32,u.normal()*.32,u()*2*Math.PI]),w0=Array.from({length:F},()=>u.normal()*.9),phi=(i,j)=>W.map(([a,b,c])=>Math.cos(a*i+b*j+c)*Math.sqrt(2/F)),pr=p=>p.reduce((v,f,k)=>v+f*w0[k],0),A=Array.from({length:F},()=>new Float64Array(F)),b=new Float64Array(F);
    X.forEach((x,n)=>{const p=phi(...x),t=y[n]-1-pr(p);for(let a=0;a<F;a++){b[a]+=p[a]*t;for(let c=0;c<=a;c++)A[a][c]+=p[a]*p[c]}});for(let a=0;a<F;a++)A[a][a]+=.05;const w=solve(chol(A,F),b,F),o=[];for(let j=0;j<NZ;j++)for(let i=0;i<NX;i++){const p=phi(i,j);o.push(1+pr(p)+p.reduce((v,f,k)=>v+f*w[k],0))}pred.push(o)}
  const mean=pred[0].map((_,k)=>pred.reduce((a,p)=>a+p[k],0)/M),sd=mean.map((m,k)=>Math.sqrt(pred.reduce((a,p)=>a+(p[k]-m)**2,0)/M));return{pred,mean,sd}}
// Shortest path (value iteration on the model) where a step into a cell costs max(0.05, mean) + lambda * u.
export function plan(E,lam){const n=NX*NZ,c=E.mean.map((m,k)=>Math.max(.05,m)+lam*E.sd[k]),V=new Float64Array(n).fill(1e9),go=new Int32Array(n).fill(-1),done=new Uint8Array(n),g=id(...GOAL);V[g]=0;const N8=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];
  for(;;){let b=1e9,k=-1;for(let q=0;q<n;q++)if(!done[q]&&V[q]<b){b=V[q];k=q}if(k<0)break;done[k]=1;const i=k%NX,j=k/NX|0;for(const[a,d]of N8){const x=i+a,z=j+d;if(x<0||z<0||x>=NX||z>=NZ)continue;const q=id(x,z),v=V[k]+c[k]*Math.hypot(a,d);if(v<V[q]-1e-12){V[q]=v;go[q]=k}}}
  const path=[START];let k=id(...START),model=0,u=0;while(go[k]>=0){const q=go[k],L=Math.hypot(q%NX-k%NX,(q/NX|0)-(k/NX|0));model+=Math.max(.05,E.mean[q])*L;u+=E.sd[q]*L;k=q;path.push([k%NX,k/NX|0])}return{path,model,u}}
// Drive the plan on the real table.
export function drive(path,box){let c=0;const P=[path[0]];for(let k=1;k<path.length;k++){const[i,j]=path[k];if(box&&inBox(i,j))return{P,cost:c,hit:true};c+=cost(i,j)*Math.hypot(i-path[k-1][0],j-path[k-1][1]);P.push(path[k])}return{P,cost:c,hit:false}}
