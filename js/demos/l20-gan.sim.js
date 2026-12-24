// A policy and a discriminator that train against each other, on an 11 by 7 lane table.
// 'plain' (GAIL): an ordinary classifier D(s) per cell. The policy gets log D(s) and improves a little each round.
// 'special' (guided cost learning, AIRL): D(path) = exp(r)/Z / (exp(r)/Z + pi(path)). Training D trains the reward r.
import {world,soft,visits,sample,score,dot,uniform,between,lse} from './l20-lane.sim.js';
export const W=world(11,7),MID=3,ETA=.5,sig=x=>1/(1+Math.exp(-x));
// what the person really cares about (the learner never sees it): stay away from the laptop, end at the goal
export const TRUE=new Float64Array(W.n);for(let x=0;x<W.nx;x++)for(let z=0;z<W.nz;z++){const dx=Math.max(0,Math.abs(x-5)-1),dz=Math.max(0,z<4?3-z:z-4);TRUE[W.at(x,z)]=-2.5*Math.exp(-(dx*dx+dz*dz)/1.5)-(x===W.nx-1?Math.abs(z-MID)*1.5:0)}
export const EXPERT=soft(W,TRUE).P,value=(P,z)=>dot(visits(W,P,z).mu,TRUE),best=z=>value(EXPERT,z),random=z=>value(uniform(W),z);
// mean reward on the laptop (columns 4 to 6, rows 3 and 4) and beside it in the same columns
export const compare=r=>{let a=0,b=0;for(const x of[4,5,6])for(let z=0;z<W.nz;z++)z===3||z===4?a+=r[W.at(x,z)]/6:b+=r[W.at(x,z)]/15;return[a,b]};
const logpi=(P,Z)=>{let l=0;for(let x=0;x<W.nx-1;x++)l+=Math.log(P[W.at(x,Z[x])*3+Z[x+1]-Z[x]+1]);return l};
export function game(kind,u){const A={kind,k:0,P:uniform(W),c:new Float64Array(W.n),r:new Float64Array(W.n),lz:soft(W,new Float64Array(W.n)).V[W.at(0,MID)],Dd:.5,Dp:.5,tv:0};
  const demos=Array.from({length:200},()=>sample(W,EXPERT,MID,u)),mE=new Float64Array(W.n);for(const s of demos)s.Z.forEach((z,x)=>mE[W.at(x,z)]+=1/200);A.demos=demos;const exact=visits(W,EXPERT,MID).mu;
  const dist=()=>{const m=visits(W,A.P,MID).mu;A.tv=0;for(let s=0;s<W.n;s++)A.tv+=Math.abs(m[s]-exact[s])/2/W.nx;return m};
  // the reward the policy is paid at the moment
  A.reward=()=>kind==='plain'?A.c.map(v=>Math.log(sig(v))):A.r;
  A.round=()=>{if(kind==='plain'){const mu=visits(W,A.P,MID).mu;for(let i=0;i<20;i++)for(let s=0;s<W.n;s++){const D=sig(A.c[s]);A.c[s]+=.5*(mE[s]*(1-D)-mu[s]*D)}
      A.Dd=dot(mE,A.c.map(sig))/W.nx;A.Dp=dot(mu,A.c.map(sig))/W.nx;const r=A.reward(),V=new Float64Array(W.n),P=new Float64Array(A.P.length);
      for(let x=W.nx-1;x>=0;x--)for(let z=0;z<W.nz;z++){const s=W.at(x,z);if(x===W.nx-1){V[s]=r[s];continue}const q=[0,1,2].map(a=>{const n=W.go(z,a);return n<0?-Infinity:V[W.at(x+1,n)]}),g=q.map((v,a)=>v>-Infinity?Math.log(A.P[s*3+a])+ETA*v:-Infinity),l=lse(g);let v=0;for(let a=0;a<3;a++)if(q[a]>-Infinity){v+=A.P[s*3+a]*q[a];P[s*3+a]=Math.exp(g[a]-l)}V[s]=r[s]+v}A.P=P}
    else{A.P=between(W,A.P,soft(W,A.r).P,.3);const S=Array.from({length:200},()=>sample(W,A.P,MID,u)),ld=demos.map(d=>logpi(A.P,d.Z));
      for(let i=0;i<12;i++){const g=new Float64Array(W.n);let gz=0,a=0,b=0;demos.forEach((d,j)=>{const D=sig(score(W,d.Z,A.r)-A.lz-ld[j]);a+=D/200;d.Z.forEach((z,x)=>g[W.at(x,z)]+=(1-D)/200);gz-=(1-D)/200});for(const s of S){const D=sig(score(W,s.Z,A.r)-A.lz-s.lp);b+=D/200;s.Z.forEach((z,x)=>g[W.at(x,z)]-=D/200);gz+=D/200}for(let s=0;s<W.n;s++)A.r[s]+=.12*g[s];A.lz+=.12*gz;A.Dd=a;A.Dp=b}}
    A.k++;dist()};
  // plan from scratch with nothing but the reward that was learned
  A.replan=()=>soft(W,A.reward()).P;dist();return A}
