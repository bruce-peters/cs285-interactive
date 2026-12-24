// DIAYN on a small grid. One run lasts T moves (one cell, or stay). There are K skills, picked with equal chance.
// Each round: 1. every skill does a few runs, 2. the discriminator counts who was where, 3. each skill gets the best noisy policy for log q(z|s) - log p(z).
export const NX=13,NZ=9,N=NX*NZ,T=9,START=4*NX+6,MOVES=[[1,0],[-1,0],[0,1],[0,-1],[0,0]];
const NEXT=Array.from({length:N},(_,s)=>MOVES.map(([dx,dz])=>{const x=s%NX+dx,z=(s/NX|0)+dz;return x<0||z<0||x>=NX||z>=NZ?s:z*NX+x}));
export const SEES={pos:{n:N,f:s=>s},side:{n:NX,f:s=>s%NX}}; // what the discriminator gets to see: the cell, or only left-right
export const RUNS=24,KEEP=.6,EPS=.25;
export function diayn(K,u){const A={K,k:0,pi:null,count:null,runs:[],mi:0,acc:0,sees:'pos'};
  const roll=z=>{let s=START;const P=[s];for(let t=0;t<T;t++){const p=A.pi?A.pi[z][t]:null;let a=0;if(!p)a=Math.floor(u()*5);else{let r=u();while(a<4&&(r-=p[s*5+a])>=0)a++}s=NEXT[s][a];P.push(s)}return P};A.roll=roll;
  A.q=(z,s)=>{const f=SEES[A.sees].f(s);let t=0;for(let y=0;y<K;y++)t+=A.count[y][f]+EPS;return(A.count[z][f]+EPS)/t};
  A.reward=(z,s)=>Math.log(A.q(z,s))+Math.log(K);
  // how well the discriminator does on fresh runs: mean reward in bits (a lower bound on the mutual information) and accuracy
  A.test=(n=30)=>{let m=0,c=0,w=0;for(let z=0;z<K;z++)for(let i=0;i<n;i++)for(const s of roll(z).slice(1)){m+=A.reward(z,s)/Math.LN2;let b=0;for(let y=1;y<K;y++)if(A.q(y,s)>A.q(b,s))b=y;c+=b===z;w++}A.mi=m/w;A.acc=c/w};
  A.observe=sees=>{if(A.sees!==sees||!A.count){A.sees=sees;A.count=Array.from({length:K},()=>new Float64Array(SEES[sees].n))}A.runs=[];for(let z=0;z<K;z++){const c=A.count[z];for(let i=0;i<c.length;i++)c[i]*=KEEP;const R=[];for(let i=0;i<RUNS;i++){const P=roll(z);R.push(P);for(let t=1;t<=T;t++)c[SEES[sees].f(P[t])]++}A.runs.push(R)}};
  // soft value iteration: pi(a|s) is proportional to exp(Q/alpha)
  A.improve=alpha=>{A.pi=Array.from({length:K},(_,z)=>{const r=new Float64Array(N);for(let s=0;s<N;s++)r[s]=A.reward(z,s);let V=new Float64Array(N);const P=[];for(let t=T-1;t>=0;t--){const p=new Float64Array(N*5),W=new Float64Array(N);for(let s=0;s<N;s++){let m=-1e9;const Q=NEXT[s].map(n=>r[n]+V[n]);for(const q of Q)m=Math.max(m,q);let Z=0;for(let a=0;a<5;a++)Z+=p[s*5+a]=Math.exp((Q[a]-m)/alpha);for(let a=0;a<5;a++)p[s*5+a]/=Z;W[s]=m+alpha*Math.log(Z)}V=W;P.unshift(p)}return P})};
  A.round=(alpha,sees)=>{A.observe(sees);A.improve(alpha);A.k++;A.test()};
  A.observe('pos');A.test();return A}
