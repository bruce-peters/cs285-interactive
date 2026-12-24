// State marginal matching on a small grid. One run lasts T moves (one cell each, or stay). Everything is computed exactly.
// Each round: 1. the policy goes where log p*(s) - log d(s) adds up highest (dynamic programming), 2. the density model d is fitted again.
export const NX=11,NZ=7,N=NX*NZ,T=20,START=3*NX+5,MOVES=[[1,0],[-1,0],[0,1],[0,-1],[0,0]];
export const WALLS=[[3,0],[3,1],[3,2],[3,4],[3,5],[3,6],[7,0],[7,1],[7,2],[7,4],[7,5],[7,6]].map(([x,z])=>z*NX+x),wall=new Set(WALLS),FREE=[...Array(N).keys()].filter(s=>!wall.has(s)),F=FREE.length;
const NEXT=Array.from({length:N},(_,s)=>MOVES.map(([dx,dz])=>{const x=s%NX+dx,z=(s/NX|0)+dz,q=z*NX+x;return x<0||z<0||x>=NX||z>=NZ||wall.has(q)?s:q}));
// target: every free cell the same, or the right room `more` times as much as the rest
export const target=more=>{const p=new Float64Array(N);let t=0;for(const s of FREE)t+=p[s]=s%NX>7?more:1;return p.map(v=>v/t)};
// best plan for a reward on states. Ties are broken at random. Returns the chance of each state, averaged over the T moves, and the path.
export function best(r,u){const V=[new Float64Array(N)],A=[];for(let t=T-1;t>=0;t--){const v=new Float64Array(N),a=new Int8Array(N),W=V[0];for(const s of FREE){let m=-1e18,c=0;for(let k=0;k<5;k++){const q=NEXT[s][k],g=r[q]+W[q];if(g>m+1e-9){m=g;c=1;a[s]=k}else if(g>m-1e-9&&u()<1/++c)a[s]=k}v[s]=m}V.unshift(v);A.unshift(a)}
  const d=new Float64Array(N),path=[START];let s=START;for(let t=0;t<T;t++){s=NEXT[s][A[t][s]];d[s]+=1/T;path.push(s)}return{d,path}}
export const KL=(p,q)=>{let k=0;for(const s of FREE)if(p[s]>0)k+=p[s]*Math.log2(p[s]/q[s]);return k},H=p=>{let h=0;for(const s of FREE)if(p[s]>0)h-=p[s]*Math.log2(p[s]);return h};
export function game(u,eps=.002){const G={k:0,last:null,mix:new Float64Array(N),path:[START],r:new Float64Array(N),d:new Float64Array(N),
  // the density model starts knowing nothing: the same everywhere. eps keeps it above 0
  model:Float64Array.from({length:N},(_,s)=>wall.has(s)?0:1/F),
  round(all,p){G.r=G.model.map((d,s)=>wall.has(s)?0:Math.log(p[s])-Math.log(d));const b=best(G.r,u);G.last=b.d;G.path=b.path;G.k++;G.mix=G.mix.map((v,s)=>v+(b.d[s]-v)/G.k);const fit=all?G.mix:G.last;G.model=fit.map((v,s)=>wall.has(s)?0:(1-eps*F)*v+eps)}};return G}
