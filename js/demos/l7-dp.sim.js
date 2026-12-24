// Known world: 7 x 4 tiles. The tray pays 1, the scrap bin 0.3, the gap costs 1, and all three end the run. A move slips sideways with chance "slip".
export const NX=7,NZ=4,S=NX*NZ,MOVES=[[1,0,'right'],[-1,0,'left'],[0,-1,'back'],[0,1,'front']],SIDE=[[2,3],[2,3],[0,1],[0,1]];
export const PRIZE={6:1,21:.3,10:-1,17:-1}; // tile number j*7+i: tray (6,0), bin (0,3), gap (3,1) and (3,2)
export const isEnd=s=>s in PRIZE;
const move=(s,a)=>{const i=s%NX+MOVES[a][0],j=(s/NX|0)+MOVES[a][1];return i<0||j<0||i>=NX||j>=NZ?s:j*NX+i};
export const outcomes=(s,a,slip)=>[[a,1-slip],[SIDE[a][0],slip/2],[SIDE[a][1],slip/2]].filter(o=>o[1]>0).map(([b,p])=>{const n=move(s,b);return{n,p,r:PRIZE[n]??0}});
// Q(s,a) = E[ r + gamma V(s') ]. Nothing follows an end tile.
export const q=(V,s,a,g,slip)=>outcomes(s,a,slip).reduce((x,{n,p,r})=>x+p*(r+(isEnd(n)?0:g*V[n])),0);
export const qs=(V,s,g,slip)=>[0,1,2,3].map(a=>q(V,s,a,g,slip));
export const zeros=()=>new Float64Array(S);
export const RANDOM=()=>Array.from({length:S},()=>-1); // -1 means: pick any of the four moves
const sweepWith=(V,f)=>{const W=zeros();let d=0;for(let s=0;s<S;s++)if(!isEnd(s)){W[s]=f(s);d=Math.max(d,Math.abs(W[s]-V[s]))}return{V:W,d}};
// Policy evaluation, one sweep: V(s) <- Q(s, pi(s)). Value iteration, one sweep: V(s) <- max_a Q(s,a).
export const evalSweep=(V,pi,g,slip)=>sweepWith(V,s=>{const x=qs(V,s,g,slip);return pi[s]<0?(x[0]+x[1]+x[2]+x[3])/4:x[pi[s]]});
export const viSweep=(V,g,slip)=>sweepWith(V,s=>Math.max(...qs(V,s,g,slip)));
// Keep the old move unless another one is really better, so ties do not count as changes.
export const improve=(V,pi,g,slip)=>pi.map((a,s)=>{if(isEnd(s))return a;const x=qs(V,s,g,slip),m=Math.max(...x);return a>=0&&x[a]>m-1e-9?a:x.findIndex(v=>v>m-1e-9)});
export const evaluate=(V,pi,g,slip,tol=1e-6)=>{let n=0,d;do{({V,d}=evalSweep(V,pi,g,slip));n++}while(d>tol&&n<3000);return{V,n}};
export const optimal=(g,slip)=>{let V=zeros(),d,n=0;do{({V,d}=viSweep(V,g,slip));n++}while(d>1e-9&&n<5000);return{V,pi:improve(V,RANDOM(),g,slip),n}};
