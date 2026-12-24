// A part is moved one tile at a time. Entering the tray pays +10, falling into the gap costs 10 (both end the run), any other move costs 1.
export const NX=7,NZ=5,TRAY=[6,3],GAP=[[2,3],[3,3],[4,3]],MOVES=[[1,0,'right'],[-1,0,'left'],[0,-1,'back'],[0,1,'front']];
const id=(i,j)=>j*NX+i,END=id(...TRAY),HOLE=GAP.map(g=>id(...g));
export const isTray=(i,j)=>id(i,j)===END,isGap=(i,j)=>HOLE.includes(id(i,j));
export const next=(i,j,a)=>{const x=i+MOVES[a][0],z=j+MOVES[a][1];return x<0||z<0||x>=NX||z>=NZ?[i,j]:[x,z]};
export const reward=(i,j)=>isTray(i,j)?10:isGap(i,j)?-10:-1;
// The policy's usual move: along a shortest way to the tray that does not enter the gap. Ties go to the first move in MOVES.
const D=new Array(NX*NZ).fill(99);{D[END]=0;for(let k=0;k<20;k++)for(let j=0;j<NZ;j++)for(let i=0;i<NX;i++)if(!isTray(i,j)&&!isGap(i,j))D[id(i,j)]=Math.min(...MOVES.map((_,a)=>1+D[id(...next(i,j,a))]))}
export const usual=(i,j)=>{const d=MOVES.map((_,a)=>D[id(...next(i,j,a))]);return d.indexOf(Math.min(...d))};
export const probs=(i,j,eps)=>MOVES.map((_,a)=>eps/4+(a===usual(i,j)?1-eps:0));
export function qs(V,i,j){return MOVES.map((_,a)=>{const s=next(i,j,a),r=reward(...s);return isTray(...s)||isGap(...s)?r:r+V[id(...s)]})}
// Exact V of this policy: apply V(s) = sum_a pi(a|s) Q(s,a) until it stops changing.
export function solve(eps){const V=new Float64Array(NX*NZ);for(let k=0;k<4000;k++){let d=0;for(let j=0;j<NZ;j++)for(let i=0;i<NX;i++){if(isTray(i,j)||isGap(i,j))continue;const p=probs(i,j,eps),v=qs(V,i,j).reduce((s,q,a)=>s+q*p[a],0);d=Math.max(d,Math.abs(v-V[id(i,j)]));V[id(i,j)]=v}if(d<1e-7)break}return V}
export const at=(V,i,j)=>V[id(i,j)];
