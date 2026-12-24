// Off-dynamics RL on a small table map: plan in a simulator that has no clamp, for a real cell that has one.
// Two domain classifiers are fitted by counting transitions. Their logs give the reward correction of Eysenbach et al.
export const NX=9,NZ=5,START=[0,3],GOAL=[8,3],MOVES=[[1,0],[-1,0],[0,1],[0,-1]];
const id=(i,j)=>j*NX+i,inside=(i,j)=>i>=0&&i<NX&&j>=0&&j<NZ;
// world: which walls exist where. 'clamp': only the real cell has the clamp. 'open': only the simulator has it.
const CLAMP=[[4,1],[4,2],[4,3]],isWall=(i,j)=>CLAMP.some(c=>c[0]===i&&c[1]===j);
export const wall=(world,real)=>real===(world==='clamp');
const step=(i,j,a,w)=>{const x=i+MOVES[a][0],z=j+MOVES[a][1];return!inside(x,z)||w&&isWall(x,z)?[i,j]:[x,z]};
// 90% the move you asked for, 10% shared by all four moves and staying put. So every one-step outcome is possible in both, just rare.
export function next(i,j,a,w){const P=new Map(),add=(c,p)=>{const k=id(...c);P.set(k,(P.get(k)||0)+p)};add(step(i,j,a,w),.9);for(let b=0;b<4;b++)add(step(i,j,b,w),.02);add([i,j],.02);
  return P}
// Count n transitions per state and action in each world. uneven: the real robot has 20 times less data in the front row.
// The real robot can never stand inside its clamp, so those cells have no real data at all.
export function collect(world,n,u,uneven=false){const C=[];for(let s=0;s<NX*NZ;s++){const i=s%NX,j=s/NX|0;C.push(MOVES.map((_,a)=>{const draw=(w,m)=>{const P=[...next(i,j,a,w)],c=new Map();for(let k=0;k<m;k++){let r=u(),q=P[0][0];for(const[t,p]of P){if((r-=p)<0){q=t;break}}c.set(q,(c.get(q)||0)+1)}return c};
    const nt=wall(world,true)&&isWall(i,j)?0:uneven&&j>3?Math.max(1,Math.round(n/20)):n;return{T:draw(wall(world,true),nt),S:draw(wall(world,false),n),nt,ns:n}}))}return C}
const AL=.1; // a tenth of a count for every outcome never seen, so no log of zero
export function terms(c,t){const T=(c.T.get(t)||0)+AL,S=(c.S.get(t)||0)+AL,p=T/(T+S),q=(c.nt+AL)/(c.nt+c.ns+2*AL);return{sas:Math.log(p),sa:Math.log(q),sasS:Math.log(1-p),saS:Math.log(1-q),p,q}}
export const delta=(c,t,mode='both')=>{const m=terms(c,t);return mode==='none'?0:mode==='sas'?m.sas-m.sasS:m.sas-m.sa-m.sasS+m.saS};
// Value iteration in the simulator with reward -1 per step plus lam * delta r. Goal ends the episode.
export function plan(world,C,mode,lam=1){const V=new Float64Array(NX*NZ),g=id(...GOAL),W=wall(world,false),Q=(s,a)=>{let q=-1;for(const[t,p]of next(s%NX,s/NX|0,a,W))q+=p*(lam*(C?delta(C[s][a],t,mode):0)+(t===g?0:V[t]));return q};
  for(let k=0;k<400;k++){let d=0;for(let s=0;s<V.length;s++){if(s===g)continue;let b=-1e9;for(let a=0;a<4;a++)b=Math.max(b,Q(s,a));b=Math.max(b,-60);d=Math.max(d,Math.abs(b-V[s]));V[s]=b}if(d<1e-6)break}
  return{V,pi:[...V].map((_,s)=>{let b=0,m=-1e9;for(let a=0;a<4;a++){const q=Q(s,a);if(q>m+1e-6){m=q;b=a}}return b})}}
// Follow the plan without slips. Returns the cells and how it ended.
export function walk(world,pi,real,max=40){let[i,j]=START;const P=[[i,j]],w=wall(world,real);let stuck=null;for(let t=0;t<max;t++){if(i===GOAL[0]&&j===GOAL[1])return{P,ok:true,steps:P.length-1};const a=pi[id(i,j)],n=step(i,j,a,w);if(n[0]===i&&n[1]===j){stuck=[i,j,a];break}[i,j]=n;P.push([i,j])}return{P,ok:false,stuck,steps:P.length-1}}
export{id,step,isWall,CLAMP};
