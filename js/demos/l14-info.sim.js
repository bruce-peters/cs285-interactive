// Entropy, mutual information and empowerment on a small grid, computed exactly.
// The gripper picks one of five moves (two cells each, or stay). Then the table is bumped n times: each bump shifts it one cell in a random direction, or not at all.
export const NX=9,NZ=7,N=NX*NZ,MOVES=[[1,0],[-1,0],[0,-1],[0,1],[0,0]],NAMES=['right','left','back','front','stay'];
export const id=(x,z)=>z*NX+x;
// places: start cell and walls. The pocket has walls on three sides.
export const PLACE={open:{s:id(4,3),walls:[]},corner:{s:id(0,0),walls:[]},pocket:{s:id(4,3),walls:[[3,2],[4,2],[5,2],[3,3],[5,3],[3,4],[5,4]].map(([x,z])=>id(x,z))}};
export const step=(s,a,W)=>{const x=s%NX+MOVES[a][0],z=(s/NX|0)+MOVES[a][1];return x<0||z<0||x>=NX||z>=NZ||W.includes(id(x,z))?s:id(x,z)};
export const H=p=>{let h=0;for(const v of p)if(v>1e-15)h-=v*Math.log2(v);return h};
export function bump(p,W,n){for(let k=0;k<n;k++){const q=new Float64Array(N);for(let s=0;s<N;s++)if(p[s])for(let a=0;a<5;a++)q[step(s,a,W)]+=p[s]/5;p=q}return p}
// pa: chance of each move. Returns p(s'|a) per move, the marginal, both entropies and the mutual information in bits.
export function info(place,n,pa){const{s,walls:W}=PLACE[place],cond=MOVES.map((_,a)=>{const p=new Float64Array(N);p[step(step(s,a,W),a,W)]=1;return bump(p,W,n)}),m=new Float64Array(N);cond.forEach((c,a)=>c.forEach((v,i)=>m[i]+=pa[a]*v));
  const Hs=H(m),Hsa=cond.reduce((t,c,a)=>t+pa[a]*H(c),0);return{cond,m,Hs,Hsa,I:Math.max(0,Hs-Hsa)}}
export const weights=fav=>[fav,...Array(4).fill((1-fav)/4)];
// one random run, as a list of cells
export function run(place,n,pa,u){const{s,walls:W}=PLACE[place];let r=u(),a=0;while(a<4&&(r-=pa[a])>=0)a++;const P=[s];for(let k=0;k<2;k++)P.push(step(P.at(-1),a,W));for(let k=0;k<n;k++)P.push(step(P.at(-1),Math.floor(u()*5),W));return{a,P}}
