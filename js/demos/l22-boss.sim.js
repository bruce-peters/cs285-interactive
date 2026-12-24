// Two-level control on a table with walls. The low level goes straight towards a subgoal z and knows nothing about walls.
// The high level picks a new z every k steps and learns with Q(s, z) <- r_1 + ... + r_k + gamma^k max Q(s', z').
// Reward 1 at the final goal, 0 everywhere else. k = 0 means no hierarchy: plain Q-learning over the four moves.
export const NX=13,NZ=7,S=NX*NZ,START=[0,6],GOAL=[12,0],LEN=120,GAM=.97,MOVES=[[1,0],[-1,0],[0,1],[0,-1]];
export const id=(i,j)=>j*NX+i;export const WALLS=[];for(let j=2;j<7;j++)WALLS.push([4,j]);for(let j=0;j<5;j++)WALLS.push([8,j]);
const W=new Set(WALLS.map(w=>id(...w)));export const isWall=s=>W.has(s);
export const go=(s,a)=>{const i=s%NX+MOVES[a][0],j=(s/NX|0)+MOVES[a][1];return i<0||j<0||i>=NX||j>=NZ||W.has(id(i,j))?s:id(i,j)};
export const SUB=[];for(let j=0;j<NZ;j+=2)for(let i=0;i<NX;i+=2){const s=id(i,j);if(!W.has(s))SUB.push(s)}
// Low level: close the larger gap first. If that is blocked, try the other direction. If both are blocked, it stays put.
export function lo(s,z){const dx=z%NX-s%NX,dz=(z/NX|0)-(s/NX|0),a=dx>0?0:1,b=dz>0?2:3,o=Math.abs(dx)>=Math.abs(dz)?[dx&&a,dz&&b]:[dz&&b,dx&&a];
  const list=Math.abs(dx)>=Math.abs(dz)?[[dx,a],[dz,b]]:[[dz,b],[dx,a]];for(const[d,m]of list)if(d&&go(s,m)!==s)return m;return-1}
export function boss(k,u,{eps=.15,lr=.5}={}){const nA=k?SUB.length:4,Q=new Float64Array(S*nA),g=id(...GOAL),mx=s=>{let m=0;for(let a=0;a<nA;a++)m=Math.max(m,Q[s*nA+a]);return m},
    pick=(s,e)=>{if(u()<e)return u()*nA|0;const m=mx(s);let c=0,b=0;for(let a=0;a<nA;a++)if(Q[s*nA+a]>=m-1e-9&&u()*++c<1)b=a;return b};
  return{Q,nA,mx,episode(e=eps,learn=true){let s=id(...START),t=0,dec=0;const P=[s],zs=[];while(t<LEN&&s!==g){const a=pick(s,e),s0=s;let r=0,h=0;dec++;if(k){zs.push([t,SUB[a]]);while(h<k&&t<LEN&&s!==g){const m=lo(s,SUB[a]);if(m>=0)s=go(s,m);h++;t++;P.push(s);if(s===g)r=GAM**(h-1)}}else{s=go(s,a);h=1;t++;P.push(s);if(s===g)r=1}
      if(learn){const y=r+(s===g?0:GAM**h*mx(s)),i=s0*nA+a;Q[i]+=lr*(y-Q[i])}}return{P,zs,ok:s===g,t,dec}}}}
