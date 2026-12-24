// Goal-conditioned Q-learning on a table with walls. One table Q(s, a, g) for every goal at once.
// Reward -1 per step until s = g, no discount, so -V(s, g) counts steps. Unknown pairs start at -CAP: "no idea, call it CAP steps".
export const NX=9,NZ=6,S=NX*NZ,CAP=40,LEN=25,HOME=[0,5],MOVES=[[1,0],[-1,0],[0,1],[0,-1]];
export const id=(i,j)=>j*NX+i,WALLS=[[4,2],[4,3],[4,4],[4,5]];
const W=new Set(WALLS.map(w=>id(...w)));export const isWall=s=>W.has(s);
export const go=(s,a)=>{const i=s%NX+MOVES[a][0],j=(s/NX|0)+MOVES[a][1];return i<0||j<0||i>=NX||j>=NZ||W.has(id(i,j))?s:id(i,j)};
export const FREE=Array.from({length:S},(_,s)=>s).filter(s=>!W.has(s));
export function agent(u,p){const Q=new Float32Array(S*4*S).fill(-CAP),q=(s,a,g)=>Q[(s*4+a)*S+g],V=(s,g)=>s===g?0:Math.max(q(s,0,g),q(s,1,g),q(s,2,g),q(s,3,g)),buf=[];let runs=0,hits=0;
  const best=(s,g,u)=>{const v=V(s,g),A=[0,1,2,3].filter(a=>q(s,a,g)>=v-1e-6);return A[u?u()*A.length|0:0]};
  return{q,V,best,get runs(){return runs},get hits(){return hits},buf,
    // One run: random start, random commanded goal, follow the policy with 30% random moves, stop at the goal or after 25 steps.
    // Then 500 replayed steps. With chance p the goal is swapped for a state reached later in the same run, else the commanded goal stays.
    run(){const h=FREE[u()*FREE.length|0];let g=h;while(g===h)g=FREE[u()*FREE.length|0];const P=[h],A=[];let s=h;for(let t=0;t<LEN&&s!==g;t++){const a=u()<.3?u()*4|0:best(s,g,u);A.push(a);s=go(s,a);P.push(s)}
      runs++;hits+=s===g;buf.push({P,A,g});
      for(let k=0;k<20*LEN;k++){const r=buf[u()*buf.length|0],t=u()*r.A.length|0,goal=u()<p?r.P[t+1+(u()*(r.P.length-t-1)|0)]:r.g,s=r.P[t],n=r.P[t+1];if(s===goal)continue;Q[(s*4+r.A[t])*S+goal]=Math.max(-CAP,-1+V(n,goal))}
      return{P,g,ok:s===g}},
    // Follow the best known move
    walk(g,from=id(...HOME)){const P=[from];let s=from;for(let t=0;t<CAP&&s!==g;t++){s=go(s,best(s,g));if(P.length>1&&s===P.at(-1)&&V(s,g)<=-CAP)break;P.push(s)}return{P,ok:s===g}},
    // share of all (start, goal) pairs that the greedy policy solves
    score(){let k=0,n=0;for(const g of FREE)for(const h of FREE)if(h!==g){n++;k+=this.walk(g,h).ok}return k/n}}}
// True shortest number of steps from s to every cell
export function steps(from){const D=new Array(S).fill(Infinity),q=[from];D[from]=0;while(q.length){const s=q.shift();for(let a=0;a<4;a++){const n=go(s,a);if(D[n]===Infinity){D[n]=D[s]+1;q.push(n)}}}return D}
