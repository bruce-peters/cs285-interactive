// 7 x 3 tiles. A small prize (0.2) sits 2 moves to the left of the start, the tray (1.0) sits 4 moves to the right. Either one ends the run, and so do 30 moves.
export const NX=7,NZ=3,S=NX*NZ,START=NX+2,SMALL=NX,BIG=NX+6,PRIZE={[SMALL]:.2,[BIG]:1},CAP=30,G=.95,MOVES=[[1,0],[-1,0],[0,-1],[0,1]];
export const move=(s,a)=>{const i=s%NX+MOVES[a][0],j=(s/NX|0)+MOVES[a][1];return i<0||j<0||i>=NX||j>=NZ?s:j*NX+i};
// Three rules for step 1 of online Q-learning. They return the chance of each action.
const ties=q=>{const m=Math.max(...q),t=q.map(x=>x>m-1e-12);const n=t.filter(Boolean).length;return t.map(b=>b?1/n:0)};
export const rule={greedy:q=>ties(q),
  eps:(q,e)=>{const g=ties(q),n=q.length;return g.map(p=>p*(1-e)+(1-p)*e/(n-1))},      // slide version: e/(|A|-1) on each other action
  boltz:(q,T)=>{const m=Math.max(...q),w=q.map(x=>Math.exp((x-m)/T)),z=w.reduce((a,b)=>a+b);return w.map(x=>x/z)}};
export class Learner{
  constructor(u){this.u=u;this.Q=Array.from({length:S},()=>[0,0,0,0]);this.N=new Uint32Array(S);this.s=START;this.t=0;this.steps=0;this.last=null;this.found={small:0,big:0}}
  go(kind,x,al){const{s,Q}=this,p=rule[kind](Q[s],x);let q=this.u(),a=0;while(a<3&&(q-=p[a])>=0)a++;const n=move(s,a),r=PRIZE[n]??0,end=n in PRIZE,old=Q[s][a],mx=end?0:Math.max(...Q[n]),y=r+G*mx;Q[s][a]+=al*(y-old);
    this.last={s,a,n,r,end,old,mx,y,now:Q[s][a]};this.N[s]++;this.steps++;this.t++;if(end)this.found[r===1?'big':'small']++;this.s=n;if(end||this.t>=CAP){this.s=START;this.t=0}return this.last}
  // What the greedy policy would earn from the start now.
  greedy(){let s=START;const P=[s];for(let t=0;t<CAP;t++){const q=this.Q[s],m=Math.max(...q);if(m<=0)return{P,r:0};s=move(s,q.indexOf(m));P.push(s);if(s in PRIZE)return{P,r:PRIZE[s]}}return{P,r:0}}}
// Share of learners whose greedy policy goes to the big prize, after n steps.
export function success(kind,x,al,n,seeds,rng){let k=0;for(let i=0;i<seeds;i++){const L=new Learner(rng(500+i));for(let t=0;t<n;t++)L.go(kind,x,al);k+=L.greedy().r===1}return k/seeds}
