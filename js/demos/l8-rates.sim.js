// Clip 3: one Q-learning loop with three processes. Each round: collect M robot steps, then take K*M gradient steps, copying the target every N of them.
export const NX=7,NZ=4,G=.9,GOAL=[6,1],START=[0,2],WALL=new Set(['3,1','3,2']),MOVES=[[1,0],[-1,0],[0,1],[0,-1]],EPS=.3;
const id=(i,j)=>j*NX+i,ok=(i,j)=>i>=0&&i<NX&&j>=0&&j<NZ&&!WALL.has(i+','+j),goal=id(...GOAL);
export const next=(s,a)=>{const i=s%NX,j=Math.floor(s/NX),[x,z]=MOVES[a];return ok(i+x,j+z)?id(i+x,j+z):s};
export const cells=[...Array(NX*NZ).keys()].filter(s=>ok(s%NX,Math.floor(s/NX))&&s!==goal);
export const presets={online:{M:1,K:1,N:1,cap:1},dqn:{M:1,K:1,N:50,cap:1000},fqi:{M:200,K:4,N:50,cap:1000}};
export class Loop{
  constructor(rng,seed=1){this.u=rng(seed);this.q=new Float64Array(NX*NZ*4);this.old=this.q.slice();this.buf=[];this.s=id(...START);this.n={collect:0,grad:0,copy:0};this.left=0;this.todo=0;this.since=0;this.solved=null}
  // does one thing and says which: 'collect', 'grad' or 'copy'
  tick({M,K,N,cap}){const{u,q,old,buf,n}=this;
    if(this.todo>=1&&this.left<=0){if(this.since>=N){old.set(q);this.since=0;n.copy++;return'copy'}
      this.todo--;this.since++;n.grad++;const B=Math.min(16,cap);for(let b=0;b<B;b++){const[s,a,r,s2,end]=B===1?buf[buf.length-1]:buf[Math.floor(u()*buf.length)],y=r+(end?0:G*Math.max(...old.subarray(s2*4,s2*4+4)));q[s*4+a]+=.2*(y-q[s*4+a])}
      if(this.solved==null&&this.success()>=.95)this.solved=n.collect;return'grad'}
    if(this.left<=0)this.left=M;this.left--;this.todo+=K;const s=this.s,a=u()<EPS?Math.floor(4*u()):this.greedy(s),s2=next(s,a),end=s2===goal;
    buf.push([s,a,end?1:0,s2,end]);while(buf.length>cap)buf.shift();this.s=end||u()<.02?cells[Math.floor(u()*cells.length)]:s2;n.collect++;return'collect'}
  greedy(s){const v=this.q.subarray(s*4,s*4+4),m=Math.max(...v),c=[0,1,2,3].filter(a=>v[a]>=m-1e-9);return c[Math.floor(this.u()*c.length)]}
  // share of cells from which the greedy policy reaches the bin
  success(){let k=0;for(const s0 of cells){let s=s0;for(let t=0;t<20&&s!==goal;t++){const v=this.q.subarray(s*4,s*4+4),m=Math.max(...v);if(m<=1e-9)break;s=next(s,v.indexOf(m))}k+=s===goal}return k/cells.length}
  value(t,s){return Math.max(...(t?this.old:this.q).subarray(s*4,s*4+4))}}
export function trial(rng,seed,p,max=6000){const l=new Loop(rng,seed);while(l.solved==null&&l.n.collect<max)l.tick(p);return{robot:l.solved??max,grads:l.n.grad,copies:l.n.copy}}
