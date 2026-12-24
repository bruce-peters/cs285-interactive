// The full batch actor-critic loop on a 9 x 6 grid over the table. Tables stand in for the actor and critic networks.
// Each move costs 1, bumping the mug costs 5 more, reaching the tray pays 10 and ends the run. gamma 0.98, at most 60 moves.
export const NX=9,NZ=6,G=.98,CAP=60,START=[0,4],TRAY=[8,1],MUG=[[4,2],[4,3],[3,2],[3,3]],MOVES=[[1,0],[-1,0],[0,-1],[0,1]];
const id=(i,j)=>j*NX+i,W=new Set(MUG.map(m=>id(...m))),END=id(...TRAY),S=NX*NZ;
export const isMug=(i,j)=>W.has(id(i,j));
export const env=(s,a)=>{const i=s%NX+MOVES[a][0],j=(s/NX|0)+MOVES[a][1];if(i<0||j<0||i>=NX||j>=NZ)return[s,-1,false];const n=id(i,j);return W.has(n)?[s,-6,false]:n===END?[n,9,true]:[n,-1,false]};
export class Agent{
  constructor(u){this.u=u;this.H=new Float64Array(S*4);this.V=new Float64Array(S)}
  pi(s){const h=this.H.subarray(s*4,s*4+4),m=Math.max(...h),e=[0,1,2,3].map(a=>Math.exp(h[a]-m)),z=e[0]+e[1]+e[2]+e[3];return e.map(x=>x/z)}
  run(greedy){let s=id(...START),R=0;const T=[],P=[s];for(let t=0;t<CAP;t++){const p=this.pi(s);let a=0;if(greedy)a=p.indexOf(Math.max(...p));else{let q=this.u();while(a<3&&(q-=p[a])>0)a++}const[n,r,end]=env(s,a);T.push([s,a,r,n,end]);R+=r;s=n;P.push(s);if(end)break}return{T,R,P}}
  // One pass: run the policy, fit the critic, estimate advantages, take a gradient step.
  iterate(batch,{est='gae',lam=.9,ap=.35,av=.5}){const B=Array.from({length:batch},()=>this.run()),{V}=this,g=new Float64Array(S*4);let ret=0,N=0;
    for(const{T,R}of B){ret+=R/batch;N+=T.length;let q=T.at(-1)[4]?0:est==='rtg'?0:V[T.at(-1)[3]],adv=0;
      for(let t=T.length-1;t>=0;t--){const[s,a,r,n,end]=T[t],vn=end?0:V[n],d=r+G*vn-V[s];q=r+G*q;adv=d+G*lam*adv;T[t].A=est==='rtg'?q:est==='base'?q-V[s]:est==='ac'?d:adv;T[t].y=est==='ac'?r+G*vn:q}}
    for(const{T}of B)for(const x of T){const p=this.pi(x[0]);for(let b=0;b<4;b++)g[x[0]*4+b]+=x.A*((b===x[1])-p[b])/N}
    if(est!=='rtg'){const y=new Float64Array(S),c=new Float64Array(S);for(const{T}of B)for(const x of T){y[x[0]]+=x.y;c[x[0]]++}for(let s=0;s<S;s++)if(c[s])V[s]+=av*(y[s]/c[s]-V[s])}
    for(let i=0;i<g.length;i++)this.H[i]+=ap*20*g[i];return ret}
}
// Learning curve: average reward per run against runs used, over several seeds.
export function curve(o,batch,total,seeds,rng){const its=Math.floor(total/batch),C=new Float64Array(its),last=[];for(let k=0;k<seeds;k++){const A=new Agent(rng(100+k));for(let i=0;i<its;i++){const r=A.iterate(batch,o);C[i]+=r/seeds;if(i>=its-Math.ceil(40/batch))last.push(r)}}return{pts:Array.from(C,(r,i)=>[(i+1)*batch,r]),last:last.reduce((a,b)=>a+b)/last.length}}
