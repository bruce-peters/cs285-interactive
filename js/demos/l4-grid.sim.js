// A small grid world used by Lecture 4, clips 3 to 5. No three.js here, so Node can test it.
// Cells: '.' free, '#' wall, 'P' pit (ends the run, reward -1), 'G' goal (ends the run, reward +1). Every step costs STEP.
export const NX=6,NZ=4,NS=NX*NZ,STEP=.04,DIRS=[[0,-1],[1,0],[0,1],[-1,0]],NAMES=['back','right','front','left'],TEX=['\\uparrow','\\rightarrow','\\downarrow','\\leftarrow'];
export const MAP='.....G..#..P....P.......'.split(''),START=18;
// the same table with the goal in the front right corner
export const MOVED=MAP.map((c,s)=>s===5?'.':s===23?'G':c);
export const ends=c=>c==='G'||c==='P',pay=c=>c==='G'?1:c==='P'?-1:0;
const go=(M,s,d)=>{const i=s%NX+DIRS[d][0],j=(s/NX|0)+DIRS[d][1],n=j*NX+i;return i<0||j<0||i>=NX||j>=NZ||M[n]==='#'?s:n};
// The move works with chance 1-slip. Otherwise it goes to one of the two sides. out: [[next state, chance], ...]
export function moves(M,s,a,slip){if(ends(M[s])||M[s]==='#')return[[s,1]];const o=[[go(M,s,a),1-slip]];if(slip>0)for(const d of[(a+1)%4,(a+3)%4]){const n=go(M,s,d),k=o.find(x=>x[0]===n);k?k[1]+=slip/2:o.push([n,slip/2])}return o}
export const reward=(M,s,a,slip)=>ends(M[s])||M[s]==='#'?0:moves(M,s,a,slip).reduce((r,[n,p])=>r+p*pay(M[n]),-STEP);
export const random=()=>new Float64Array(4).fill(.25);
// Total expected reward over the next T steps, exactly. pi(t,s) gives 4 chances. Works backwards from the last step.
export function evaluate(M,slip,T,pi){const Q=[],V=[];let nV=new Float64Array(NS);
  const tr=Array.from({length:NS},(_,s)=>DIRS.map((_,a)=>[reward(M,s,a,slip),moves(M,s,a,slip)]));
  for(let t=T-1;t>=0;t--){const q=new Float64Array(NS*4),v=new Float64Array(NS);for(let s=0;s<NS;s++){if(ends(M[s])||M[s]==='#')continue;const p=pi(t,s);for(let a=0;a<4;a++){let x=tr[s][a][0];for(const[n,w]of tr[s][a][1])x+=w*nV[n];q[s*4+a]=x;v[s]+=p[a]*x}}Q[t]=q;V[t]=v;nV=v}
  return{Q,V}}
// The best action under Q, at every step of the run. Ties are shared.
export function greedy(Q){const P=Q.map(q=>{const p=new Float64Array(NS*4);for(let s=0;s<NS;s++){let m=-1e9,k=0;for(let a=0;a<4;a++)m=Math.max(m,q[s*4+a]);for(let a=0;a<4;a++)if(q[s*4+a]>m-1e-9)k++;for(let a=0;a<4;a++)p[s*4+a]=q[s*4+a]>m-1e-9?1/k:0}return p});return(t,s)=>P[t].subarray(s*4,s*4+4)}
// Chance of standing on the goal within T steps, exactly.
export function success(M,slip,T,pi,s0=START){let p=new Float64Array(NS);p[s0]=1;for(let t=0;t<T;t++){const n=new Float64Array(NS);for(let s=0;s<NS;s++)if(p[s]){if(ends(M[s])){n[s]+=p[s];continue}const w=pi(t,s);for(let a=0;a<4;a++)if(w[a])for(const[k,q]of moves(M,s,a,slip))n[k]+=p[s]*w[a]*q}p=n}return M.reduce((x,c,s)=>x+(c==='G'?p[s]:0),0)}

// ---- the four families, all learning by trial and error in the same grid. Each round: sample, estimate, improve ----
export const TMAX=30;
export function step(M,s,a,slip,u){let r=u();for(const[n,p]of moves(M,s,a,slip))if((r-=p)<0)return n;return moves(M,s,a,slip)[0][0]}
const pick=(p,u)=>{let r=u();for(let a=0;a<4;a++)if((r-=p[a])<0)return a;return 3},arg=(q,s,u)=>{let m=-1e9,b=0,k=0;for(let a=0;a<4;a++){const x=q[s*4+a];if(x>m+1e-12){m=x;b=a;k=1}else if(x>m-1e-12&&u()<1/++k)b=a}return b};
const soft=(th,s)=>{const p=new Float64Array(4);let m=-1e9,z=0;for(let a=0;a<4;a++)m=Math.max(m,th[s*4+a]);for(let a=0;a<4;a++)z+=p[a]=Math.exp(th[s*4+a]-m);for(let a=0;a<4;a++)p[a]/=z;return p};
const episode=(M,slip,act,u)=>{let s=START;const E=[];for(let t=0;t<TMAX&&!ends(M[s]);t++){const a=act(s),n=step(M,s,a,slip,u);E.push([s,a,pay(M[n])-STEP,n]);s=n}return E};
const oneHot=(q,u)=>(t,s)=>{const p=new Float64Array(4);p[arg(q,s,u)]=1;return p};
// ups counts single value, model or policy table updates: the "compute" bill.
export const FAMILIES={
  pg(u){const th=new Float64Array(NS*4);let n=0,ups=0;return{th,batch:10,policy:()=>(t,s)=>soft(th,s),get n(){return n},get ups(){return ups},
    round(M,slip){const D=[];for(let i=0;i<10;i++)D.push(episode(M,slip,s=>pick(soft(th,s),u),u));n+=10;
      const R=D.map(E=>E.reduce((x,e)=>x+e[2],0)),b=R.reduce((a,b)=>a+b)/10,g=new Float64Array(NS*4);
      D.forEach((E,i)=>E.forEach(([s,a])=>{const p=soft(th,s);ups++;for(let k=0;k<4;k++)g[s*4+k]+=((k===a?1:0)-p[k])*(R[i]-b)/10}));for(let i=0;i<g.length;i++)th[i]+=2*g[i]}}},
  ac(u){const th=new Float64Array(NS*4),V=new Float64Array(NS);let n=0,ups=0;return{th,V,batch:10,policy:()=>(t,s)=>soft(th,s),get n(){return n},get ups(){return ups},
    round(M,slip){const D=[];for(let i=0;i<10;i++)D.push(...episode(M,slip,s=>pick(soft(th,s),u),u));n+=10;
      for(let k=0;k<10;k++)for(let i=D.length-1;i>=0;i--){const[s,,r,m]=D[i];ups++;V[s]+=.1*(r+(ends(M[m])?0:V[m])-V[s])}
      const g=new Float64Array(NS*4);for(const[s,a,r,m]of D){const A=r+(ends(M[m])?0:V[m])-V[s],p=soft(th,s);ups++;for(let k=0;k<4;k++)g[s*4+k]+=((k===a?1:0)-p[k])*A/10}for(let i=0;i<g.length;i++)th[i]+=4*g[i]}}},
  q(u){const Q=new Float64Array(NS*4),D=[];let n=0,ups=0;return{Q,batch:1,policy:()=>oneHot(Q,()=>.99),get n(){return n},get ups(){return ups},
    // the goal moved: we know the reward, so the stored moves can be given their new reward. The values still have to be learned again.
    moved(M){const K=D.filter(d=>!ends(M[d[0]]));D.length=0;for(const d of K){d[2]=pay(M[d[3]])-STEP;D.push(d)}},
    round(M,slip){D.push(...episode(M,slip,s=>u()<.2?Math.floor(u()*4):arg(Q,s,u),u));n++;
      for(let k=0;k<200;k++){const[s,a,r,m]=D[Math.floor(u()*D.length)];ups++;let x=0;if(!ends(M[m]))x=Math.max(Q[m*4],Q[m*4+1],Q[m*4+2],Q[m*4+3]);Q[s*4+a]+=.2*(r+x-Q[s*4+a])}}}},
  mb(u){const N=new Float64Array(NS*4),C=new Float64Array(NS*4*NS),Q=new Float64Array(NS*4);let n=0,ups=0;const m={Q,N,C,batch:1,policy:()=>oneHot(Q,()=>.99),get n(){return n},get ups(){return ups},
    // plan: Bellman backups through the learned model only. A pair with no data is assumed to go nowhere.
    plan(M){Q.fill(0);for(let k=0;k<TMAX;k++)for(let s=0;s<NS;s++){if(ends(M[s])||M[s]==='#')continue;for(let a=0;a<4;a++){const c=N[s*4+a];ups++;if(!c){Q[s*4+a]=0;continue}let x=-STEP;for(let j=0;j<NS;j++){const w=C[(s*4+a)*NS+j];if(w)x+=w/c*(ends(M[j])?pay(M[j]):Math.max(Q[j*4],Q[j*4+1],Q[j*4+2],Q[j*4+3]))}Q[s*4+a]=x}}},
    round(M,slip){for(const[s,a,,k]of episode(M,slip,s=>u()<.1?Math.floor(u()*4):arg(Q,s,u),u)){N[s*4+a]++;C[(s*4+a)*NS+k]++;ups++}n++;m.plan(M)},moved(M){m.plan(M)}};return m},
  es(u){const th=new Float64Array(NS*4);let n=0,ups=0;return{th,batch:40,policy:()=>(t,s)=>soft(th,s),get n(){return n},get ups(){return ups},
    round(M,slip){const E=[];for(let i=0;i<20;i++){const e=Float64Array.from(th,()=>u.normal());let R=0;for(const g of[1,-1]){const h=th.map((v,j)=>v+g*e[j]);R+=g*episode(M,slip,s=>pick(soft(h,s),u),u).reduce((x,q)=>x+q[2],0)}E.push([e,R])}n+=40;
      for(const[e,R]of E)for(let j=0;j<th.length;j++)th[j]+=1.5*R*e[j]/20;ups+=20}}}};
