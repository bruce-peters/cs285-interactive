// Eight picks. Each pick takes the next part from the left feeder (a=0) or the right one (a=1). Known order, known points.
// A tool change costs TOOL points. Tool 0 = fingers, tool 1 = suction. The arm starts with fingers.
export const D=8,TOOL=3;
export function parts(rng,seed){const u=rng(seed),row=()=>Array.from({length:D},()=>({v:1+Math.floor(u()*9),k:+(u()<.5)}));return[row(),row()]}
// Score of a full or partial list of actions.
export function score(F,acts){let i=[0,0],tool=0,s=0;for(const a of acts){const p=F[a][i[a]++];s+=p.v-(p.k!==tool?TOOL:0);tool=p.k}return s}
export const bits=(n,d=D)=>Array.from({length:d},(_,i)=>n>>(d-1-i)&1);
export const endings=F=>Array.from({length:1<<D},(_,n)=>score(F,bits(n)));
export function greedy(F){let i=[0,0],tool=0,A=[];for(let t=0;t<D;t++){const g=[0,1].map(a=>{const p=F[a][i[a]];return p.v-(p.k!==tool?TOOL:0)}),a=g[1]>g[0]?1:0;tool=F[a][i[a]++].k;A.push(a)}return A}
// UCT score from the slide. Q is the SUM of scores seen below the node, N the number of visits.
export const uct=(q,n,parent,C)=>q/n+2*C*Math.sqrt(2*Math.log(parent)/n);
// E = score of every ending, standing in for a simulator that plays out a full list of picks.
// Nodes are numbered like a heap: the root is 1, the children of i are 2i and 2i+1.
export function search(E,C,sims,rng,seed=1){const u=rng(seed),Q=new Float64Array(2<<D),N=new Uint16Array(2<<D),log=[];let best=-1e9,bestA=null;
  for(let s=0;s<sims;s++){let i=1,d=0;const path=[1];
    while(d<D){const l=2*i;d++;if(!N[l]||!N[l+1]){i=!N[l]?l:l+1;path.push(i);break}i=uct(Q[l],N[l],N[i],C)>=uct(Q[l+1],N[l+1],N[i],C)?l:l+1;path.push(i)}
    let e=i;const roll=[i];while(e<1<<D){e=2*e+(u()<.5?0:1);roll.push(e)} // default policy: coin flips to the end
    const R=E[e-(1<<D)];for(const p of path){Q[p]+=R;N[p]++}if(R>best){best=R;bestA=e}log.push({path,roll,R,best,end:e})}
  return{Q,N,log,best,bestEnd:bestA}}
