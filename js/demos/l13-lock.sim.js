// A sequence of n buttons, A choices each, one right choice per step. A wrong press ends the try and pays nothing.
// Tabular Q-learning with epsilon-greedy (ties broken at random). pay: 'end' pays 1 for the whole sequence, 'each' pays 1/n per right press.
export const EPS=.1;
export function lock(n,A,u){const key=Array.from({length:n},()=>Math.floor(u()*A)),Q=key.map(()=>new Float64Array(A)),N=key.map(()=>new Uint32Array(A));
  const best=i=>{let m=-1,c=0,b=0;for(let a=0;a<A;a++){if(Q[i][a]>m+1e-12){m=Q[i][a];c=1;b=a}else if(Math.abs(Q[i][a]-m)<=1e-12&&u()<1/++c)b=a}return b};
  const L={n,A,key,Q,N,tries:0,first:0,solved:0,
    // greedy picks, and whether they are all right with no ties
    knows(){let k=0;while(k<n&&Q[k][key[k]]>0&&Q[k].every((q,a)=>a===key[k]||q<Q[k][key[k]]-1e-12))k++;return k},
    try(pay){L.tries++;const path=[];let win=false;for(let i=0;i<n;i++){const a=u()<EPS?Math.floor(u()*A):best(i),ok=a===key[i],last=i===n-1;N[i][a]++;path.push(a);
        const r=ok?(pay==='each'?1/n:last?1:0):0,next=ok&&!last?Math.max(...Q[i+1]):0;Q[i][a]+=.5*(r+next-Q[i][a]);if(!ok)break;if(last)win=true}
      if(win&&!L.first)L.first=L.tries;if(!L.solved&&L.knows()===n)L.solved=L.tries;return{path,win}}};return L}
// Average over seeds: tries until the first opening, and until the greedy policy opens it every time.
export function measure(n,A,pay,rng,seeds=200,cap=2e5){let f=0,s=0;for(let k=0;k<seeds;k++){const L=lock(n,A,rng(1000+k));while(!L.solved&&L.tries<cap)L.try(pay);f+=L.first||cap;s+=L.solved||cap}return{first:f/seeds,solved:s/seeds}}
