// N rows. Every step moves one row forward, and left or right by one. Only "right" at every step reaches the far corner, which pays 1.
// rule 'eps': one Q-table, epsilon-greedy, ties at random. 'boot': K Q-tables (heads) that start at different random values, each trained on
// its own random half of the data. One head is drawn per episode and followed greedily. 'swap': the same heads, but a new one is drawn every step.
// A head starts as the output of a small random network over (row, column), so neighbouring cells get similar values. That is what makes it consistent.
const start=(N,u)=>{const H=12,a=Array.from({length:H},()=>[u.normal()*WIG,u.normal()*WIG,u.normal()]),b=[0,1].map(()=>a.map(()=>u.normal()/Math.sqrt(H))),q=new Float64Array(N*N*2);
  for(let r=0;r<N;r++)for(let c=0;c<N;c++)for(let k=0;k<2;k++)q[(r*N+c)*2+k]=a.reduce((s,w,i)=>s+b[k][i]*Math.tanh(w[0]*(2*r/(N-1)-1)+w[1]*(2*c/(N-1)-1)+w[2]),0);return q};
const WIG=1.2;
export function sea({N=8,K=10,rule='boot',eps=.1,mask=.5},u){const S=N*N*2,k=rule==='eps'?1:K,Q=Array.from({length:k},()=>rule==='eps'?new Float64Array(S):start(N,u)),D=Array.from({length:k},()=>[]),visits=new Uint32Array(N*N);
  const at=(r,c,a)=>(r*N+c)*2+a,go=(c,a)=>a?Math.min(N-1,c+1):Math.max(0,c-1);
  const learn=(q,[r,c,a])=>{const n=go(c,a),end=r===N-2,y=end?(n===N-1?1:0):Math.max(q[at(r+1,n,0)],q[at(r+1,n,1)]);q[at(r,c,a)]+=.5*(y-q[at(r,c,a)])};
  const E={episodes:0,first:0,hits:0,visits,Q,N,K:k,head:0,
    greedy(q,r,c){const l=q[at(r,c,0)],g=q[at(r,c,1)];return Math.abs(l-g)<1e-12?+(u()<.5):+(g>l)},
    episode(){let c=0;const path=[0],acts=[];E.episodes++;E.head=Math.floor(u()*k);let h=E.head;visits[0]++;
      for(let r=0;r<N-1;r++){if(rule==='swap')h=Math.floor(u()*k);const a=rule==='eps'&&u()<eps?+(u()<.5):E.greedy(Q[h],r,c),t=[r,c,a];for(let i=0;i<k;i++)if(rule==='eps'||u()<mask){D[i].push(t)}c=go(c,a);acts.push(a);path.push(c);visits[(r+1)*N+c]++}
      for(let i=0;i<k;i++)if(D[i].length){for(let j=0;j<6*N;j++)learn(Q[i],D[i][Math.floor(u()*D[i].length)])}
      const win=c===N-1;if(win){E.hits++;E.first||=E.episodes}return{path,acts,win,head:E.head}}};return E}
// Median episodes until the far corner is reached for the first time, over several seeds
export function first(opt,seeds,cap,rng){const F=[];for(let i=0;i<seeds;i++){const e=sea(opt,rng(500+i));while(!e.first&&e.episodes<cap)e.episode();F.push(e.first||cap)}F.sort((a,b)=>a-b);return{mid:F[seeds>>1],miss:F.filter(f=>f>=cap).length,F}}
