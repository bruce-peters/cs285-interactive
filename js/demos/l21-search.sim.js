// Lecture 21 clip 1. A peg is hidden under beans in a tray with 7 spots. The finger starts in the middle, moves one spot left or right per step and pokes.
// It feels the peg with chance `feel` if it pokes the right spot, and never feels it elsewhere. The peg is in one of the 6 other spots, all equally likely.
export const N=7,START=3,T=12,PEGS=[0,1,2,4,5,6];
export const move=(x,d)=>Math.max(0,Math.min(N-1,x+d));
export const prior=()=>Array.from({length:N},(_,i)=>i===START?0:1/6);
// Bayes: what a poke at spot x with nothing felt says about the peg
export function update(b,x,feel,felt=false){const w=b.map((p,i)=>p*(felt?(i===x?feel:0):(i===x?1-feel:1))),s=w.reduce((a,c)=>a+c,0);return s>0?w.map(v=>v/s):w}
// No memory: right with chance p, every step, whatever happened before. Exact chance of having found it after 1..T steps.
export function blind(p,feel,t=T){const out=new Float64Array(t+1);for(const peg of PEGS){let at=new Float64Array(N);at[START]=1;for(let k=1;k<=t;k++){const nx=new Float64Array(N);for(let i=0;i<N;i++){nx[move(i,1)]+=p*at[i];nx[move(i,-1)]+=(1-p)*at[i]}out[k]+=nx[peg]*feel/6;nx[peg]*=1-feel;at=nx}}for(let k=1;k<=t;k++)out[k]+=out[k-1];return out}
// With memory: keep a belief and plan the next H pokes that find the peg soonest. As long as nothing is felt there is one path, so the result is exact.
export function plan(b,x,feel,H){let best=[-1,1];const go=(b,x,h,g,first)=>{if(h===0){if(g>best[0]+1e-12)best=[g,first];return}for(const d of[-1,1]){const y=move(x,d),hit=b[y]*feel,c=b.slice();c[y]-=hit;go(c,y,h-1,g+hit*(1+.02*h),first||d)}};go(b,x,H,0,0);return best[1]}
export function path(feel,t=T){let b=prior(),x=START;const xs=[x],bs=[b],f=[0];for(let k=0;k<t;k++){const d=plan(b,x,feel,Math.min(9,t-k));x=move(x,d);f.push(f[k]+(1-f[k])*b[x]*feel);b=update(b,x,feel);xs.push(x);bs.push(b)}return{xs,bs,f}}
export const bestP=(feel,t=T)=>{let m=[-1,0];for(let i=0;i<=100;i++){const v=blind(i/100,feel,t)[t];if(v>m[0]+1e-9)m=[v,i/100]}return m};
