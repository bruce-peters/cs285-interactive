// Lecture 19, 2026 recording. Imitation as a game between a policy and a discriminator, on 25 places along a table edge.
// irl:  D(a) = e^{r(a)} / (pi(a) + e^{r(a)}), and only r is learned (e^r already contains 1/Z). Guided cost learning, written as a GAN.
// gail: D(a) = sigmoid(c(a)), any function is allowed. The policy is paid log D(a).
export const N=25;const bump=(i,m,s)=>Math.exp(-.5*((i-m)/s)**2);
export const norm=v=>{const z=v.reduce((a,b)=>a+b,0);return v.map(x=>x/z)};
// Where the person puts the part: mostly around place 6, sometimes around place 18, nearly never elsewhere.
export const DEMO=norm(Array.from({length:N},(_,i)=>.72*bump(i,6,1.6)/1.6+.28*bump(i,18,1.3)/1.3+.0015));
export const D=(kind,x,pi)=>kind==='irl'?x.map((r,a)=>Math.exp(r)/(pi[a]+Math.exp(r))):x.map(c=>1/(1+Math.exp(-c)));
export const start=()=>({x:Array(N).fill(-Math.log(N)),pi:Array(N).fill(1/N),n:0});
export const startG=()=>({x:Array(N).fill(0),pi:Array(N).fill(1/N),n:0});
// One round. Discriminator: gradient ascent on sum_a demo*log D + pi*log(1-D). d/dx is demo*(1-D) - pi*D for both kinds.
// (Divided by demo+pi, so that rare places learn as fast as common ones.) Policy: a step towards the best answer to its pay.
export function round(kind,{x,pi,n},lrD=.5,lrP=.12){const d=D(kind,x,pi),y=x.map((v,a)=>v+lrD*4*(DEMO[a]*(1-d[a])-pi[a]*d[a])/(DEMO[a]+pi[a])),e=D(kind,y,pi);
  const pay=kind==='irl'?y.map((r,a)=>r-Math.log(pi[a])):e.map(v=>Math.log(v)-Math.log(1-v));const l=pi.map((p,a)=>Math.log(p)+lrP*pay[a]),m=Math.max(...l);return{x:y,pi:norm(l.map(v=>Math.exp(v-m))),n:n+1}}
export const kl=(p,q)=>p.reduce((s,v,i)=>s+(v>0?v*Math.log(v/q[i]):0),0);
// What the learned signal is worth later: the left part is blocked, and a new policy is trained on the frozen signal, reward + entropy.
export const BLOCK=13,open=a=>a>=BLOCK;
export const signal=(kind,s)=>kind==='irl'?s.x:D(kind,s.x,s.pi).map(v=>Math.log(v)-Math.log(1-v));
export const reuse=(kind,s)=>{const g=signal(kind,s);return norm(g.map((v,a)=>open(a)?Math.exp(v):0))};
export const WANT=norm(DEMO.map((p,a)=>open(a)?p:0));
export const good=pi=>pi.reduce((s,p,a)=>s+(Math.abs(a-18)<=2||Math.abs(a-6)<=3?p:0),0);
