// Clip 6: hold the gripper on a line. State s = offset, s' = s + a + a small push, a ~ N(k s, sigma^2), push ~ N(0, PUSH^2),
// reward -s^2 - a^2. theta = (k, sigma). Everything is the exact long-run average per step, so no sampling noise is involved.
export const PUSH=.05,PLAIN=.02,KL=.01;
export const spread=(k,s)=>(s*s+PUSH*PUSH)/(1-(1+k)**2);       // E[s^2]
export const J=(k,s)=>-(1+k*k)*spread(k,s)-s*s;
export const BESTK=(1-Math.sqrt(5))/2,LIM={k:[-1.85,-.15],s:[.02,.6]};
export function grad(k,s){const q=1/(1-(1+k)**2),v=s*s+PUSH*PUSH;return[-v*(2*k*q+(1+k*k)*2*(1+k)*q*q),-2*s*((1+k*k)*q+1)]}
export const fisher=(k,s)=>[spread(k,s)/(s*s),2/(s*s)];         // diagonal: E[(d log pi/dk)^2], E[(d log pi/dsigma)^2]
export const kl=(k,s,k2,s2)=>Math.log(s/s2)+(s2*s2+(k2-k)**2*spread(k,s))/(2*s*s)-.5; // KL(new || old), averaged over the old states
// The direction of one step. plain: |d theta| = size. natural: 1/2 d^T F d = size.
export function move(k,s,natural,size){const g=grad(k,s),F=fisher(k,s);
  if(natural){const n=[g[0]/F[0],g[1]/F[1]],q=Math.sqrt(2*size/(g[0]*n[0]+g[1]*n[1]||1e-30));return n.map(v=>v*q)}
  const L=Math.hypot(...g)||1e-30;return g.map(v=>v/L*size)}
export function step(k,s,natural,size){const d=move(k,s,natural,size),c=(v,[a,b])=>Math.max(a,Math.min(b,v));return[c(k+d[0],LIM.k),c(s+d[1],LIM.s)]}
export function climb(k,s,natural,size,n){const P=[[k,s]];for(let i=0;i<n;i++)P.push(step(...P.at(-1),natural,size));return P}
