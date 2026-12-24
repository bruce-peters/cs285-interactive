// Finding the action with the highest Q. The action is a grasp point (x,z) on the table. Q stands in for a trained network.
const P=[[.95,.62,.45,.27],[.6,-1.1,-.5,.36],[.45,-.35,.75,.4],[.4,1.2,-.7,.32]];
export const Q=([x,z])=>{let q=0;for(const[h,a,b,s]of P)q=Math.max(q,h*Math.exp(-((x-a)**2+(z-b)**2)/(2*s*s)));return q};
export const BOX=[1.7,1.1],inBox=a=>[Math.max(-BOX[0],Math.min(BOX[0],a[0])),Math.max(-BOX[1],Math.min(BOX[1],a[1]))];
export const TOP=.95,keep=n=>Math.max(2,Math.round(n/10));
// how often a search ends on one of the lower peaks
export function wrong(n,iters,u,reps=300){let k=0;for(let i=0;i<reps;i++)k+=Q(cem(n,keep(n),iters,u).a)<.62;return k/reps}
export function grid(b){const o=[];for(let i=0;i<b;i++)for(let j=0;j<b;j++)o.push([(2*(i+.5)/b-1)*BOX[0],(2*(j+.5)/b-1)*BOX[1]]);return o}
export const bestOf=L=>L.reduce((b,a)=>Q(a)>Q(b)?a:b);
// Cross-entropy method: sample n, keep the best m, fit a Gaussian to those, repeat.
export function cem(n,m,iters,u){let mu=[0,0],sd=[.85,.6];const all=[];for(let k=0;k<iters;k++){const S=Array.from({length:n},()=>inBox([mu[0]+sd[0]*u.normal(),mu[1]+sd[1]*u.normal()]));all.push(S);const E=S.slice().sort((a,b)=>Q(b)-Q(a)).slice(0,m);mu=[0,1].map(i=>E.reduce((x,e)=>x+e[i],0)/m);sd=[0,1].map(i=>Math.sqrt(E.reduce((x,e)=>x+(e[i]-mu[i])**2,0)/m)+.02)}return{all,mu,a:bestOf(all.flat())}}
