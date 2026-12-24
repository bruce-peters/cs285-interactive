// Offline Q-learning over a few recorded runs on a table. Units: 1 = 18.5 cm. Every step costs its length.
// The learner may use any recorded move made within `d` of where it is. Getting to it costs the distance in between.
export const START=[-1.7,-.6],GOAL=[1.7,-.6],MUG=[0,-.6],RM=.24,CM=18.5;
const step=.07,resample=(P)=>{const o=[P[0]];let c=P[0];for(let i=1;i<P.length;i++){let b=P[i],d=Math.hypot(b[0]-c[0],b[1]-c[1]);while(d>=step){c=[c[0]+(b[0]-c[0])*step/d,c[1]+(b[1]-c[1])*step/d];o.push(c);d=Math.hypot(b[0]-c[0],b[1]-c[1])}}o.push(P.at(-1));return o};
// smooth curve through corner points (Catmull-Rom)
const curve=p=>{const o=[],q=[p[0],...p,p.at(-1)];for(let i=1;i<q.length-2;i++)for(let t=0;t<1;t+=.02){const f=k=>.5*(2*q[i][k]+(q[i+1][k]-q[i-1][k])*t+(2*q[i-1][k]-5*q[i][k]+4*q[i+1][k]-q[i+2][k])*t*t+(3*q[i][k]-q[i-1][k]-3*q[i+1][k]+q[i+2][k])*t*t*t);o.push([f(0),f(1)])}o.push(p.at(-1));return resample(o)};
// Two recorded runs. Each reaches the tray, and each wastes a lot of time in one half.
export const two=()=>[curve([START,[-1.1,-.6],[-.62,-.58],[-.34,-.4],[0,-.24],[.34,-.4],[.6,-.35],[.7,.2],[.35,.6],[.7,1],[1.2,.75],[.95,.3],[1.45,.05],GOAL]),
  curve([START,[-1.75,.1],[-1.25,.5],[-1.6,1],[-1,1.1],[-.75,.55],[-1.1,.1],[-.7,-.3],[-.34,-.38],[0,-.22],[.34,-.38],[.62,-.58],[1.1,-.6],GOAL])];
// n shaky but direct runs that all go around the mug on the same side.
export const shaky=(n,u)=>Array.from({length:n},()=>{const a=.17+.07*u(),f=5+3*u(),h=6.28*u(),m=[[...START],[-1.15,-.6],[-.66,-.58],[-.35,-.4],[0,-.23],[.35,-.4],[.66,-.58],[1.15,-.6],[...GOAL]],c=curve(m),N=c.length-1;return resample(c.map((p,i)=>{const t=i/N,q=c[Math.min(N,i+1)],b=c[Math.max(0,i-1)],l=Math.hypot(q[0]-b[0],q[1]-b[1])||1,w=a*Math.sin(f*2*Math.PI*t+h)*Math.min(1,6*t,6*(1-t),Math.max(.1,(Math.hypot(p[0]-MUG[0],p[1]-MUG[1])-.42)*1.6));return[p[0]-(q[1]-b[1])/l*w,p[1]+(q[0]-b[0])/l*w]}))});
export const len=P=>{let s=0;for(let i=1;i<P.length;i++)s+=Math.hypot(P[i][0]-P[i-1][0],P[i][1]-P[i-1][1]);return s};
// V(s) = max over the recorded moves within d of s: -(cost) + V(next). The costs are lengths, so Dijkstra from the tray solves it exactly.
export function solve(runs,d){const S=[],from=[],to=[];runs.forEach((r,k)=>r.forEach((p,i)=>{S.push(p);from.push(k);to.push(i<r.length-1?S.length:-1)}));const n=S.length,V=new Float64Array(n).fill(1e9),go=new Int32Array(n).fill(-1),done=new Uint8Array(n);
  S.forEach((p,i)=>{if(Math.hypot(p[0]-GOAL[0],p[1]-GOAL[1])<1e-6)V[i]=0});
  for(;;){let b=1e9,k=-1;for(let i=0;i<n;i++)if(!done[i]&&V[i]<b){b=V[i];k=i}if(k<0)break;done[k]=1;const[x,z]=S[k];for(let i=0;i<n;i++){if(done[i])continue;const e=Math.hypot(S[i][0]-x,S[i][1]-z);if((to[i]===k||e<=d+1e-9)&&e+b<V[i]-1e-12){V[i]=e+b;go[i]=k}}}
  const path=[START],by=[from[0]];let i=0;while(go[i]>=0){i=go[i];path.push(S[i]);by.push(from[i])}return{V:V[0],path,by}}
// Follow the path on the real table. The mug is not in the data, so the learner does not know about it.
export function drive(path){const P=[path[0]];for(let i=1;i<path.length;i++){const a=path[i-1],b=path[i],n=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])/.03));for(let k=1;k<=n;k++){const q=[a[0]+(b[0]-a[0])*k/n,a[1]+(b[1]-a[1])*k/n];P.push(q);if(Math.hypot(q[0]-MUG[0],q[1]-MUG[1])<RM)return{P,hit:true}}}return{P,hit:false}}
