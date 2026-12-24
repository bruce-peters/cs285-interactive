// Model-based RL versions 0.5, 1.0 and 1.5. A soft arm slides a block over the table. A belt in the middle drags it toward the front.
// State [x,z] in scene units (1 = 18.5 cm), action = commanded move. The model is linear in the action plus 60 smooth bumps over the table.
import {ridge,dot} from './l11-math.sim.js';
export const CM=18.5,START=[-1.55,.35],GOAL=[1.5,.1],T=14,MAX=.3,BELT=[-.1,.9],NOISE=.004;
export const belt=x=>1/(1+((x-(BELT[0]+BELT[1])/2)/((BELT[1]-BELT[0])/2))**8); // 1 on the belt, 0 next to it
export const real=(s,a,v)=>[s[0]+a[0],s[1]+a[1]+v*belt(s[0]+a[0]/2)]; // v = drag per move at full belt speed
const PX=[...Array(12)].map((_,i)=>-1.9+i*3.8/11),PZ=[-1.2,-.6,0,.6,1.2],R=.42;
export function phi(s,a){const f=new Float64Array(3+PX.length*PZ.length);f[0]=1;f[1]=a[0]*5;f[2]=a[1]*5;let k=3;for(const x of PX)for(const z of PZ)f[k++]=Math.exp(-((s[0]+a[0]/2-x)**2+(s[1]+a[1]/2-z)**2)/(2*R*R));return f}
export const REG=(()=>{const r=new Float64Array(3+PX.length*PZ.length).fill(.02);r[0]=r[1]=r[2]=1e-4;return r})();
export const fit=D=>{const{W}=ridge(D.map(d=>phi(d[0],d[1])),D.map(d=>[d[2][0]-d[0][0],d[2][1]-d[0][1]]),REG);return(s,a)=>{const p=phi(s,a);return[s[0]+dot(W[0],p),s[1]+dot(W[1],p)]}};
const clip=a=>{const n=Math.hypot(...a);return n>MAX?[a[0]*MAX/n,a[1]*MAX/n]:a};
// Random moves that stay left of the line `reach`.
export function collect(n,reach,v,u){const D=[];let s=[-1.5,.2],h=0;for(let i=0;i<n;i++){let a,q;for(let k=0;k<40;k++){h=2*Math.PI*u();const r=.08+.2*u();a=[r*Math.cos(h),r*Math.sin(h)];q=real(s,a,v);if(q[0]<reach&&q[0]>-1.85&&Math.abs(q[1])<1.1)break}q=[q[0]+NOISE*u.normal(),q[1]+NOISE*u.normal()];D.push([s,a,q]);s=q;if(i%20===19)s=[-1.8+(reach+1.75)*u(),-1+2*u()]}return D}
// Plan: equal moves, corrected until the MODEL says that the last state is the goal. Returns actions and the predicted states.
export function plan(f,s0,goal,n){let c=[goal[0]-s0[0],goal[1]-s0[1]],P;for(let it=0;it<25;it++){const a=clip([c[0]/n,c[1]/n]);let s=s0;P=[s0];for(let t=0;t<n;t++){s=f(s,a);P.push(s)}const e=[goal[0]-s[0],goal[1]-s[1]];c=[c[0]+.8*e[0],c[1]+.8*e[1]];if(Math.hypot(...e)<1e-4)break}const a=clip([c[0]/n,c[1]/n]);return{A:Array.from({length:n},()=>a),P}}
// Run in the real world. mpc: plan again before every move. Returns the real states, the transitions and every plan made.
export function run(f,v,{mpc=false,goal=GOAL,u=null}={}){let s=START;const X=[s],D=[],plans=[];let pl=plan(f,s,goal,T);plans.push(pl.P);for(let t=0;t<T;t++){if(mpc&&t){pl=plan(f,s,goal,T-t);plans.push(pl.P)}const a=mpc?pl.A[0]:pl.A[t];let q=real(s,a,v);if(u)q=[q[0]+NOISE*u.normal(),q[1]+NOISE*u.normal()];D.push([s,a,q]);s=q;X.push(s)}return{X,D,plans,miss:Math.hypot(s[0]-goal[0],s[1]-goal[1])*CM}}
// root mean square one-step error of the model on a list of transitions, in cm
export const err=(f,D)=>Math.sqrt(D.reduce((a,[s,u,q])=>{const p=f(s,u);return a+(p[0]-q[0])**2+(p[1]-q[1])**2},0)/D.length)*CM;
