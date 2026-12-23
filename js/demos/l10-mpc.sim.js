// Model-predictive control of the gripper over the table with iLQR. State [px,pz,vx,vz] in scene units (1 = 18.5 cm), action = acceleration.
// Every control step: observe, improve the last plan with a few iLQR iterations, run the first action, drop the rest.
import {ilqrStep,rollout,total} from './l10-math.sim.js';
export const DT=.05,R=.02,WV=.1,WO=60,SAFE=.45,BOX=[1.75,1.1];
export function problem(goal,obs,T){const F=[[1,0,DT,0,DT*DT/2,0],[0,1,0,DT,0,DT*DT/2],[0,0,1,0,DT,0],[0,0,0,1,0,DT]];
  // distance cost is the "smooth abs" used in the 2012 paper: quadratic near the goal, straight further out
  const A=.3,c=(x,u)=>{const dx=x[0]-goal[0],dz=x[1]-goal[1];let s=Math.sqrt(dx*dx+dz*dz+A*A)-A+.5*WV*(x[2]**2+x[3]**2)+.5*R*(u[0]**2+u[1]**2);
    for(const o of obs){const d=Math.hypot(x[0]-o[0],x[1]-o[1]),g=o[2]-d;if(g>0)s+=5*WO*g*g}return s};
  return{n:4,m:2,T,f:(x,u)=>F.map(r=>r[0]*x[0]+r[1]*x[1]+r[2]*x[2]+r[3]*x[3]+r[4]*u[0]+r[5]*u[1]),F:()=>F,cost:c,
    grad(x,u){const dx=x[0]-goal[0],dz=x[1]-goal[1],q=Math.sqrt(dx*dx+dz*dz+A*A),g=[dx/q,dz/q,WV*x[2],WV*x[3],R*u[0],R*u[1]],C=Array.from({length:6},()=>Array(6).fill(0));
      C[0][0]=(q*q-dx*dx)/q**3;C[1][1]=(q*q-dz*dz)/q**3;C[0][1]=C[1][0]=-dx*dz/q**3;C[2][2]=C[3][3]=WV;C[4][4]=C[5][5]=R;
      for(const o of obs){const ex=x[0]-o[0],ez=x[1]-o[1],d=Math.hypot(ex,ez)||1e-6,h=o[2]-d;if(h>0){const w=WO*10,nx=ex/d,nz=ez/d;g[0]-=w*h*nx;g[1]-=w*h*nz;C[0][0]+=w*nx*nx;C[1][1]+=w*nz*nz;C[0][1]+=w*nx*nz;C[1][0]+=w*nx*nz}} // Gauss-Newton part of the curvature
      return{c:g,C}}}}
export const fresh=T=>Array.from({length:T},()=>[0,0]);
// Shift last step's plan by one and pad it. This is the warm start.
export const shift=U=>[...U.slice(1),[0,0]];
export function plan(P,x,U,iters){let X=rollout(P,x,U),J=total(P,X,U),a=1;for(let i=0;i<iters&&a>0;i++){const s=ilqrStep(P,X,U,{tries:8});X=s.X;U=s.U;J=s.J;a=s.a}return{X,U,J}}
// The real arm answers a command more weakly than the model says: gain < 1 means it is heavier than the model.
export const MUGS=[[-.5,.1],[.55,-.2]],A=[-1.5,-.3],B=[1.5,.2],HIT=.32;
// Touching a mug stops the motion into it, so the hand slides around instead of passing through.
export function bump(x){for(const m of MUGS){const ex=x[0]-m[0],ez=x[1]-m[1],d=Math.hypot(ex,ez);if(d<HIT){const nx=ex/d,nz=ez/d,v=Math.min(0,x[2]*nx+x[3]*nz);return{x:[m[0]+nx*HIT,m[1]+nz*HIT,x[2]-v*nx,x[3]-v*nz],hit:true}}}return{x,hit:false}}
export const real=(P,x,u,gain=1)=>bump(P.f(x,[u[0]*gain,u[1]*gain]));
export const obstacles=MUGS.map(m=>[...m,SAFE]);
// One trip from A to B. mode 'mpc' replans every step, 'open' sends one plan. Returns the time to get within 2 cm and stay there (Infinity if it never does).
export function trip({T,iters=1,gain=1,open=false,steps=200,kick=null,from=A,to=B}){const P=problem(to,obstacles,T);let x=[...from,0,0],U=fresh(T);const X=[x];let hit=false;
  if(open)U=plan(P,x,U,60).U;for(let k=0;k<steps;k++){if(!open)U=plan(P,x,U,iters).U;if(kick&&k===kick[0])x=[x[0],x[1],x[2]+kick[1],x[3]+kick[2]];const r=real(P,x,open?U[k]??[0,0]:U[0],gain);x=r.x;hit||=r.hit;if(!open)U=shift(U);X.push(x);if(open&&k>=T-1)break}
  const d=X.map(q=>Math.hypot(q[0]-to[0],q[1]-to[1]));let i=d.length;while(i>0&&d[i-1]<.11)i--;return{X,hit,end:d.at(-1),time:i<d.length?i*DT:Infinity,clear:Math.min(...X.flatMap(q=>MUGS.map(o=>Math.hypot(q[0]-o[0],q[1]-o[1]))))-HIT}}
