// MAML against plain pretraining on goal reaching. A small network drives the gripper: position in, move out. It never sees the goal.
// Reward: minus the squared distance to the goal, summed over the reach. The motion model is x' = x + move, so we can compute the
// policy gradient exactly by going back through the reach. On a real arm it would have to be estimated from tries.
export const H=16,T=10,START=[0,.6],R=1.35,SP=.3;
export const P=2*H+H+H*2+2;const oB=2*H,oV=3*H,oC=5*H;
export const init=(u,s=1)=>Float64Array.from({length:P},(_,i)=>i<oB?1.2*u.normal():i<oV?.6*u.normal():i<oC?.25*s*u.normal():0);
export const goal=a=>[START[0]+R*Math.cos(a),START[1]-R*Math.sin(a)];
// Run one reach. Returns the path, and if g is given, the reward and its gradient with respect to the weights.
export function reach(p,g,grad=true){let x=START[0],z=START[1];const pts=[[x,z]],Hs=[];let J=0;
  for(let t=0;t<T;t++){const h=new Float64Array(H);let ax=p[oC],az=p[oC+1];for(let i=0;i<H;i++){h[i]=Math.tanh(p[2*i]*x+p[2*i+1]*(z+.05)+p[oB+i]);ax+=p[oV+2*i]*h[i];az+=p[oV+2*i+1]*h[i]}Hs.push(h);x+=SP*ax;z+=SP*az;pts.push([x,z]);if(g)J-=((x-g[0])**2+(z-g[1])**2)/T}
  if(!g||!grad)return{pts,J};const G=new Float64Array(P);let dx=0,dz=0;
  for(let t=T-1;t>=0;t--){dx-=2*(pts[t+1][0]-g[0])/T;dz-=2*(pts[t+1][1]-g[1])/T;const h=Hs[t],ax=SP*dx,az=SP*dz,X=pts[t][0],Z=pts[t][1]+.05;G[oC]+=ax;G[oC+1]+=az;let bx=0,bz=0;
    for(let i=0;i<H;i++){G[oV+2*i]+=ax*h[i];G[oV+2*i+1]+=az*h[i];const q=(ax*p[oV+2*i]+az*p[oV+2*i+1])*(1-h[i]*h[i]);G[2*i]+=q*X;G[2*i+1]+=q*Z;G[oB+i]+=q;bx+=q*p[2*i];bz+=q*p[2*i+1]}dx+=bx;dz+=bz}
  return{pts,J,G}}
export const add=(p,g,a)=>Float64Array.from(p,(v,i)=>v+a*g[i]);
// theta' = theta + alpha grad J(theta), n times
export function adapt(p,g,al,n){for(let k=0;k<n;k++)p=add(p,reach(p,g).G,al);return p}
// grad_theta of J(theta + alpha grad J(theta)) = (I + alpha H) grad J(theta'). The Hessian product comes from two gradient calls.
export function metaGrad(p,g,al,second=true){const q=add(p,reach(p,g).G,al),o=reach(q,g),v=o.G;if(!second)return{J:o.J,G:v};let n=0;for(const a of v)n+=a*a;n=Math.sqrt(n)||1;const e=1e-3/n,a=reach(add(p,v,e),g).G,b=reach(add(p,v,-e),g).G;return{J:o.J,G:Float64Array.from(v,(w,i)=>w+al*(a[i]-b[i])/(2*e))}}
// kind 'maml', 'fo' (first-order MAML) or 'pre' (gradient ascent on the average reward, no adaptation). Same goals in the same order, same number of updates, Adam.
export function trainer(kind,u,al=.1){let p=init(u);const m=new Float64Array(P),v=new Float64Array(P);let t=0;return{get p(){return p},step(){const G=new Float64Array(P);for(let k=0;k<8;k++){const g=goal(Math.PI*((k+u())/8)),r=kind==='pre'?reach(p,g):metaGrad(p,g,al,kind==='maml');for(let i=0;i<P;i++)G[i]+=r.G[i]/8}
    t++;const lr=.01*(t<600?1:.3);p=p.map((w,i)=>{m[i]=.9*m[i]+.1*G[i];v[i]=.999*v[i]+.001*G[i]*G[i];return w+lr*m[i]/(1-.9**t)/(Math.sqrt(v[i]/(1-.999**t))+1e-8)});return this}}}
export const miss=(p,g)=>{const e=reach(p,g,false).pts.at(-1);return Math.hypot(e[0]-g[0],e[1]-g[1])};
export const AN=Array.from({length:9},(_,i)=>Math.PI*(.06+.88*i/8));
export const avg=(p,al,n)=>AN.reduce((s,a)=>s+miss(adapt(p,goal(a),al,n),goal(a)),0)/AN.length;
// The same gradient estimated from n noisy tries (REINFORCE with reward to go and an average baseline per time step), as on a real arm.
export const SIG=.35;
export function sampled(p,g,n,u){const runs=[],b=new Float64Array(T);for(let r=0;r<n;r++){let x=START[0],z=START[1];const S=[];for(let t=0;t<T;t++){const h=new Float64Array(H);let ax=p[oC],az=p[oC+1];for(let i=0;i<H;i++){h[i]=Math.tanh(p[2*i]*x+p[2*i+1]*(z+.05)+p[oB+i]);ax+=p[oV+2*i]*h[i];az+=p[oV+2*i+1]*h[i]}
      const ex=SIG*u.normal(),ez=SIG*u.normal(),s={x,z:z+.05,h,ex,ez};x+=SP*(ax+ex);z+=SP*(az+ez);s.r=-((x-g[0])**2+(z-g[1])**2)/T;S.push(s)}
    let G=0;for(let t=T-1;t>=0;t--){G+=S[t].r;S[t].G=G;b[t]+=G/n}runs.push(S)}
  const o=new Float64Array(P);for(const S of runs)for(let t=0;t<T;t++){const s=S[t],w=(s.G-b[t])/(SIG*SIG*Math.max(1,n-1)),ax=w*s.ex,az=w*s.ez;o[oC]+=ax;o[oC+1]+=az;for(let i=0;i<H;i++){o[oV+2*i]+=ax*s.h[i];o[oV+2*i+1]+=az*s.h[i];const q=(ax*p[oV+2*i]+az*p[oV+2*i+1])*(1-s.h[i]*s.h[i]);o[2*i]+=q*s.x;o[2*i+1]+=q*s.z;o[oB+i]+=q}}return o}
