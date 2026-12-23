// A reach at 50 Hz past a mug to a box that gets nudged on the way. The policy plans 50 steps and runs only the first K.
// When the arm is level with the mug, "in front" and "behind" are equally good, so each new plan picks a side at random.
// Once the arm leans to one side, plans on that side become more likely, as they would for a policy that sees the arm.
export const HZ=50,V=1.62/HZ,R=.32,GO=.62,START=[-1.75,0],TX=1.7;
export function reach(K,u,{nudge=true}={}){
  let[x,z]=START,box=-.15+.3*u(),side=0,flips=0,calls=0,hit=false;const when=Math.floor((.4+.5*u())*112),ph=Math.floor(u()*K),by=(u()<.5?-1:1)*(.45+.2*u()),P=[[x,z]],sides=[];let moved=null,plan=null;
  for(let t=0;t<260;t++){if(nudge&&t===when){box+=by;moved=t}
    if(!t||(t+ph)%K===0){calls++;let s=side;if(x<-.12){s=u()<1/(1+Math.exp(-z/.2))?1:-1;if(side&&s!==side)flips++;side=s}plan={s,box}}
    const w=x<-.02?[0,plan.s*GO]:[TX,plan.box],d=Math.hypot(w[0]-x,w[1]-z);if(x>=-.02&&d<V){x=w[0];z=w[1];P.push([x,z]);sides.push(side);break}
    x+=(w[0]-x)/d*V;z+=(w[1]-z)/d*V;P.push([x,z]);sides.push(side);if(x*x+z*z<R*R){hit=true;break}}
  return{P,box0:nudge?box-(moved!=null?by:0):box,box,when,moved,flips,calls,hit,miss:hit?null:Math.abs(z-box)}}
export function rates(K,rng,n=600){const u=rng(17);let h=0,m=0,f=0;for(let i=0;i<n;i++){const r=reach(K,u);h+=r.hit;m+=!r.hit&&r.miss>.12;f+=r.flips}return{hit:h/n,miss:m/n,flips:f/n}}
