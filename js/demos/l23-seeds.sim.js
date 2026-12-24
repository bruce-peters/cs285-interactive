// Lecture 23 clip 1. REINFORCE on a controller with two numbers, repeated with different luck.
// Task: move a peg over a hole. State x = how far off it is (cm). The camera reads y = x + OFF. Action u = k*y + b + noise, x' = x - gear*u.
// Reward -x'^2 per step. Best answer: b = -k*OFF, and a gain k near 1/gear.
export const OFF=2,H=8,SIG=.5,ITERS=60,LIM=12,OK=.5;
export const GEAR={A:1,B:.35};
export function train(o,u){const{lr,batch,base,task}=o,g=GEAR[task];let k=.2,b=0;const log=[score(k,b,g)];
  const n=batch,R=new Float64Array(n*H),Y=new Float64Array(n*H),E=new Float64Array(n*H),m=new Float64Array(H);
  for(let it=0;it<ITERS;it++){for(let i=0;i<n;i++){let x=-4+8*u();for(let t=0;t<H;t++){const y=x+OFF,e=u.normal(),a=k*y+b+SIG*e;x=Math.max(-LIM,Math.min(LIM,x-g*a));Y[i*H+t]=y;E[i*H+t]=e;R[i*H+t]=-x*x}for(let t=H-2;t>=0;t--)R[i*H+t]+=R[i*H+t+1]}
    for(let t=0;t<H;t++){m[t]=0;if(base)for(let i=0;i<n;i++)m[t]+=R[i*H+t]/n}
    let gk=0,gb=0;for(let i=0;i<n;i++)for(let t=0;t<H;t++){const w=(R[i*H+t]-m[t])*E[i*H+t]/SIG/(n*H);gk+=w*Y[i*H+t];gb+=w}
    k=Math.max(-20,Math.min(20,k+lr*gk));b=Math.max(-40,Math.min(40,b+lr*gb));log.push(score(k,b,g))}
  return{log,k,b}}
// Average distance from the hole at the end, without noise, over even starts.
export function score(k,b,g){let s=0;for(let i=0;i<9;i++){let x=-4+i;for(let t=0;t<H;t++)x=Math.max(-LIM,Math.min(LIM,x-g*(k*(x+OFF)+b)));s+=Math.abs(x)/9}return s}
export const seeds=(o,rng,n=20,from=0)=>Array.from({length:n},(_,i)=>train(o,rng(101+(i+from)*13)).log);
export const solved=L=>L.filter(l=>l.at(-1)<OK).length;
