// One slide of a part along the table to a stop: a simulator with a payload mass m, and policy search inside it.
// The policy sees position and speed and commands a force: F = kp (goal - x) - kd v, limited to 20 N.
// Score: how close to the goal on average (1 = there all the time), minus 0.1 per metre of extra travel, so shaking costs something.
// The command reaches the motors 60 ms late. All in metres, kilograms, seconds.
export const D=.5,DT=.02,T=100,FMAX=20,WALL=.05,B=2;       // 50 cm to go, 2 s, a wall 5 cm behind the goal, friction 2 N s/m
export function slide([kp,kd],m,u=null){let x=0,v=0,R=0,W=0,hit=-1,F1=0,F2=0,F3=0;const X=[0],A=[],Fs=[];
  for(let t=0;t<T;t++){const F=F1,h=DT/4,v0=v;F1=F2;F2=F3;for(let i=0;i<4&&hit<0;i++){v+=(F-B*v)/m*h;x+=v*h;W+=Math.abs(v)*h;if(x>D+WALL)hit=t}
    X.push(x);if(hit>=0)break;if(u){A.push((v-v0)/DT+.4*u.normal());Fs.push(F-B*(v+v0)/2)}
    R+=1-Math.min(1,Math.abs(D-x)/D);F3=Math.max(-FMAX,Math.min(FMAX,kp*(D-x)-kd*v))}
  return{X,R:Math.max(0,R/T-0.1*Math.max(0,W-D-WALL)),W,hit,A,Fs}}
const score=(kp,kd,m)=>{let x=0,v=0,R=0,W=0,F1=0,F2=0,F3=0;const h=DT/4,f=h/m;for(let t=0;t<T;t++){const F=F1;F1=F2;F2=F3;for(let i=0;i<4;i++){v+=(F-B*v)*f;x+=v*h;W+=(v<0?-v:v)*h}if(x>D+WALL)return R/T;R+=1-Math.min(1,Math.abs(D-x)/D);F3=kp*(D-x)-kd*v;F3=F3>FMAX?FMAX:F3<-FMAX?-FMAX:F3}return Math.max(0,R/T-0.1*Math.max(0,W-D-WALL))};
export const masses=(lo,hi,n=7)=>hi-lo<.01?[lo]:Array.from({length:n},(_,i)=>lo+(hi-lo)*i/(n-1));
// Cross-entropy method over (log kp, log kd): sample policies, keep the 8 with the best average reward over the masses, refit, repeat.
export function train(lo,hi,u,{iters=9,n=44,keep=8}={}){const M=masses(lo,hi);let mu=[4.4,2.4],sd=[.9,.9],top=[-1];
  for(let i=0;i<iters;i++){const S=[];for(let k=0;k<n;k++){const q=mu.map((m,j)=>m+sd[j]*u.normal()),a=Math.exp(q[0]),b=Math.exp(q[1]);let s=0;for(const m of M)s+=score(a,b,m);S.push([s/M.length,q])}
    S.sort((a,b)=>b[0]-a[0]);if(S[0][0]>top[0])top=S[0];const E=S.slice(0,keep).map(s=>s[1]);mu=mu.map((_,j)=>E.reduce((s,e)=>s+e[j],0)/keep);sd=mu.map((m,j)=>Math.sqrt(E.reduce((s,e)=>s+(e[j]-m)**2,0)/keep)+.02)}
  return top[1].map(Math.exp)}
export const curve=(k,M)=>M.map(m=>[m,score(...k,m)]);
// Least squares fit of m in F = m a, from the noisy accelerations of one real run.
export function weigh(run){let a=0,b=0;run.A.forEach((q,i)=>{a+=run.Fs[i]*q;b+=q*q});return a/b}
// Average score (0 to 1) of one policy over a list of masses
export const mean=(k,M)=>{let s=0;for(const m of M)s+=slide(k,m).R;return s/M.length};
