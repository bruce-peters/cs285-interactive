// Lecture 19 clip 4. Policy gradient on a bandit with 9 ways to turn the gripper. Sample-based REINFORCE with an entropy bonus:
// each step takes B grasps, weight = r - alpha*log pi(a) - (batch average of the same), logits += lr * average(weight * grad log pi).
export const P=[.4,.7,.5,.3,.25,.3,.4,.95,.4],N=9,B=6,STEPS=400,BEST=7,DECENT=1;
export const probs=t=>{const m=Math.max(...t),e=t.map(v=>Math.exp(v-m)),z=e.reduce((a,b)=>a+b,0);return e.map(v=>v/z)};
export const H=p=>-p.reduce((s,v)=>s+(v>1e-12?v*Math.log(v):0),0),succ=p=>p.reduce((s,v,i)=>s+v*P[i],0);
// The start leans to grasp 1: it was learned on another part. pi(1) is about 0.4, pi(best) about 0.05.
export const START=[1.5,3,2,.4,.4,.4,.4,.4,.4];
export function train(al0,lr,u,keep=true,fade=false){let t=[...START];const log=keep?[probs(t)]:null,a=new Int8Array(B),w=new Float64Array(B);
  for(let k=0;k<STEPS;k++){const al=fade?al0*(1-k/STEPS):al0,p=probs(t);let m=0;for(let i=0;i<B;i++){let v=u(),j=0;while(j<N-1&&(v-=p[j])>0)j++;a[i]=j;w[i]=+(u()<P[j])-al*Math.log(p[j]);m+=w[i]/B}
    const g=new Float64Array(N);for(let i=0;i<B;i++){const c=(w[i]-m)/B;for(let j=0;j<N;j++)g[j]-=c*p[j];g[a[i]]+=c}for(let j=0;j<N;j++)t[j]+=lr*g[j];if(keep)log.push(probs(t))}
  return keep?log:probs(t)}
// One run with its own luck: did it end with the best grasp as its favourite, and how often does it succeed?
export function run(i,al,lr,rng,fade){const p=train(al,lr,rng(1000+i*17),false,fade);return{best:p.indexOf(Math.max(...p))===BEST,s:succ(p)}}
export function many(al,lr,rng,n=40,fade=false){let best=0,s=0;for(let i=0;i<n;i++){const r=run(i,al,lr,rng,fade);best+=r.best;s+=r.s}return{best,mean:s/n}}
// The policy with the highest reward + alpha*entropy, for reference.
export const ideal=al=>al<1e-9?P.map((_,i)=>+(i===BEST)):probs(P.map(v=>v/al));
