// Guest talk 4. Learn what a person wants from "A or B?" questions, and choose the questions well.
// The arm carries a cup past a laptop. A path has two features, each from -1 to 1: how far it stays from the laptop, and how high it goes.
// The person's reward is w . features. w is a direction on a circle, and the robot has to find it.
export const NW=72,KA=4,G=7; // guesses for w, how sharply people answer, paths per side (7 x 7 paths)
export const dir=i=>{const t=(i+.5)/NW*2*Math.PI;return[Math.cos(t),Math.sin(t)]},GUESS=Array.from({length:NW},(_,i)=>dir(i));
export const PATHS=Array.from({length:G*G},(_,i)=>[-1+2*(i%G)/(G-1),-1+2*Math.floor(i/G)/(G-1)]);
export const PAIRS=[];for(let a=0;a<PATHS.length;a++)for(let b=a+1;b<PATHS.length;b++)PAIRS.push([a,b]);
export const dot=(a,b)=>a[0]*b[0]+a[1]*b[1],sig=x=>1/(1+Math.exp(-x));
// chance that a person with weights w picks path a over path b
export const like=(w,a,b)=>sig(KA*(dot(w,PATHS[a])-dot(w,PATHS[b])));
export const H2=p=>p<=1e-12||p>=1-1e-12?0:-(p*Math.log2(p)+(1-p)*Math.log2(1-p));
const T=PAIRS.map(([a,b])=>Float64Array.from(GUESS,w=>like(w,a,b))),E=T.map(r=>r.map(H2));
export const flat=()=>Array(NW).fill(1/NW);
export const bayes=(B,[a,b],yes)=>{const q=B.map((p,i)=>{const l=like(GUESS[i],a,b);return p*(yes?l:1-l)}),z=q.reduce((s,v)=>s+v,0);return q.map(v=>v/z)};
// For question k: chance of the answer "A", how unsure the robot is about the answer, how unsure the person would be, information gain, and volume removal.
export function score(B,k){let p=0,h=0;const l=T[k],e=E[k];for(let i=0;i<NW;i++){p+=B[i]*l[i];h+=B[i]*e[i]}return{p,robot:H2(p),human:h,info:H2(p)-h,volume:1-p*p-(1-p)*(1-p)}}
// how: 'info', 'volume' or 'random'. Ties are broken by u.
export function choose(B,how,u,used=new Set()){if(how==='random'){let k;do k=Math.floor(u()*PAIRS.length);while(used.has(k));return k}let m=-1,L=[];for(let k=0;k<PAIRS.length;k++){if(used.has(k))continue;const v=score(B,k)[how];if(v>m+1e-9){m=v;L=[k]}else if(v>m-1e-9)L.push(k)}return L[Math.floor(u()*L.length)]}
export const guess=B=>{const s=[0,0];B.forEach((p,i)=>{s[0]+=p*GUESS[i][0];s[1]+=p*GUESS[i][1]});return Math.atan2(s[1],s[0])};
export const off=(B,w)=>{const d=Math.abs(guess(B)-Math.atan2(w[1],w[0]))%(2*Math.PI);return Math.min(d,2*Math.PI-d)*180/Math.PI};
export const bits=B=>B.reduce((s,p)=>s-(p>0?p*Math.log2(p):0),0);
// a whole interview with a simulated person
export function interview(how,n,w,u){let B=flat();const used=new Set(),out=[];for(let i=0;i<n;i++){const k=choose(B,how,u,used);used.add(k);const l=like(w,...PAIRS[k]);out.push({k,sure:Math.max(l,1-l)});B=bayes(B,PAIRS[k],u()<l);Object.assign(out.at(-1),{off:off(B,w),bits:bits(B)})}return{B,out}}
