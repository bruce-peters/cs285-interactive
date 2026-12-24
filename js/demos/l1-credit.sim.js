// T choices, then one result at the end. Only the choice at step k matters. Who gets the credit?
export function runs(n,T,k,luck,u){const D=[];for(let i=0;i<n;i++){const a=Array.from({length:T},()=>u()<.5?1:0);D.push({a,r:(u()<luck?u()<.5:a[k]===1)?1:0})}return D}
// credit at step t = average result when a_t was A, minus average result when it was B
export function credit(D,T,upto=D.length){return Array.from({length:T},(_,t)=>{let s1=0,n1=0,s0=0,n0=0;for(let i=0;i<upto;i++){const d=D[i];if(d.a[t]){s1+=d.r;n1++}else{s0+=d.r;n0++}}return n1&&n0?s1/n1-s0/n0:0})}
export const top=c=>c.reduce((b,v,i)=>v>c[b]?i:b,0);
export const GRID=[2,5,10,15,20,30,45,60,80,100,130,160,200];
// How often the biggest credit lands on the step that really matters, for each number of runs in GRID.
export function right(T,k,luck,u,reps=150){const y=GRID.map(()=>0);for(let r=0;r<reps;r++){const D=runs(200,T,k,luck,u);GRID.forEach((n,j)=>{if(top(credit(D,T,n))===k)y[j]+=1/reps})}return y}
