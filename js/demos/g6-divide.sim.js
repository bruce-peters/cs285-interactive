// Guest talk 6. How far is the goal? One logged path of 64 steps. V(i,j) = gamma^(steps from i to j) for all pairs i < j on the path.
// A round recomputes every V(i,j) once from the values of the round before. sigma: size of the random error in every value that is stored.
export const T=64,GAM=.97,id=(i,j)=>i*(T+1)+j;
const clip=v=>Math.max(1e-4,Math.min(1,v));
// how: a number n = n-step backup, V(i,j) = gamma^n V(i+n,j). 'mid' = V(i,m) V(m,j) with m in the middle. 'max' = the best split point of all.
export function round(V,how,sigma,u){const W=new Float64Array((T+1)**2);for(let i=0;i<=T;i++){W[id(i,i)]=1;for(let j=i+1;j<=T;j++){const d=j-i;let y;
  if(typeof how==='number')y=d<=how?GAM**d:GAM**how*V[id(i+how,j)];
  else if(d===1)y=GAM;
  else if(how==='mid'){const m=i+(d>>1);y=V[id(i,m)]*V[id(m,j)]}
  else{y=0;for(let k=i+1;k<j;k++)y=Math.max(y,V[id(i,k)]*V[id(k,j)])}
  // a goal nobody has reached yet keeps the value 0. Pure data (no copied value inside) has no error.
  const pure=typeof how==='number'?d<=how:d===1;W[id(i,j)]=y<=0?0:sigma&&!pure?clip(y+sigma*u.normal()):y}}return W}
export function run(how,rounds,sigma,u){let V=new Float64Array((T+1)**2);for(let i=0;i<=T;i++)V[id(i,i)]=1;for(let r=0;r<rounds;r++)V=round(V,how,sigma,u);return V}
export const steps=v=>v>0?Math.log(v)/Math.log(GAM):Infinity;
export const needed=how=>typeof how==='number'?Math.ceil(T/how):1+Math.ceil(Math.log2(T));
