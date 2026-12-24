// 2026 lecture 8: one small error, fed back through the target again and again, for three ways to build the target.
export const R=.5,M=10,BATCH=40;
// Ten actions, all truly equal. k critics, each value + error; any two critics' errors have correlation rho. The actor takes critic 1's favorite.
export function once(u,k,sigma,rho){const a=Math.sqrt(rho),b=Math.sqrt(1-rho);let top=-1e9,at=0;for(let i=0;i<M;i++){const z=u.normal(),e=a*z+b*u.normal();if(e>top){top=e;at=z}}
  let second=0,low=top;for(let j=1;j<Math.max(2,k);j++){const e=a*at+b*u.normal();if(j===1)second=e;if(j<k)low=Math.min(low,e)}return{max:sigma*top,double:sigma*second,min:sigma*low}}
export function bias(rng,{k,sigma,rho},n=6000){const u=rng(9),b={max:0,double:0,min:0};for(let i=0;i<n;i++){const o=once(u,k,sigma,rho);for(const j in b)b[j]+=o[j]/n}return b}
export const truth=g=>R/(1-g),settle=(b,g)=>g*b/(1-g);
// y <- R + gamma * (batch average of the next value), repeated
export function chain(rng,how,{k,sigma,rho,gamma},steps){const u=rng(5),out=[0];let y=0;for(let t=0;t<steps;t++){let a=0;for(let c=0;c<BATCH;c++)a+=once(u,k,sigma,rho)[how];y=R+gamma*(y+a/BATCH);out.push(y)}return out}
