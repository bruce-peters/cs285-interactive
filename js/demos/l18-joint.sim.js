// Lecture 18 clip 1. A one-number latent variable model: z ~ N(0,1), x | z ~ N(m(z), S^2), with m(z) = .75 tanh(k z).
// x is how far to the side the gripper passes a mug. The likelihood of one demo x is an integral over z.
export const A=.75,S=.15,ZMAX=4;
export const N=(x,m,s)=>Math.exp(-((x-m)**2)/(2*s*s))/(s*Math.sqrt(2*Math.PI));
export const mean=(z,k)=>A*Math.tanh(k*z);
export const lik=(x,z,k)=>N(x,mean(z,k),S);
export const joint=(x,z,k)=>lik(x,z,k)*N(z,0,1);
const quad=(f,n=800)=>{let s=0;const h=2*ZMAX/n;for(let i=0;i<=n;i++)s+=(i===0||i===n?.5:1)*f(-ZMAX+i*h);return s*h};
export const px=(x,k)=>quad(z=>joint(x,z,k));
// one draw from the prior is worth lik; rho = E[lik^2] / E[lik]^2 says how uneven those values are
export const rho=(x,k)=>quad(z=>lik(x,z,k)**2*N(z,0,1))/px(x,k)**2;
// The same model d times, independent, one z and one x per copy. Draws needed so the average of M draws is off by about err.
export const need=(x,k,d,err=.1)=>(rho(x,k)**d-1)/err**2;
export const relErr=(x,k,d,M)=>Math.sqrt((rho(x,k)**d-1)/M);
// The estimate itself: draw M latents from the prior, average p(x|z). Returns the running average divided by the true value.
export function estimate(x,k,d,M,u,marks=40){const t=px(x,k)**d,out=[];let s=0,hit=0;const step=Math.max(1,Math.floor(M/marks)),first=[];
  for(let j=1;j<=M;j++){let w=1,z0=0,ok=true;for(let i=0;i<d;i++){const z=u.normal(),l=lik(x,z,k);if(!i)z0=z;w*=l;if(l<.1*N(0,0,S))ok=false}s+=w;hit+=ok;if(first.length<60)first.push([z0,ok]);if(j%step===0||j===M)out.push([j,s/j/t])}
  return{run:out,ratio:s/M/t,useful:hit/M,first}}
