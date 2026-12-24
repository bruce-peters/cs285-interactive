// A small real network, one hidden tanh layer, with its gradient written out. Used by the Lecture 8 demos.
export class Net{
  constructor(ni,nh,no,u,spread=2){Object.assign(this,{ni,nh,no,n:nh*(ni+1)+no*(nh+1)});for(const k of['w','g','m','v'])this[k]=new Float64Array(this.n);this.h=new Float64Array(nh);this.o=new Float64Array(no);this.t=0;
    for(let j=0;j<nh;j++){for(let i=0;i<ni;i++)this.w[j*(ni+1)+i]=spread*u.normal();this.w[j*(ni+1)+ni]=spread*(2*u()-1)}}
  // outputs for input x. The returned array is reused by the next call.
  f(x){const{ni,nh,no,w,h,o}=this,b=nh*(ni+1);for(let j=0;j<nh;j++){let s=w[j*(ni+1)+ni];for(let i=0;i<ni;i++)s+=w[j*(ni+1)+i]*x[i];h[j]=Math.tanh(s)}
    for(let k=0;k<no;k++){let s=w[b+k*(nh+1)+nh];for(let j=0;j<nh;j++)s+=w[b+k*(nh+1)+j]*h[j];o[k]=s}return o}
  // add e * dQ(x,k)/dw to the gradient. Call it right after f(x).
  back(x,k,e){const{ni,nh,w,g,h}=this,b=nh*(ni+1)+k*(nh+1);g[b+nh]+=e;for(let j=0;j<nh;j++){g[b+j]+=e*h[j];const d=e*w[b+j]*(1-h[j]*h[j]),r=j*(ni+1);g[r+ni]+=d;for(let i=0;i<ni;i++)g[r+i]+=d*x[i]}}
  sgd(lr){const{w,g,n}=this;for(let i=0;i<n;i++){w[i]-=lr*g[i];g[i]=0}}
  adam(lr){const{w,g,m,v,n}=this,t=++this.t,a=1-.9**t,b=1-.999**t;for(let i=0;i<n;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];w[i]-=lr*(m[i]/a)/(Math.sqrt(v[i]/b)+1e-8);g[i]=0}}
}
// A gripper on a rail, s from -1 to 1. Two actions: 0.1 left or 0.1 right. The reward depends on where it lands.
export function rail(gamma,reward,n=41){const S=[...Array(n)].map((_,i)=>-1+2*i/(n-1)),V=new Float64Array(n),k=Math.round(.1*(n-1)/2),go=(i,a)=>Math.max(0,Math.min(n-1,i+(a?k:-k)));
  for(let t=0;t<1500;t++){const W=V.slice();for(let i=0;i<n;i++)V[i]=Math.max(...[0,1].map(a=>reward(S[go(i,a)])+gamma*W[go(i,a)]))}
  return{gamma,reward,S,V,move:(s,a)=>Math.max(-1,Math.min(1,s+(a?.1:-.1)))}}
export const bump=(s,c,w)=>1/(1+((s-c)/w)**6); // about 1 within w of c
export const best=q=>Math.max(q[0],q[1]);
