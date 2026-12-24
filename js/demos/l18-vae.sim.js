// Lecture 18 clip 4. A small VAE, trained by hand-written backprop: places (x, z) where people set a cup down, one hidden number.
// encoder: 2 -> H tanh -> (mu, log sigma), decoder: 1 -> H tanh -> 2, p(x|z) = N(decoder(z), S^2 I), loss = -E log p(x|z) + beta KL.
export const S=.12,H=24;
// two curved bands, left and right of the plate
export function data(n,u){const X=[];for(let i=0;i<n;i++){const right=u()<.5?1:-1,a=(u()-.5)*2.1,R=1.12+.05*u.normal();X.push([right*R*Math.cos(a)*1.1,R*Math.sin(a)*.85+.05])}return X}
export function vae(X,beta,u){
  const G=k=>Float64Array.from({length:k},()=>u.normal()),P=[G(H*2),G(H),G(H*2).map(v=>v*.1),new Float64Array(2),G(H).map(v=>v*1.5),G(H),G(H*2).map(v=>v*.3),new Float64Array(2)];P[3][1]=-1;
  const m=P.map(a=>new Float64Array(a.length)),v=P.map(a=>new Float64Array(a.length));let t=0;const net={P,beta,steps:0,rec:0,kl:0};
  net.enc=([a,b])=>{let q=P[3][0],l=P[3][1];const h=new Float64Array(H);for(let i=0;i<H;i++){h[i]=Math.tanh(P[0][2*i]*a+P[0][2*i+1]*b+P[1][i]);q+=P[2][2*i]*h[i];l+=P[2][2*i+1]*h[i]}return{mu:q,ls:Math.max(-6,Math.min(3,l)),h}};
  net.dec=z=>{let a=P[7][0],b=P[7][1];const h=new Float64Array(H);for(let i=0;i<H;i++){h[i]=Math.tanh(P[4][i]*z+P[5][i]);a+=P[6][2*i]*h[i];b+=P[6][2*i+1]*h[i]}return{x:[a,b],h}};
  net.step=(B=64,lr=.01)=>{const g=P.map(a=>new Float64Array(a.length));let R=0,K=0;
    for(let k=0;k<B;k++){const x=X[Math.floor(u()*X.length)],{mu,ls,h:he}=net.enc(x),sg=Math.exp(ls),e=u.normal(),z=mu+sg*e,{x:y,h:hd}=net.dec(z),d0=(y[0]-x[0])/(S*S),d1=(y[1]-x[1])/(S*S);
      R+=.5*(d0*d0+d1*d1)*S*S;K+=.5*(mu*mu+sg*sg-1)-ls;let dz=0;g[7][0]+=d0;g[7][1]+=d1;
      for(let i=0;i<H;i++){g[6][2*i]+=d0*hd[i];g[6][2*i+1]+=d1*hd[i];const q=(d0*P[6][2*i]+d1*P[6][2*i+1])*(1-hd[i]*hd[i]);g[4][i]+=q*z;g[5][i]+=q;dz+=q*P[4][i]}
      const dm=dz+beta*mu,dl=dz*sg*e+beta*(sg*sg-1);g[3][0]+=dm;g[3][1]+=dl;
      for(let i=0;i<H;i++){g[2][2*i]+=dm*he[i];g[2][2*i+1]+=dl*he[i];const q=(dm*P[2][2*i]+dl*P[2][2*i+1])*(1-he[i]*he[i]);g[0][2*i]+=q*x[0];g[0][2*i+1]+=q*x[1];g[1][i]+=q}}
    t++;const c1=1-.9**t,c2=1-.999**t;P.forEach((a,j)=>{for(let i=0;i<a.length;i++){const q=g[j][i]/B;m[j][i]=.9*m[j][i]+.1*q;v[j][i]=.999*v[j][i]+.001*q*q;a[i]-=lr*m[j][i]/c1/(Math.sqrt(v[j][i]/c2)+1e-8)}});
    net.steps++;net.rec+=(R/B-net.rec)*(net.steps<20?1/net.steps:.05);net.kl+=(K/B-net.kl)*(net.steps<20?1/net.steps:.05)};
  return net}
// Judge the samples: z from the prior, decode to a place; good if some demo lies within `tol`. cover = share of the demos with a sample nearby.
export function judge(net,X,u,n=400,tol=.16){const Y=Array.from({length:n},()=>net.dec(u.normal()).x);const near=(p,Q)=>Q.some(q=>Math.hypot(p[0]-q[0],p[1]-q[1])<tol);
  return{good:Y.filter(y=>near(y,X)).length/n,cover:X.filter(x=>near(x,Y)).length/X.length,Y}}
