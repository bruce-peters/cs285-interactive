// A latent model learned from tiny camera pictures. o = 8x8 picture of a block, s = g(o) = two numbers, s' = A s + B a + c.
// Loss per pair = |dec(s)-o|^2 + |dec(s')-o'|^2 (picture) + W |A s + B a + c - s'|^2 (dynamics). Everything is trained together by backprop.
import {MLP} from './l11-math.sim.js';
export const P=8,PIX=P*P,STEP=.3,LIM=.9;const S2=.24;
export const image=([x,z])=>{const o=new Float64Array(PIX);for(let j=0;j<P;j++)for(let i=0;i<P;i++){const a=-1.15+2.3*i/(P-1),b=-1.15+2.3*j/(P-1);o[j*P+i]=Math.exp(-((x-a)**2+(z-b)**2)/(2*S2*S2*1.6))}return o};
export const go=([x,z],a)=>[Math.max(-LIM,Math.min(LIM,x+a[0])),Math.max(-LIM,Math.min(LIM,z+a[1]))];
export function make(mode,u,H=32){const enc=new MLP([PIX,H,2],u),dec=new MLP([2,H,PIX],u,1.5),d=Float64Array.of(1,0,0,1,.3*u.normal(),.3*u.normal(),.3*u.normal(),.3*u.normal(),0,0);return{mode,enc,dec,d,g:new Float64Array(10),m:new Float64Array(10),v:new Float64Array(10),t:0,e1:enc.tape(),e2:enc.tape(),d1:dec.tape(),d2:dec.tape(),pic:0,dyn:0,n:0}}
export const next=(M,s,a)=>{const d=M.d;return[d[0]*s[0]+d[1]*s[1]+d[4]*a[0]+d[5]*a[1]+d[8],d[2]*s[0]+d[3]*s[1]+d[6]*a[0]+d[7]*a[1]+d[9]]};
const g1=new Float64Array(PIX),g2=new Float64Array(PIX),WD=20;
export function train(M,steps,u,lr=.004,B=12){const{mode,enc,dec,d,g}=M,pictures=mode!=='dyn',dynamics=mode!=='pic';
  for(let k=0;k<steps;k++){let lp=0,ld=0;for(let b=0;b<B;b++){const p=[LIM*(2*u()-1),LIM*(2*u()-1)],a=[STEP*(2*u()-1),STEP*(2*u()-1)],q=[p[0]+a[0],p[1]+a[1]];if(Math.abs(q[0])>LIM||Math.abs(q[1])>LIM){b--;continue}
      const o=image(p),o2=image(q),E1=enc.run(o,M.e1),E2=enc.run(o2,M.e2),s=E1[2],s2=E2[2],D1=dec.run(s,M.d1),D2=dec.run(s2,M.d2);for(let i=0;i<PIX;i++){const x=D1[2][i]-o[i],y=D2[2][i]-o2[i];lp+=x*x+y*y;g1[i]=2*x/B;g2[i]=2*y/B}
      const h1=dec.back(D1,g1).slice(),h2=dec.back(D2,g2).slice();if(!pictures){h1.fill(0);h2.fill(0)} // the decoder still learns, so that we can look inside, but the encoder gets nothing from it
      const f=next(M,s,a),e=[f[0]-s2[0],f[1]-s2[1]];ld+=e[0]*e[0]+e[1]*e[1];const w=2*WD/B,r=[w*e[0],w*e[1]];
      g[0]+=r[0]*s[0];g[1]+=r[0]*s[1];g[2]+=r[1]*s[0];g[3]+=r[1]*s[1];g[4]+=r[0]*a[0];g[5]+=r[0]*a[1];g[6]+=r[1]*a[0];g[7]+=r[1]*a[1];g[8]+=r[0];g[9]+=r[1]; // the transition is always fitted
      if(dynamics){h1[0]+=r[0]*d[0]+r[1]*d[2];h1[1]+=r[0]*d[1]+r[1]*d[3];h2[0]-=r[0];h2[1]-=r[1]}
      enc.back(E1,h1);enc.back(E2,h2)}
    enc.adam(lr);dec.adam(lr);const t=++M.t,a=1-.9**t,c=1-.999**t;for(let i=0;i<10;i++){M.m[i]=.9*M.m[i]+.1*g[i];M.v[i]=.999*M.v[i]+.001*g[i]*g[i];d[i]-=lr*(M.m[i]/a)/(Math.sqrt(M.v[i]/c)+1e-8);g[i]=0}
    M.pic=M.n?.97*M.pic+.03*lp/B/2:lp/B/2;M.dyn=M.n?.97*M.dyn+.03*ld/B:ld/B;M.n++}}
export const code=(M,o)=>M.enc.f(o),picture=(M,s)=>M.dec.f(s);
// where the block is in a picture: brightness-weighted centre of the bright pixels
export function centre(o){let w=0,x=0,z=0;for(let j=0;j<P;j++)for(let i=0;i<P;i++){const v=Math.max(0,o[j*P+i]-.3);w+=v;x+=v*(-1.15+2.3*i/(P-1));z+=v*(-1.15+2.3*j/(P-1))}return w>1e-6?[x/w,z/w]:[0,0]}
// look once, then imagine the moves inside the latent space
export function imagine(M,p,A){let s=[...code(M,image(p))];const S=[s],Q=[p];for(const a of A){s=next(M,s,a);S.push(s);p=go(p,a);Q.push(p)}return{S,Q,I:S.map(s=>picture(M,s))}}
// Eight gently turning moves that stay inside the training area, and the average error (in units) of the last imagined picture after k of them.
export function moves(v){for(;;){const p=[1.6*v()-.8,1.6*v()-.8],a=v()*6.28,w=(v()-.5)*.9,A=[...Array(8)].map((_,i)=>[.2*Math.cos(a+w*i),.2*Math.sin(a+w*i)]);let q=p,ok=true;for(const m of A){q=[q[0]+m[0],q[1]+m[1]];ok&&=Math.abs(q[0])<.86&&Math.abs(q[1])<.86}if(ok)return{p,A}}}
export function measure(M,k,rng,n=60){const v=rng(77);let e=0;for(let i=0;i<n;i++){const{p,A}=moves(v),r=imagine(M,p,A.slice(0,k)),a=centre(r.I.at(-1)),b=centre(image(r.Q.at(-1)));e+=Math.hypot(a[0]-b[0],a[1]-b[1])/n}return e}
