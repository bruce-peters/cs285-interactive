// Three ways to score how new a gripper position (x,z) is, given the positions visited so far. All are trained or counted on the same data.
export const X=[-1.8,1.8],Z=[-1.1,1.1];
const FEAT=2.2; // how fast the random target wiggles over the table
// ---- random network distillation: a fixed random network f*, and a network f trained to copy it on the visited points only ----
const H=32,OUT=4;
const net=(u,scale)=>({a:Float64Array.from({length:H*3},(_,i)=>u.normal()*(i%3===2?1.5:FEAT)*scale),b:Float64Array.from({length:H*OUT},()=>u.normal()*1.6/Math.sqrt(H))});
const hid=(n,x,z,h)=>{for(let i=0;i<H;i++)h[i]=Math.tanh(n.a[3*i]*x+n.a[3*i+1]*z+n.a[3*i+2]);return h};
const out=(n,h)=>{const o=[0,0,0,0];for(let k=0;k<OUT;k++)for(let i=0;i<H;i++)o[k]+=n.b[k*H+i]*h[i];return o};
const h1=new Float64Array(H),h2=new Float64Array(H);
export function rnd(u){const star=net(u,1),f=net(u,.6),m=new Float64Array(H*3+H*OUT),v=new Float64Array(H*3+H*OUT);let it=0;
  const at=(n,x,z)=>out(n,hid(n,x,z,h1));
  return{steps:()=>it,target:(x,z)=>at(star,x,z),guess:(x,z)=>at(f,x,z),error(x,z){const p=at(star,x,z),q=at(f,x,z);let e=0;for(let k=0;k<OUT;k++)e+=(p[k]-q[k])**2;return e},
    // Adam on the squared error over the visited points
    train(D,n){if(!D.length)return;const g=new Float64Array(m.length),Y=D.map(d=>at(star,...d));for(let s=0;s<n;s++){it++;g.fill(0);D.forEach(([x,z],j)=>{const h=hid(f,x,z,h2),o=out(f,h);for(let k=0;k<OUT;k++){const e=2*(o[k]-Y[j][k])/D.length;for(let i=0;i<H;i++){g[H*3+k*H+i]+=e*h[i];const b=e*f.b[k*H+i]*(1-h[i]*h[i]);g[3*i]+=b*x;g[3*i+1]+=b*z;g[3*i+2]+=b}}});
      const c1=1-.9**it,c2=1-.999**it;for(let i=0;i<g.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];const d=.01*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8);if(i<H*3)f.a[i]-=d;else f.b[i-H*3]-=d}}}}}
// ---- SimHash: k random lines cut the table. The code of a point says which side of each line it is on. Count codes. ----
export function hasher(k,u){const A=Array.from({length:k},()=>{const t=u()*Math.PI,c=(u()*2-1)*1.1;return[Math.cos(t),Math.sin(t),c]});return(x,z)=>{let c='';for(const[a,b,d]of A)c+=a*x+b*z+d>0?1:0;return c}}
export function counts(D,phi){const N=new Map();for(const d of D){const c=phi(...d);N.set(c,(N.get(c)||0)+1)}return N}
// ---- classifier (EX2): this point against all past points. One soft feature (closeness, width h), so it cannot memorise a single point. ----
export function classify(D,s,h=.35){if(!D.length)return 1;const f=D.map(d=>Math.exp(-((d[0]-s[0])**2+(d[1]-s[1])**2)/(2*h*h)));let w=0,b=0;const L=.02,sg=v=>1/(1+Math.exp(-v)); // Newton steps on the balanced log loss
  for(let t=0;t<20;t++){let p=sg(w+b),gw=.5*(p-1)+L*w,gb=.5*(p-1)+L*b,q=.5*p*(1-p),a=q+L,c=q,d=q+L;for(const x of f){p=sg(w*x+b);gw+=.5*p*x/D.length;gb+=.5*p/D.length;q=.5*p*(1-p)/D.length;a+=q*x*x;c+=q*x;d+=q}const k=a*d-c*c;w-=(d*gw-c*gb)/k;b-=(a*gb-c*gw)/k}return sg(w+b)}
