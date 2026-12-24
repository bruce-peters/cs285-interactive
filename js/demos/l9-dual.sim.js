// Clip 3: pick a spot on the table. The policy is a Gaussian with center m = (x, z) and a fixed width. We have N tries by the old policy.
// surrogate(m): average over the tries of (new chance / old chance) times the advantage. The KL limit is enforced with a price lambda.
export const SD=.4,OLD=[-.75,.35],X=[-1.9,1.9],Z=[-1.2,1.2],N=24;
const BUMPS=[[-.25,.05,.35,1],[.45,-.3,.25,-4]];            // x, z, width, height: a good spot (+1) and a hole where the part jams (-4)
export const reward=(x,z)=>BUMPS.reduce((r,[a,b,w,h])=>r+h*Math.exp(-((x-a)**2+(z-b)**2)/(2*w*w)),0);
// average reward of a Gaussian policy centered at m, in closed form
export const J=m=>BUMPS.reduce((r,[a,b,w,h])=>{const v=w*w+SD*SD;return r+h*w*w/v*Math.exp(-((m[0]-a)**2+(m[1]-b)**2)/(2*v))},0);
export function tries(u,n=N){const P=Array.from({length:n},()=>[OLD[0]+SD*u.normal(),OLD[1]+SD*u.normal()]),R=P.map(q=>reward(...q)),b=R.reduce((a,x)=>a+x,0)/n;return P.map((q,i)=>[...q,R[i]-b])}
export const ratio=(q,m)=>Math.exp((((q[0]-OLD[0])**2+(q[1]-OLD[1])**2)-((q[0]-m[0])**2+(q[1]-m[1])**2))/(2*SD*SD));
export const surrogate=(D,m)=>D.reduce((s,q)=>s+ratio(q,m)*q[2],0)/D.length;
export const kl=m=>((m[0]-OLD[0])**2+(m[1]-OLD[1])**2)/(2*SD*SD);
export const lagrangian=(D,m,lam,eps)=>surrogate(D,m)-lam*(kl(m)-eps);
export function grad(D,m,lam){const g=[0,0];for(const q of D){const w=ratio(q,m)*q[2]/D.length/(SD*SD);g[0]+=w*(q[0]-m[0]);g[1]+=w*(q[1]-m[1])}return[g[0]-lam*(m[0]-OLD[0])/(SD*SD),g[1]-lam*(m[1]-OLD[1])/(SD*SD)]}
// a few gradient steps on L with the price fixed, then the caller changes the price
export const LR=.04,INNER=5,ALPHA=.6;
export function climb(D,m,lam,k=INNER){let a=[...m];for(let i=0;i<k;i++){const g=grad(D,a,lam),L=Math.hypot(...g),c=Math.min(1,.06/(LR*L||1));a=a.map((v,j)=>v+LR*c*g[j]);a[0]=Math.max(X[0],Math.min(X[1],a[0]));a[1]=Math.max(Z[0],Math.min(Z[1],a[1]))}return a}
export const price=(lam,m,eps)=>Math.max(0,lam+ALPHA*(kl(m)-eps));
// fixed = keep the price where it is
export function descend(D,eps,rounds,lam=0,fixed=false){let m=[...OLD];const H=[{m,lam}];for(let i=0;i<rounds;i++){m=climb(D,m,lam);if(!fixed)lam=price(lam,m,eps);H.push({m,lam})}return H}
