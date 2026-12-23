// Where to push a button cap / grasp a part: any spot on the table. The hidden success score is a smooth bump. LinUCB: ridge regression on features,
// plus a bonus beta*sqrt(phi' inv(Lambda) phi). With one-hot features (one per spot) that bonus is beta/sqrt(N+1), a plain count.
export const NX=15,NZ=9,SX=.25,at=(i,j)=>[(i-(NX-1)/2)*SX,(j-(NZ-1)/2)*SX],SPOTS=Array.from({length:NX*NZ},(_,k)=>at(k%NX,k/NX|0));
export const truth=(x,z)=>.9*Math.exp(-((x-1.1)**2+(z+.5)**2)/(2*.45**2))+.55*Math.exp(-((x+1.1)**2+(z-.4)**2)/(2*.5**2));
export const BEST=Math.max(...SPOTS.map(s=>truth(...s)));
const CX=[-1.75,-1.05,-.35,.35,1.05,1.75],CZ=[-1,-.33,.33,1],W=.5;
const smooth=([x,z])=>CX.flatMap(a=>CZ.map(b=>Math.exp(-((x-a)**2+(z-b)**2)/(2*W*W))));
export const features={shared:SPOTS.map(smooth),table:null};
export function linucb({kind='shared',beta=1,lam=1},u){const F=features.shared,d=F[0].length,A=Array.from({length:d},(_,i)=>Float64Array.from({length:d},(_,j)=>i===j?1/lam:0)),b=new Float64Array(d),n=new Uint32Array(SPOTS.length),sum=new Float64Array(SPOTS.length);
  const L={noise:()=>u.normal(),t:0,n,regret:0,last:null,
    // estimate and bonus at spot k
    est(k){if(kind==='table')return sum[k]/(n[k]+lam);const f=F[k];let s=0;for(let i=0;i<d;i++){let r=0;for(let j=0;j<d;j++)r+=A[i][j]*b[j];s+=f[i]*r}return s},
    wide(k){if(kind==='table')return 1/Math.sqrt(n[k]+lam);const f=F[k];let s=0;for(let i=0;i<d;i++){let r=0;for(let j=0;j<d;j++)r+=A[i][j]*f[j];s+=f[i]*r}return Math.sqrt(s)},
    all(){const w=new Float64Array(d);if(kind!=='table')for(let i=0;i<d;i++)for(let j=0;j<d;j++)w[i]+=A[i][j]*b[j];return SPOTS.map((_,k)=>{let e;if(kind==='table')e=L.est(k);else{e=0;for(let i=0;i<d;i++)e+=F[k][i]*w[i]}return[e,L.wide(k)]})},
    pick(){const S=L.all();let m=-1e9,c=0,a=0;S.forEach(([e,w],k)=>{const s=e+beta*w;if(s>m+1e-9){m=s;c=1;a=k}else if(s>=m-1e-9&&u()<1/++c)a=k});return a},
    tell(k,y){L.t++;n[k]++;sum[k]+=y;L.regret+=BEST-truth(...SPOTS[k]);L.last={k,y};const f=F[k],g=new Float64Array(d);let q=1;for(let i=0;i<d;i++){for(let j=0;j<d;j++)g[i]+=A[i][j]*f[j];q+=0}for(let i=0;i<d;i++)q+=f[i]*g[i];for(let i=0;i<d;i++)for(let j=0;j<d;j++)A[i][j]-=g[i]*g[j]/q;for(let i=0;i<d;i++)b[i]+=f[i]*y},
    step(){const k=L.pick();L.tell(k,truth(...SPOTS[k])+.1*u.normal());return k}};return L}
