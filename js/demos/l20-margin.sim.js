// Maximum margin IRL with two features. Every path across the table is a policy with feature values
// f1 = -(how much of the path is near the laptop), f2 = -(sideways moves), both scaled to 0..1. Reward of a path = psi . f.
import {world,sample,uniform} from './l20-lane.sim.js';
export const W=world(11,7),MID=3;
export const close=(x,z)=>{const dx=Math.max(0,Math.abs(x-5)-1),dz=Math.max(0,z<3?3-z:z-4);return Math.exp(-(dx*dx+dz*dz)/1.8)}; // laptop on rows 3 and 4
export const raw=Z=>{let c=0,k=0;Z.forEach((z,x)=>{c+=close(x,z);if(x)k+=Math.abs(z-Z[x-1])});return[c,k]};
// the path with least closeness for every number of sideways moves (there and back, so the number is even)
export function front(){const KM=8;let S=new Map([[MID+',0',{c:close(0,MID),Z:[MID]}]]);for(let x=1;x<W.nx;x++){const T=new Map();for(const[k,v]of S){const[z,m]=k.split(',').map(Number);for(const d of[-1,0,1]){const q=z+d,n=m+Math.abs(d);if(q<0||q>=W.nz||n>KM)continue;const c=v.c+close(x,q),id=q+','+n,o=T.get(id);if(!o||c<o.c-1e-12)T.set(id,{c,Z:[...v.Z,q]})}}S=T}
  const out=[];for(let m=0;m<=KM;m++){const v=S.get(MID+','+m);if(v)out.push(v.Z)}return out}
// policies to compare with: the best ones for each length plus some random ones that also end in the middle row
export function policies(u,n=26){const P=front(),key=new Set(P.map(String)),U=uniform(W);let guard=0;while(P.length<n&&guard++<20000){const{Z}=sample(W,U,MID,u);if(Z.at(-1)!==MID||key.has(String(Z)))continue;key.add(String(Z));P.push(Z)}P.push([...'32110121123'].map(Number));return P} // the last one: goes around, but with extra moves that bring nothing
export const scale=paths=>{const R=paths.map(raw),m=[Math.max(...R.map(r=>r[0])),Math.max(...R.map(r=>r[1]))];return R.map(([a,b])=>[1-a/m[0],1-b/m[1]])};
export const psiOf=deg=>[Math.cos(deg*Math.PI/180),Math.sin(deg*Math.PI/180)];
// margin of expert e: smallest lead over another policy. byDist divides each lead by the distance between the two feature vectors
export function margin(F,e,psi,byDist){let m=Infinity,who=-1;F.forEach((f,i)=>{if(i===e)return;const D=Math.hypot(F[e][0]-f[0],F[e][1]-f[1]);if(D<1e-9)return;const v=(psi[0]*(F[e][0]-f[0])+psi[1]*(F[e][1]-f[1]))/(byDist?D:1);if(v<m){m=v;who=i}});return{m,who}}
export function sweep(F,e,byDist){let b={m:-Infinity,deg:0},lo=null,hi=null;for(let d=0;d<=90;d+=.5){const r=margin(F,e,psiOf(d),byDist);if(r.m>b.m)b={...r,deg:d};if(r.m>=0){lo??=d;hi=d}}return{...b,lo,hi}}
