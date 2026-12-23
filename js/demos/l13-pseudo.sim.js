// A real density model: a kernel density estimate over a fine grid of gripper positions. p(s) is a probability per grid cell, so it sums to 1.
// width 0 is the exact table of counts. A wider kernel shares each visit with its neighbours.
export const NX=38,NZ=24,X0=-1.9,Z0=-1.2,D=.1;
export const cell=(x,z)=>[Math.max(0,Math.min(NX-1,Math.floor((x-X0)/D+1e-9))),Math.max(0,Math.min(NZ-1,Math.floor((z-Z0)/D+1e-9)))],mid=([i,j])=>[X0+(i+.5)*D,Z0+(j+.5)*D];
const row=(i,n,h)=>{const r=new Float64Array(n);let s=0;for(let k=0;k<n;k++){r[k]=h<.01?+(k===i):Math.exp(-(((k-i)*D)**2)/(2*h*h));s+=r[k]}return r.map(v=>v/s)};
export function fit(cells,h){const p=new Float64Array(NX*NZ);for(const[i,j]of cells){const a=row(i,NX,h),b=row(j,NZ,h);for(let z=0;z<NZ;z++)if(b[z]>1e-9)for(let x=0;x<NX;x++)p[z*NX+x]+=a[x]*b[z]/cells.length}return p}
// Two equations, two unknowns: p = N/n and p' = (N+1)/(n+1)
export function solve(p,q){const n=(1-q)/(q-p);return{n,N:n*p}}
export function pseudo(cells,h,s){const k=s[1]*NX+s[0],p=cells.length?fit(cells,h)[k]:0,q=fit([...cells,s],h)[k];return{p,q,...solve(p,q),real:cells.filter(c=>c[0]===s[0]&&c[1]===s[1]).length}}
