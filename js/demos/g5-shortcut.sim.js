// Guest talk 5. A shortcut model for one action: how far sideways to pass a mug. Demos go left (-0.75) or right (+0.75).
// s(x,t,d) = the average velocity from time t to t + d. d = 0 is the flow matching velocity, known exactly here.
// same demos and mug as Lecture 2, clip 3
export const MU=.75,SD=.13,MUG=.32,pdf=(x,m,s)=>Math.exp(-((x-m)**2)/(2*s*s))/(s*Math.sqrt(2*Math.PI));
export const M=128,LV=7,XR=3,NX=241,xs=Array.from({length:NX},(_,i)=>-XR+2*XR*i/(NX-1)); // 128 smallest steps, 7 doublings
// the flow matching optimum: E[ x1 - x0 | x_t = x ]
export function vel(x,t){let W=0,V=0;for(const m of[-MU,MU]){const S=t*t*SD*SD+(1-t)**2,w=pdf(x,t*m,Math.sqrt(S)),k=(x-t*m)/S;W+=w;V+=w*(m+t*SD*SD*k-(1-t)*k)}return W>1e-300?V/W:0}
const at=(row,x)=>{const f=Math.max(0,Math.min(NX-1.0001,(x+XR)/(2*XR)*(NX-1))),i=Math.floor(f);return row[i]*(1-(f-i))+row[i+1]*(f-i)};
// Table by doubling. Level 0: steps of 1/128, taken from the flow. Level l+1 is trained on its own level l:
//   s(x,t,2d) = 1/2 s(x,t,d) + 1/2 s(x',t+d,d),  x' = x + d s(x,t,d)
let table=null;export function build(){if(table)return table;let L=[Array.from({length:M},(_,k)=>Float64Array.from(xs,x=>vel(x,k/M)))];for(let l=0;l<LV;l++){const d=2**l/M,A=L[l],n=M/2**(l+1),B=[];for(let k=0;k<n;k++){const a=A[2*k],b=A[2*k+1];B.push(Float64Array.from(xs,(x,i)=>.5*a[i]+.5*at(b,x+d*a[i])))}L.push(B)}return table=L}
// Take n equal steps from noise x. plain: the flow velocity, held fixed for a whole step.
// shortcut: level l tells the network how long the step is. trained = how many doublings were trained; a longer step falls back to the longest trained one.
export function path(x,n,kind,trained=LV){const T=build(),d=1/n,p=[x];for(let i=0;i<n;i++){const t=i/n;let v;if(kind==='flow')v=vel(x,t);else{const l=Math.min(trained,Math.log2(M/n)),row=T[l][Math.floor(t*M/2**l+1e-9)];v=at(row,x)}x+=d*v;p.push(x)}return p}
export function judge(n,kind,trained,u,N=2000){let hit=0,err=0;const H=[];for(let i=0;i<N;i++){const x0=u.normal(),x=path(x0,n,kind,trained).at(-1);if(Math.abs(x)<MUG)hit++;H.push(x)}return{hit:hit/N,H}}
// the two half steps that taught step k (of n) its velocity. Returns [x, middle, end, first velocity, second velocity]
export function teacher(x,k,n){const T=build(),l=Math.log2(M/n);if(l<1)return null;const d=1/(2*n),a=at(T[l-1][2*k*M/(2*n)/2**(l-1)],x),m=x+d*a,b=at(T[l-1][(2*k+1)*M/(2*n)/2**(l-1)],m);return[x,m,m+d*b,a,b]}
