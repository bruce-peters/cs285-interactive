// A mallet lies on the table. Where along the handle should the arm grab it? People point at the middle.
// The robot tries spots, sees lifted or dropped, and keeps a success rate for each spot.
export const K=11,X=i=>-1+.19*i,LABEL=-.1,WIDE=.34;
export const truth=(x,c)=>.95*Math.exp(-.5*((x-c)/WIDE)**2);
// What people point at. A network that is trained on these learns their average.
export const labels=(n,u)=>Array.from({length:n},()=>Math.max(-1,Math.min(.9,LABEL+.13*u.normal())));
export const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
export function best(S,N,u){let m=-1,b=0,k=0;for(let i=0;i<K;i++){const v=N[i]?S[i]/N[i]:0;if(v>m+1e-12){m=v;b=i;k=1}else if(v>m-1e-12&&u&&u()<1/++k)b=i}return b}
// n attempts. With chance eps try a random spot, otherwise the spot with the best success rate so far.
export function attempts(n,eps,c,u,each){const N=new Uint32Array(K),S=new Uint32Array(K),log=[];for(let t=0;t<n;t++){const i=u()<eps?Math.floor(u()*K):best(S,N,u),r=u()<truth(X(i),c)?1:0;N[i]++;S[i]+=r;log.push([i,r]);each?.(t+1,S,N)}return{N,S,log}}
// Average true success rate of the robot's favourite spot after 1..n attempts, over many repeats.
export function curve(eps,c,n,runs,u){const y=new Float64Array(n+1);for(let r=0;r<runs;r++)attempts(n,eps,c,u,(t,S,N)=>{y[t]+=truth(X(best(S,N,u)),c)/runs});y[0]=Array.from({length:K},(_,i)=>truth(X(i),c)).reduce((a,b)=>a+b)/K;return y}
