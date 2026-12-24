// The three boxes of an RL algorithm on a pushing task. Action: where to aim (x,z). The object slides to s' = M a + b + noise. Reward: minus the squared distance to the goal.
export const G=[.9,.55],AIM0=[-1.1,-.5],SIG=.28,M=[[.85,.3],[-.25,.9]],B=[.15,.2],NS=.05;
export const world=(a,u)=>[M[0][0]*a[0]+M[0][1]*a[1]+B[0]+NS*u.normal(),M[1][0]*a[0]+M[1][1]*a[1]+B[1]+NS*u.normal()];
export const rew=s=>-((s[0]-G[0])**2+(s[1]-G[1])**2);
const mean=(a)=>[M[0][0]*a[0]+M[0][1]*a[1]+B[0],M[1][0]*a[0]+M[1][1]*a[1]+B[1]];export const miss=a=>Math.sqrt(-rew(mean(a)));
export const start=()=>({aim:AIM0.slice(),D:[],all:[],tries:0,W:null,J:null,log:[]});
export function generate(S,n,u){S.D=Array.from({length:n},()=>{const a=[S.aim[0]+SIG*u.normal(),S.aim[1]+SIG*u.normal()],s=world(a,u);return{a,s,r:rew(s)}});S.all.push(...S.D);S.tries+=n}
// Box 2. Policy gradient only adds up rewards. Model-based fits s' = f(a) by least squares on everything seen so far.
export function estimate(S,how){S.J=S.D.reduce((x,d)=>x+d.r,0)/S.D.length;if(how!=='model')return;const A=[[1e-3,0,0],[0,1e-3,0],[0,0,1e-3]],Y=[[0,0],[0,0],[0,0]];for(const{a,s}of S.all){const f=[a[0],a[1],1];for(let i=0;i<3;i++){for(let j=0;j<3;j++)A[i][j]+=f[i]*f[j];Y[i][0]+=f[i]*s[0];Y[i][1]+=f[i]*s[1]}}
  for(let i=0;i<3;i++){const p=A[i][i];for(let r=0;r<3;r++)if(r!==i){const k=A[r][i]/p;for(let c=0;c<3;c++)A[r][c]-=k*A[i][c];for(let c=0;c<2;c++)Y[r][c]-=k*Y[i][c]}}S.W=Y.map((y,i)=>y.map(v=>v/A[i][i]))}
// Box 3. Policy gradient: move the aim toward tries that did better than average. Model-based: backprop through f and r.
export function improve(S,how){const g=[0,0];if(how!=='model'){for(const{a,r}of S.D)for(const i of[0,1])g[i]+=(a[i]-S.aim[i])/(SIG*SIG)*(r-S.J)/S.D.length;const L=Math.hypot(...g),k=Math.min(.12,.35/(L||1));S.aim=S.aim.map((v,i)=>v+k*g[i])}
  else for(let it=0;it<25;it++){const s=[0,1].map(c=>S.aim[0]*S.W[0][c]+S.aim[1]*S.W[1][c]+S.W[2][c]),e=[2*(s[0]-G[0]),2*(s[1]-G[1])];S.aim=S.aim.map((v,i)=>v-.15*(S.W[i][0]*e[0]+S.W[i][1]*e[1]))}
  S.aim=S.aim.map((v,i)=>Math.max(-1.7,Math.min(1.7,v)));S.log.push([S.tries,miss(S.aim)])}
// Toy clock, in seconds. One real try takes 10 s. Fitting the small network takes 20 s, a gradient step 0.1 s.
export const COST={pg:[10,.01,.1],model:[10,20,2]};
