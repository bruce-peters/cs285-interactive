// Clip 4: one policy, two weights. The Gaussian aims at mu = M theta: weight 1 moves the aim sideways, weight 2 moves it back and forth, c times as far.
// The table and the task never change. Only c does, the units of weight 2.
export const SD=.4,START=[-.9,.55],GOAL=[.55,-.35],W=.75,LEAK=.35,R=.13; // R: length of a plain step in weight space
export const M=c=>[[1,LEAK*c],[0,c]];
export const aim=(c,d)=>{const m=M(c);return[START[0]+m[0][0]*d[0]+m[0][1]*d[1],START[1]+m[1][0]*d[0]+m[1][1]*d[1]]}; // d = theta - theta at the start
// average reward of the policy that aims at mu: a smooth hill around the goal
export const J=([x,z])=>Math.exp(-((x-GOAL[0])**2+(z-GOAL[1])**2)/(2*(W*W+SD*SD)))*W*W/(W*W+SD*SD);
const slope=mu=>{const v=W*W+SD*SD,j=J(mu);return[(GOAL[0]-mu[0])/v*j,(GOAL[1]-mu[1])/v*j]};
export const grad=(c,mu)=>{const m=M(c),s=slope(mu);return[m[0][0]*s[0]+m[1][0]*s[1],m[0][1]*s[0]+m[1][1]*s[1]]};
export const fisher=c=>{const m=M(c),q=(i,j)=>(m[0][i]*m[0][j]+m[1][i]*m[1][j])/SD**2;return[[q(0,0),q(0,1)],[q(0,1),q(1,1)]]}; // the same for every theta
export const inv=([[a,b],[,d]],g)=>{const k=a*d-b*b;return[(d*g[0]-b*g[1])/k,(a*g[1]-b*g[0])/k]};
export const kl=(c,d)=>{const F=fisher(c);return(F[0][0]*d[0]**2+2*F[0][1]*d[0]*d[1]+F[1][1]*d[1]**2)/2}; // exact here, because the width is fixed
export function plain(c,mu){const g=grad(c,mu),L=Math.hypot(...g)||1;return g.map(v=>v*R/L)}
export function natural(c,mu,eps){const g=grad(c,mu),x=inv(fisher(c),g),a=Math.sqrt(2*eps/(g[0]*x[0]+g[1]*x[1]||1e-30));return x.map(v=>v*a)}
export function walk(c,eps,mode,n){const P=[[0,0]];for(let i=0;i<n;i++){const d=P.at(-1),mu=aim(c,d),k=mode==='nat'?natural(c,mu,eps):plain(c,mu);P.push([d[0]+k[0],d[1]+k[1]])}return P}
