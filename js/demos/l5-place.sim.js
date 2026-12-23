// Clip 1: a Gaussian policy over where to set a block down, theta = its mean (mx, mz). One action per run.
export const TRAY=[1.05,-.35],HIT=.55,WIDE=1.05,START=[-.95,.6];
export const reward=(x,z,kind)=>{const d2=(x-TRAY[0])**2+(z-TRAY[1])**2;return kind==='hit'?+(d2<HIT*HIT):Math.exp(-d2/(2*WIDE*WIDE))};
// N runs of the policy: [x, z, reward]
export const batch=(m,s,N,u,kind)=>Array.from({length:N},()=>{const x=m[0]+s*u.normal(),z=m[1]+s*u.normal();return[x,z,reward(x,z,kind)]});
export const average=B=>B.reduce((a,b)=>a+b[2],0)/B.length;
// (1/N) sum of grad log pi(a) * r, where grad log pi(a) = (a - mean) / sigma^2
export const gradient=(B,m,s)=>B.reduce((g,b)=>[g[0]+(b[0]-m[0])/(s*s)*b[2]/B.length,g[1]+(b[1]-m[1])/(s*s)*b[2]/B.length],[0,0]);
// What infinitely many samples would give, by integrating over the tray (hit) or in closed form (near).
export function truth(m,s,kind){const dx=TRAY[0]-m[0],dz=TRAY[1]-m[1];
  if(kind!=='hit'){const v=WIDE*WIDE+s*s,J=WIDE*WIDE/v*Math.exp(-(dx*dx+dz*dz)/(2*v));return{J,g:[J*dx/v,J*dz/v]}}
  let J=0,a=0,b=0;const R=24,A=48;for(let i=0;i<R;i++)for(let j=0;j<A;j++){const r=(i+.5)/R*HIT,t=(j+.5)/A*2*Math.PI,x=dx+r*Math.cos(t),z=dz+r*Math.sin(t),w=r*(HIT/R)*(2*Math.PI/A)*Math.exp(-(x*x+z*z)/(2*s*s))/(2*Math.PI*s*s);J+=w;a+=w*x/(s*s);b+=w*z/(s*s)}return{J,g:[a,b]}}
