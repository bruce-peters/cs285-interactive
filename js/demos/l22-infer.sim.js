// Meta-RL as inference. The task z is where a hidden hole is on the table. After each try the robot gets a reading, updates its
// belief p(z | tries so far) on a grid, and picks the next try. Scene units: 1 unit is 18.5 cm.
export const X=[-1.7,1.7],Z=[-1.05,1.05],NX=52,NZ=32,CM=18.5,HIT=.22,R=1.25,C0=[0,.75];
export const cell=(i,j)=>[X[0]+(X[1]-X[0])*(i+.5)/NX,Z[0]+(Z[1]-Z[0])*(j+.5)/NZ];
const PTS=[];for(let j=0;j<NZ;j++)for(let i=0;i<NX;i++)PTS.push(cell(i,j));
export const arc=z=>Math.hypot(z[0]-C0[0],z[1]-C0[1])-R;
// prior 'flat': the hole can be anywhere. 'arc': on earlier fixtures it was always near this half circle, so that is the learned prior.
export function prior(kind){const p=PTS.map(q=>kind==='flat'?1:q[1]>C0[1]?0:Math.exp(-(arc(q)**2)/(2*.06**2)));return norm(p)}
const norm=p=>{let s=0;for(const v of p)s+=v;return p.map(v=>v/s)};
// What the robot reads after trying x. 'dist': distance to the hole plus noise. 'hit': 1 if within 4 cm, else 0, always right.
export const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
export const read=(sensor,x,z,sig,u)=>sensor==='hit'?(dist(x,z)<HIT?1:0):dist(x,z)+sig*u.normal();
export const like=(sensor,r,x,z,sig)=>sensor==='hit'?((dist(x,z)<HIT?1:0)===r?1:1e-9):Math.exp(-((r-dist(x,z))**2)/(2*sig*sig));
export const update=(p,sensor,r,x,sig)=>norm(p.map((v,i)=>v*like(sensor,r,x,PTS[i],sig)));
export const sample=(p,u)=>{let r=u();for(let i=0;i<p.length;i++)if((r-=p[i])<0)return PTS[i];return PTS[p.length-1]};
export const mean=p=>{let a=0,b=0;p.forEach((v,i)=>{a+=v*PTS[i][0];b+=v*PTS[i][1]});return[a,b]};
export const bits=p=>{let h=0;for(const v of p)if(v>0)h-=v*Math.log2(v);return h};
export const newTask=(kind,u)=>{if(kind==='flat')return[X[0]+.1+u()*(X[1]-X[0]-.2),Z[0]+.1+u()*(Z[1]-Z[0]-.2)];const a=Math.PI*(.08+.84*u());return[C0[0]+R*Math.cos(a),C0[1]-R*Math.sin(a)]};
// Try until within 4 cm of the hole. how: 'sample' (posterior sampling), 'mean' (go to the average guess), 'none' (draw from the prior every time)
export function hunt({kind='flat',sensor='dist',how='sample',sig=.1,task=kind,max=40},u,z=newTask(task,u)){const p0=prior(kind);let p=p0;const T=[];for(let k=0;k<max;k++){const x=how==='mean'?mean(p):sample(how==='none'?p0:p,u),r=read(sensor,x,z,sig,u);p=update(p,sensor,r,x,sig);T.push({x,r,p});if(dist(x,z)<HIT)break}return{z,T,ok:dist(T.at(-1).x,z)<HIT}}
export function average(o,u,n=200){let s=0,f=0;for(let i=0;i<n;i++){const h=hunt(o,u);s+=h.T.length;f+=h.ok}return{tries:s/n,ok:f/n}}
