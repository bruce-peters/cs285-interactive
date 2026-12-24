// The gripper moves over the table in steps of 0.3, in one of 8 directions. A wall with one opening at the front blocks the middle.
// Reaching the tray pays 1 and ends the run. The learner never sees these rules, only recorded transitions (s, a, r, s').
export const BX=1.8,BZ=1.1,TRAY=[1.4,-.6],R=.24,START=[-1.4,-.6],WALL={x:0,w:.09,z:.4},STEP=.3,DIRS=Array.from({length:8},(_,k)=>[Math.cos(k*Math.PI/4),Math.sin(k*Math.PI/4)]);
export const inTray=(x,z)=>Math.hypot(x-TRAY[0],z-TRAY[1])<R;
const blocked=(x,z,nx,nz)=>((x<0)!==(nx<0)||Math.abs(nx-WALL.x)<WALL.w)&&(z<WALL.z||nz<WALL.z);
// Pushing into the wall slides along it.
export function world(x,z,a,noise=0,u){let nx=x+STEP*DIRS[a][0]+(noise?noise*u.normal():0),nz=z+STEP*DIRS[a][1]+(noise?noise*u.normal():0);nx=Math.max(-BX,Math.min(BX,nx));nz=Math.max(-BZ,Math.min(BZ,nz));
  if(blocked(x,z,nx,nz)){if(!blocked(x,z,x,nz))nx=x;else if(!blocked(x,z,nx,z))nz=z;else{nx=x;nz=z}}const end=inTray(nx,nz);return{x:nx,z:nz,r:end?1:0,end}}
// Short runs of a policy that moves at random. Each starts somewhere else and lasts 8 steps.
export function collect(n,u){const D=[];let x,z,t=8;while(D.length<n){if(t>=8){do{x=-BX+2*BX*u();z=-BZ+2*BZ*u()}while(Math.abs(x)<.12||inTray(x,z));t=0}const a=Math.floor(8*u()),s=world(x,z,a,.03,u);D.push({x,z,a,r:s.r,end:s.end,x2:s.x,z2:s.z,t});x=s.x;z=s.z;t=s.end?8:t+1}return D}
// Regression: Q(s,a) is a distance-weighted average of the targets of nearby transitions with the same action. PULL drags the answer toward 0 where data is thin.
const WIDTH=.1,FAR=.3,PULL=.3;const side=x=>x<0;
const cell=(x,z)=>Math.floor((x+3)/FAR)*100+Math.floor((z+3)/FAR);
export function index(D){const C=new Map();D.forEach((d,i)=>{const k=cell(d.x,d.z);C.has(k)?C.get(k).push(i):C.set(k,[i])});return C}
export function weights(D,pts,C=index(D)){return pts.map(([x,z])=>{const w=Array.from({length:8},()=>[]),s=new Float64Array(8),c=cell(x,z);
  for(const dx of[-100,0,100])for(const dz of[-1,0,1])for(const i of C.get(c+dx+dz)??[]){const d=D[i],e=(d.x-x)**2+(d.z-z)**2;if(e<FAR*FAR&&(side(d.x)===side(x)||Math.min(d.z,z)>.4)){const k=Math.exp(-e/(2*WIDTH*WIDTH));w[d.a].push(i,k);s[d.a]+=k}}
  return w.map((v,a)=>{for(let j=1;j<v.length;j+=2)v[j]/=s[a]+PULL;return Float64Array.from(v)})})}
const look=(W,y)=>W.map(w=>{let s=0;for(let j=0;j<w.length;j+=2)s+=w[j+1]*y[w[j]];return s});
export class FQI{constructor(D,g){this.D=D;this.g=g;this.y=D.map(()=>0);this.k=0;this.C=index(D);this.W=weights(D,D.map(d=>[d.x2,d.z2]),this.C)}
  // One iteration: new targets from the current Q, then refit (the refit is the averaging inside look).
  step(){this.y=this.D.map((d,i)=>d.r+(d.end?0:this.g*Math.max(...look(this.W[i],this.y))));this.k++;return this}
  q(W){return look(W,this.y)}
  drive([x,z],max=60){const P=[[x,z]];for(let t=0;t<max;t++){const q=this.q(weights(this.D,[[x,z]],this.C)[0]),m=Math.max(...q);if(m<=0)return{P,ok:false,why:'no value here'};const s=world(x,z,q.indexOf(m));if(s.x===x&&s.z===z)return{P,ok:false,why:'stuck'};x=s.x;z=s.z;P.push([x,z]);if(s.end)return{P,ok:true}}return{P,ok:false,why:'loops'}}}
// Share of 40 start positions from which the learned policy reaches the tray.
export const STARTS=[];for(let i=0;i<8;i++)for(let j=0;j<5;j++){const x=-1.6+i*3.2/7,z=-.9+j*.45;if(!inTray(x,z))STARTS.push([x,z])}
export const reach=F=>STARTS.filter(s=>F.drive(s,40).ok).length/STARTS.length;
