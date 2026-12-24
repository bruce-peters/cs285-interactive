// Online actor-critic on a small grid. Reaching the tray pays 1 and ends the run. Nothing else pays. Tables stand in for the two networks.
export const NX=8,NZ=5,START=[0,4],TRAY=[7,1],WALL=[[3,1],[3,2],[3,3],[3,4],[5,0],[5,1]],MOVES=[[1,0],[-1,0],[0,-1],[0,1]],LIMIT=300;
const id=(i,j)=>j*NX+i,W=new Set(WALL.map(w=>id(...w))),G=id(...TRAY);
export const isWall=(i,j)=>W.has(id(i,j)),isTray=(i,j)=>id(i,j)===G;
export const step=(s,a)=>{const i=s%NX+MOVES[a][0],j=(s/NX|0)+MOVES[a][1];return i<0||j<0||i>=NX||j>=NZ||W.has(id(i,j))?s:id(i,j)};
export const best=(()=>{const D=new Array(NX*NZ).fill(99);D[G]=0;for(let k=0;k<60;k++)for(let s=0;s<D.length;s++)if(s!==G&&!W.has(s))D[s]=Math.min(...[0,1,2,3].map(a=>1+D[step(s,a)]));return D[id(...START)]})();
export class Learner{
  constructor(u){this.u=u;this.V=new Float64Array(NX*NZ);this.H=Array.from({length:NX*NZ},()=>[0,0,0,0]);this.s=id(...START);this.t=0;this.steps=0;this.runs=[];this.last=null}
  pi(s){const h=this.H[s],m=Math.max(...h),e=h.map(x=>Math.exp(x-m)),z=e.reduce((a,b)=>a+b);return e.map(x=>x/z)}
  // One pass of the five steps on the slide.
  go({g=.95,av=.1,ap=.3,frozen=false}){const{s,V}=this,p=this.pi(s);let q=this.u(),a=0;while(a<3&&(q-=p[a])>0)a++;           // 1. act
    const n=step(s,a),end=n===G,r=end?1:0,old=V[s],y=r+(end?0:g*V[n]);                                                      //    get (s, a, s', r)
    if(!frozen)V[s]+=av*(y-old);                                                                                            // 2. move the critic toward r + gamma V(s')
    const A=y-old;for(let b=0;b<4;b++)this.H[s][b]+=ap*A*((b===a)-p[b]);                                                    // 3 to 5. advantage, gradient, step
    this.last={s,a,n,r,end,vs:old,vn:end?0:V[n],y,A,p:p[a],p2:this.pi(s)[a]};this.steps++;this.t++;this.s=n;
    if(end||this.t>=LIMIT){this.runs.push(this.t);this.s=id(...START);this.t=0}return this.last}
}
export const mean=(a,n=30)=>{const b=a.slice(-n);return b.length?b.reduce((x,y)=>x+y,0)/b.length:null};
