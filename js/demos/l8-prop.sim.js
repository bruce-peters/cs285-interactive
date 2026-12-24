// 2026 lecture 8: how long until a reward at the end of a corridor reaches the start, with target copies every N steps and n-step targets.
export const GAMMA=.95,LR=.01,BATCH=8;
export class Corridor{
  // D: moves from S to the +1 cell. The buffer already holds every move along the corridor.
  constructor(rng,{D,N,n,seed=1}){Object.assign(this,{D,N,n,u:rng(seed),t:0,copies:0,first:null,hist:[[0,0]]});this.v=new Float64Array(D+1);this.old=this.v.slice()}
  truth(s){return GAMMA**(this.D-1-s)}
  target(s){const{D,n,old}=this,left=D-s;return left<=n?GAMMA**(left-1):GAMMA**n*old[s+n]}
  step(){const{u,v,D}=this;for(let b=0;b<BATCH;b++){const s=Math.floor(u()*D);v[s]+=LR*(this.target(s)-v[s])}this.t++;if(this.t%this.N===0){this.old.set(v);this.copies++}
    if(this.first==null&&v[0]>.5*this.truth(0))this.first=this.t}
  run(k){for(let i=0;i<k;i++)this.step()}}
export const wait=(D,N,n)=>N*(Math.ceil(D/n)-1);     // gradient steps before S gets a target above zero
