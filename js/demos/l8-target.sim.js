// Clip 2: Q-learning with a target network. Batches are drawn evenly, so the only thing that differs is how the target is updated.
import {Net,rail,bump,best} from './l8-net.sim.js';
export const T=3000,B=16,W=rail(.95,s=>bump(s,.4,.2));
export class Run{
  // soft=false: copy every N steps. soft=true: Polyak with tau = 1-1/N.
  constructor(rng,{N,soft,lr,seed=1}){Object.assign(this,{N,soft,lr,u:rng(seed),t:0,copies:0,since:0});this.net=new Net(1,24,2,this.u,1.5);this.old=new Net(1,24,2,this.u,1.5);this.old.w.set(this.net.w);this.err=[[0,this.error()]]}
  step(){const{u,net,old}=this;for(let k=0;k<B;k++){const s=2*u()-1,a=u()<.5?0:1,s2=W.move(s,a),q=old.f([s2]),y=W.reward(s2)+W.gamma*best(q);net.back([s],a,(net.f([s])[a]-y)/B)}
    net.adam(this.lr);this.t++;this.since++;
    if(this.soft){const tau=1-1/this.N;for(let i=0;i<net.n;i++)old.w[i]=tau*old.w[i]+(1-tau)*net.w[i]}else if(this.since>=this.N){old.w.set(net.w);this.copies++;this.since=0}
    if(this.t%20===0)this.err.push([this.t,this.error()])}
  value(net,s){return best(net.f([s]))}
  // the number the current network is being pulled toward at s, for the better action
  goal(s){return Math.max(...[0,1].map(a=>{const s2=W.move(s,a);return W.reward(s2)+W.gamma*this.value(this.old,s2)}))}
  error(){let e=0;W.S.forEach((s,i)=>e+=(this.value(this.net,s)-W.V[i])**2);return Math.sqrt(e/W.S.length)}
  // average and worst error over the last 1,000 steps so far
  late(){const z=this.err.slice(-50).map(e=>e[1]);return{avg:z.reduce((a,b)=>a+b,0)/z.length,peak:Math.max(...z)}}
  finish(){while(this.t<T)this.step();return this}}
// one whole run, for the claims test
export function trial(rng,p){const r=new Run(rng,p).finish();return{...r.late(),err:r.err,copies:r.copies}}
