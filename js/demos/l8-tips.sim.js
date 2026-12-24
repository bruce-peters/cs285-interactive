// Clip 6: eight copies of one small DQN that differ only in the random seed. A gripper on a rail, a small bin near the start and a big one far away.
import {Net,bump,best} from './l8-net.sim.js';
export const T=4000,EP=30,GAMMA=.95,START=0,SMALL=.3,SPIKE=30,B=16,LR=.1,SEEDS=8,EVERY=80;
const pay=s=>bump(s,.75,.15)+SMALL*bump(s,-.6,.15),move=(s,a)=>Math.max(-1,Math.min(1,s+(a?.1:-.1)));
export const eps=(how,t)=>how==='low'?.05:how==='high'?.5:Math.max(.05,1-t/(T/2)*.95);
export const slope=(e,d)=>d&&Math.abs(e)>d?d*Math.sign(e):e;            // derivative of the loss: Huber if d>0, squared if d=0
export const score=net=>{let s=START,R=0;for(let t=0;t<EP;t++){const q=net.f([s]);s=move(s,q[1]>q[0]);R+=pay(s)}return R/TOP};
const TOP=(()=>{const n=Math.ceil((.65-START)/.1-1e-9);let R=0,s=START;for(let t=0;t<EP;t++){s=move(s,t<n+1||s<.75);R+=pay(s)}return R})();
export class Seed{
  constructor(rng,seed){this.u=rng(seed);this.net=new Net(1,24,2,this.u,1.5);this.old=new Net(1,24,2,this.u,1.5);this.old.w.set(this.net.w);this.memo=new Map();this.buf=[];this.s=START;this.t=0;this.got=0;this.hist=[score(this.net)]}
  // the copy's best value at s, computed once per copy
  ahead(s){let v=this.memo.get(s);if(v===undefined)this.memo.set(s,v=best(this.old.f([s])));return v}
  step({how,delta,glitch}){const{u,net,old,buf}=this,q=net.f([this.s]),a=u()<eps(how,this.t)?+(u()<.5):+(q[1]>q[0]),s2=move(this.s,a),r=pay(s2);this.got+=r;
    buf.push([this.s,a,u()<glitch?r+(u()<.5?-SPIKE:SPIKE):r,s2]);this.t++;this.s=this.t%EP?s2:START;
    if(this.t>B){for(let k=0;k<B;k++){const[s,a,r,n]=buf[Math.floor(u()*buf.length)],y=r+GAMMA*this.ahead(n);net.back([s],a,slope(net.f([s])[a]-y,delta)/B)}net.sgd(LR)}
    if(this.t%50===0){old.w.set(net.w);this.memo.clear()}if(this.t%EVERY===0)this.hist.push(score(net))}}
export function trial(rng,first,p){const S=Array.from({length:SEEDS},(_,i)=>new Seed(rng,first+i));for(const s of S)while(s.t<T)s.step(p);return S.map(s=>({end:s.hist.slice(-10).reduce((a,b)=>a+b)/10,got:s.got/(T/EP)}))}
