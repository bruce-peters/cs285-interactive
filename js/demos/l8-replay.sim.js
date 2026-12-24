// Clip 1: Q-learning on a rail with two bins. The arm works in one area for a while, then moves to another.
import {Net,rail,bump,best} from './l8-net.sim.js';
export const LR=.15,AREAS=[-.75,-.25,.25,.75],W=rail(.8,s=>bump(s,.6,.2)+.7*bump(s,-.6,.2));
export class Learner{
  constructor(rng,seed=1){this.u=rng(seed);this.net=new Net(1,24,2,this.u);this.t=0;this.buf=[];this.head=0;this.now=[];this.batch=[];this.arms=[...Array(8)].map((_,i)=>{const a=AREAS[(i+2)%4];return{s:a,area:a,left:i*.125}})}
  // src: 'last' (this step only), 'arms' (8 arms, one step each) or 'buffer' (B random old steps out of the last cap). L: steps before an arm changes area.
  step({src,B=32,cap=3000,L=600}){const{u,net,arms}=this,n=src==='arms'?8:1;this.now=[];
    for(let i=0;i<n;i++){const m=arms[i];m.left-=1/L;if(m.left<=0){m.left=1;let a;do a=AREAS[Math.floor(u()*4)];while(a===m.area);m.area=a}
      const p=.5-Math.max(-.45,Math.min(.45,(m.s-m.area)*1.4)),a=u()<p?1:0,s2=W.move(m.s,a);this.now.push([m.s,a,W.reward(s2),s2]);m.s=s2}
    if(this.buf.length>cap){this.buf=[...this.buf.slice(this.head),...this.buf.slice(0,this.head)].slice(-cap);this.head=0}
    if(this.buf.length<cap){if(this.head){this.buf=[...this.buf.slice(this.head),...this.buf.slice(0,this.head)];this.head=0}this.buf.push(this.now[0])}else{this.buf[this.head]=this.now[0];this.head=(this.head+1)%cap}
    this.batch=src==='buffer'?Array.from({length:B},()=>this.buf[Math.floor(u()*this.buf.length)]):this.now;
    for(const[s,a,r,s2]of this.batch){const q=net.f([s2]),y=r+W.gamma*best(q);net.back([s],a,(net.f([s])[a]-y)/this.batch.length)}
    net.sgd(LR);this.t++}
  value(s){return best(this.net.f([s]))}
  error(){let e=0;W.S.forEach((s,i)=>e+=(this.value(s)-W.V[i])**2);return Math.sqrt(e/W.S.length)}}
// average error over the last part of a fresh run
export function trial(rng,seed,p,T=8000,from=4000){const l=new Learner(rng,seed);let e=0,n=0;for(let t=0;t<T;t++){l.step(p);if(t>=from&&t%20===0){e+=l.error();n++}}return e/n}
