// Lecture 18, 2026 page: diffusion as a VAE with K layers. Back = pure noise, front = the action. Each layer is one bell-curve step.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp,ball} from '../kit.js';
import {model,qk,q0,chain,grid,H,L} from './l18-layers.sim.js';
const X=a=>a*1.25,Z0=1.35,Z1=-1.75,ZK=(k,K)=>Z0+(Z1-Z0)*k/K,HT=.62,W=2.1,cache=new Map(),get=K=>{if(!cache.has(K))cache.set(K,model(K));return cache.get(K)};
export const KS=[1,2,3,4,6,8,12,16,24];
export default function layers(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(5.5,.06,4.6),0xc6caca,[0,-.05,.1]);fl.castShadow=false;
  const sf=surface(st,{x:[X(-W),X(W)],z:[Z1,Z0],n:84}),front=st.group(),paths=st.group();
  const mg=st.mug(0,Z0+.42);mg.scale?.setScalar(.8);
  st.label('noise: plain bell curve',[X(-1.5),.38,Z1]);st.label('the action',[X(1.62),.12,Z0+.2]);const lb=st.label('demos',[X(-.75)-.42,1.0,Z0+.03]);
  const b=ball(st,[0,-5,0],{color:C.yellow,r:.07});let M=null,run=null,u=rng(3),ends=[],p={},sig='',fill=0;
  const at=(R,a,k)=>{const f=Math.max(0,Math.min(grid.length-1.001,(a+L)/H)),i=Math.floor(f),l=Math.max(0,Math.min(M.K,k)),j=Math.min(M.K-1,Math.floor(l)),t=l-j,v=q=>R[q][i]*(1-f+i)+R[q][i+1]*(f-i);return v(j)*(1-t)+v(j+1)*t};
  const paint=()=>{const R=p.show==='q'?Array.from({length:M.K+1},(_,k)=>grid.map(a=>qk(a,k,M.K))):M.layers;const to=p.show==='q'?0x5d6468:C.red;
    sf.set((x,z)=>HT*Math.min(1.7,at(R,x/1.25,(Z0-z)/(Z0-Z1)*M.K)),(x,z,h)=>ramp(h/(HT*1.4),to));M.R=R;
    front.wipe();const xs=[];for(let a=-W;a<=W;a+=.03)xs.push(a);st.line(xs.map(a=>[X(a),HT*Math.min(1.7,q0(a))+.01,Z0+.03]),{width:3.5,parent:front});for(let k=0;k<=M.K;k++)st.line(xs.filter((_,i)=>i%3===0).map(a=>[X(a),HT*Math.min(1.7,at(R,a,k))+.012,ZK(k,M.K)]),{width:M.K>10?1:1.6,opacity:.45,parent:front})};
  const way=c=>c.map((a,i)=>{const k=M.K-i;return[X(Math.max(-W,Math.min(W,a))),HT*Math.min(1.7,at(M.R,a,k))+.05,ZK(k,M.K)]});
  const start=()=>{const c=chain(M,u);run={w:way(c),t:0,a:c.at(-1)}};
  const land=a=>{ends.push(a);const hit=Math.abs(a)<.35;const d=new THREE.Mesh(new THREE.SphereGeometry(.045,12,8),new THREE.MeshStandardMaterial({color:hit?0x55595c:C.yellow}));d.position.set(X(Math.max(-W,Math.min(W,a))),.045,Z0+.2+.05*(ends.length%7));paths.add(d)};
  return{
    controls:[{id:'K',label:'Layers of noise, K',min:0,max:KS.length-1,step:1,value:0,fmt:v=>KS[v]},{id:'show',type:'choice',label:'Surface shows',value:'p',options:[['p','Model p: noise to action'],['q','Fixed q: action to noise']]},
      {id:'one',type:'button',go:1,label:'Draw an action',disabled:()=>!!run,run(){if(!run)start()}},{id:'many',type:'button',label:'Draw 50',run(){for(let i=0;i<50;i++)land(chain(M,u).at(-1));ui.refresh()}}],
    steps:[
      {text:'Demos pass a mug on the left or on the right (black curve in front). $q$ is the encoder, and nobody trains it. It adds a little noise per layer, from front to back, until a plain bell is left. Follow the two ridges to the back wall and see them melt together.',set:{K:5,show:'q'}},
      {text:'Now the model $p$, from back to front. It starts from noise and has one layer: a single bell-curve step has to turn noise into an action. One bell cannot have two humps, so it sits in the middle. About 1 in 3 actions hit the mug. Press <b>Draw 50</b>.',set:{K:0,show:'p'}},
      {text:'Eight layers. Every step is still one bell curve, but each step is small, and its centre depends on where the ball is now. So a ball drifts to one side and stays there. Press <b>Draw an action</b> and watch it choose.',set:{K:5,show:'p'}},
      {text:'Look at the two scores. Add up the KL of every layer and take it off the best possible score: that is the bound. The true score is always at least as good. More layers close both gaps, and that costs one network call per layer.',set:{K:3,show:'p'}},
      {text:'Your turn. How few layers bring the mug hits under 3%? How many do you need before the bound is within 0.1 of the best possible score? The chart shows all of them.',set:{K:2,show:'p'}}],
    update(q){p=q;const K=KS[+q.K],s=K+q.show;if(s===sig)return;const nk=!M||M.K!==K;sig=s;M=get(K);if(nk){run=null;b.position.y=-5;ends=[];paths.wipe();u=rng(3)}paint()},
    frame(dt){if(run){const n=run.w.length-1;run.t+=dt*Math.max(n/2.2,1.2);const i=Math.min(n-1,Math.floor(run.t)),f=Math.min(1,run.t-i),A=run.w[i],B=run.w[i+1];b.position.set(...A.map((v,j)=>v+(B[j]-v)*f));if(run.t>=n){land(run.a);run=null;ui.refresh()}}
      if((fill+=dt)>.15){fill=0;const k=KS.find(k=>!cache.has(k));if(k){get(k);ui.refresh()}}},
    live(){const hit=ends.filter(a=>Math.abs(a)<.35).length,f=v=>v.toFixed(2);return{big:[[(M.mug*100).toFixed(M.mug<.1?1:0)+'%','of actions hit the mug, computed exactly',M.mug>.05],[f(M.bound),'the bound, averaged over demos'],[f(M.ll),'true average log p(a₀)'],[ends.length?`${hit} of ${ends.length}`:'none yet','of your draws hit the mug',ends.length>0&&hit/ends.length>.05]],
      tex:String.raw`\begin{aligned}\text{bound}&=\underbrace{${f(M.best)}}_{\text{best possible}}-\underbrace{${f(M.best-M.bound)}}_{\text{KL over all layers}}=${f(M.bound)}\\ \text{true}&=\mathbb E_{\text{demos}}[\log p(a_0)]=${f(M.ll)}\;\ge\;${f(M.bound)}\end{aligned}`,note:'Best possible is the score the demo curve gives to its own points. No model can beat it.'}},
    plotLabel:'Average log-likelihood of the demos, against the number of layers K',
    plot(svg){const R=KS.filter(k=>cache.has(k)).map(get);if(R.length<2)return void(svg.innerHTML='');chart(svg,{x:[1,24],y:[-1.3,.1],xl:'layers K',yl:'nats',mark:M.K,series:[{pts:[[1,M.best],[24,M.best]],color:'light-dark(#8a7400,#e0bf2e)',label:'best',dash:1},{pts:R.map(m=>[m.K,m.ll]),color:'currentColor',label:'true',dots:1},{pts:R.map(m=>[m.K,m.bound]),color:'var(--red)',label:'bound',dots:1}]})}}}
layers.view={eye:[-1.6,3.4,5.2],look:[.05,-.02,0]};
