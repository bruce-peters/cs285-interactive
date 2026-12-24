// Lecture 16, clip 1: clone the log, but let good grips count more.
import {THREE,C,rng,Arm,chart} from '../stage.js';import * as S from './l16-awr.sim.js';
const sx=x=>x*1.1,ZT=-.3,ZL=.55,LAM=[.02,.03,.05,.07,.1,.15,.2,.3,.5,.7,1,2,5];
export default function awr(st){
  st.table(4.6,3.2);const arm=new Arm(st);arm.grip=.02;const cyl=(r,a,b,c)=>{const m=st.mesh(new THREE.CylinderGeometry(r,r,b-a,24),c,[(a+b)/2,.1,ZT]);m.rotation.z=Math.PI/2};cyl(.05,sx(-1.5),sx(.42),0x8f979c);cyl(.085,sx(.42),sx(1),0x2f4858);cyl(.05,sx(1),sx(1.5),0x8f979c);
  st.label('handle',[sx(.7),.22,ZT]);const poles=st.group(),curve=st.group(),lb=st.label('',[0,.8,ZL]);st.label('logged grips: height = weight',[-1.1,.02,ZL+.55]);const lp=st.label('policy',[0,.6,ZL+.25]);
  const im=new THREE.InstancedMesh(new THREE.SphereGeometry(.028,10,8),new THREE.MeshStandardMaterial({color:C.ink}),200);im.frustumCulled=false;st.scene.add(im);const M=new THREE.Matrix4();let r;const u=rng(5);
  const next=()=>{let z=u()/S.dx,i=0;for(;i<S.NG-1&&(z-=r.p[i])>0;i++);const x=sx(S.xs[i]);return[[x,.75,ZT],[x,.15,ZT],[x,.15,ZT],[x,.75,ZT]]};
  const cache=new Map();
  return{
    controls:[{id:'l',label:'λ, how much bad grips still count',min:0,max:LAM.length-1,step:1,value:LAM.length-1,fmt:v=>LAM[v]},{id:'n',label:'Logged grips',min:20,max:200,step:20,value:60},{id:'seed',label:'Another log',min:1,max:8,step:1,value:2,fmt:v=>'no. '+v},{id:'q',type:'toggle',label:'Advantage from a critic, not from the raw result',value:false}],
    steps:[
      {text:'60 logged grips along a tool (black). Most are in the wrong place. The best spot is the handle. Each grip has a result with luck in it. $\\lambda$ is large here, so every grip counts the same. This is plain cloning.',set:{l:12,n:60,seed:2,q:false}},
      {text:'Each grip now counts $e^{A/\\lambda}$ times, where $A$ is how much better it was than average. The policy (red) is still a cloning fit. Twice as many of its grips are now on the handle, and nobody asked for $\\pi_\\beta$. The peak on the left is a poor grip that got lucky.',set:{l:7,n:60,seed:2,q:false}},
      {text:'Make $\\lambda$ very small and one single grip has all the weight. In this log it was a lucky one, in a bad spot. The policy copies it, and its real reward is worse than at $\\lambda=0.1$.',set:{l:0,n:60,seed:2,q:false}},
      {text:'Now let a critic judge. It is a smooth fit over all 60 results, so one lucky grip cannot fool it. The same small $\\lambda$ now picks the handle. This is the difference between AWR (raw results) and AWAC (critic).',set:{l:0,n:60,seed:2,q:true}},
      {text:'A critic is not a cure for everything. Look at logs 1 to 8 with 20 grips each: sometimes the critic is wrong as well, because there is too little data near the handle.',set:{l:2,n:20,seed:4,q:true}},
      {text:'Your turn. Use raw results and log 5. Which $\\lambda$ gives the best real reward? Then take 200 grips. Can you go lower with $\\lambda$ now?',set:{l:9,n:60,seed:5,q:false}}],
    update(p){const k=p.n+'|'+p.seed;if(!cache.has(k)){const D=S.logs(+p.n,rng(+p.seed));cache.set(k,{D,Q:S.critic(D)})}const{D,Q}=cache.get(k),W=S.weights(D,LAM[p.l],p.q?Q:null),pi=S.policy(D,W.w);r={D,Q,W,p:pi,get:S.value(pi),clone:S.value(S.policy(D,D.map(()=>1/D.length))),top:W.w.indexOf(Math.max(...W.w))};
      const mx=Math.max(...W.w),H=w=>.05+1.0*Math.min(1,w*D.length/12);poles.wipe();im.count=D.length;D.forEach((d,i)=>{const z=ZL+((i*7)%5-2)*.05,h=H(W.w[i]);im.setMatrixAt(i,M.makeTranslation(sx(d.x),h,z));if(h>.09)st.line([[sx(d.x),0,z],[sx(d.x),h,z]],{width:2,parent:poles})});im.instanceMatrix.needsUpdate=true;
      lb.text(`this grip has ${Math.round(mx*100)}% of the weight`);lb.on=mx>.08;lb.pos.set(sx(D[r.top].x),H(mx)+.12,ZL);const pm=Math.max(...pi);curve.wipe();st.line(S.xs.map((x,i)=>[sx(x),.02+pi[i]/pm*.45,ZL+.3]),{color:C.red,width:6,parent:curve});lp.pos.set(sx(S.xs[pi.indexOf(pm)]),.6,ZL+.3);arm.play(next(),{pause:.3,next})},
    frame(dt){arm.drive(dt)},
    live(p){const i=r.top,A=r.W.A[i],l=LAM[p.l],R=Math.exp(Math.min(700,(A)/l));return{big:[[r.get.toFixed(2),'real reward of the policy',r.get<r.clone],[r.clone.toFixed(2),'plain cloning'],[r.W.ess.toFixed(0)+' of '+r.D.length,'grips that really count',r.W.ess<3]],
      tex:String.raw`\max_\pi\sum_i e^{A_i/${l}}\log\pi(a_i)\qquad\text{best grip: }A=${A.toFixed(2)}\Rightarrow e^{${A.toFixed(2)}/${l}}=${R>=1e4?String.raw`10^{${(A/l/Math.LN10).toFixed(0)}}`:R.toFixed(1)}`}},
    plotLabel:'Results along the tool',
    plot(svg,p){const y=[-.8,1.6];chart(svg,{x:[S.LO,S.HI],y,xl:'where the hand grips',yl:'reward',mark:r.D[r.top].x,series:[{pts:S.xs.map(x=>[x,S.real(x)]),color:'currentColor',label:'true average'},...(p.q?[{pts:S.xs.map(x=>[x,Math.max(-.8,r.Q(x))]),color:'var(--red)',label:'critic'}]:[])]})}}}
awr.view={eye:[.9,4.4,5.9],look:[0,.75,-.4]};
