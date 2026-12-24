// Clip 1: REINFORCE on "where should the arm set the block down". theta is the mean of the red circle.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {arrow,ball,ramp,every} from '../kit.js';
import {TRAY,HIT,START,batch,average,gradient,truth} from './l5-place.sim.js';
const AL=1,LONG=3.4,Y=.02,PARK=[-.3,1.15,-1.45];
export default function place(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.016;
  const block=new THREE.Mesh(new THREE.BoxGeometry(.17,.17,.17),new THREE.MeshStandardMaterial({color:0x4f6472,roughness:.5}));block.castShadow=true;st.scene.add(block);
  const rim=st.mesh(new THREE.TorusGeometry(HIT,.03,12,64),C.yellow,[TRAY[0],.02,TRAY[1]]);rim.rotation.x=-Math.PI/2;
  const ring=st.mesh(new THREE.TorusGeometry(1,.012,8,72),C.red,[0,Y,0]);ring.rotation.x=-Math.PI/2;
  const mean=ball(st,[0,.05,0],{r:.06}),pulls=st.group(),trail=st.group(),est=arrow(st,[0,0,0],[0,0,1],{color:C.red,r:.032}),tru=arrow(st,[0,0,0],[0,0,1],{color:C.ink,r:.032});
  const discs=new THREE.InstancedMesh(new THREE.CylinderGeometry(.045,.045,.02,18),new THREE.MeshStandardMaterial({roughness:.6}),200),M=new THREE.Matrix4(),K=new THREE.Color();discs.receiveShadow=true;discs.frustumCulled=false;st.scene.add(discs);
  st.label('tray',[TRAY[0]+.1,.05,TRAY[1]+HIT+.14]);const lm=st.label('μ',[0,0,0]);
  let m=[...START],B=[],g=[0,0],t=null,hist=[],n=0,seed=3,left=0,cur=null;
  const reset=(at=START,sd=3,auto=0)=>{m=[...at];hist=[];n=0;seed=sd;left=auto};
  function sample(p){cur=p;const s=+p.s;B=batch(m,s,+p.N,rng(seed*97+n),p.kind);g=gradient(B,m,s);t=truth(m,s,p.kind);hist[n]=t.J;draw(p,s)}
  function draw(p,s){pulls.wipe();if(!n)trail.wipe();
    const on=B.filter(([x,z])=>Math.abs(x)<2.15&&z<1.4&&z>-2),w=[[],[],[]];discs.count=on.length;
    on.forEach(([x,z,r],i)=>{discs.setMatrixAt(i,M.makeTranslation(x,.015,z));discs.setColorAt(i,K.setRGB(...ramp(r)));if(r>.02&&!(p.plain&&!n))w[r<.25?0:r<.6?1:2].push([m[0],.03,m[1]],[x,.03,z])});discs.instanceMatrix.needsUpdate=true;if(discs.instanceColor)discs.instanceColor.needsUpdate=true;
    w.forEach((P,i)=>P.length&&st.line(P,{color:C.yellow,width:[2,3.5,5][i],opacity:+p.N>60?.3:.95,parent:pulls}));
    mean.position.set(m[0],.05,m[1]);ring.position.set(m[0],Y,m[1]);ring.scale.set(s,s,1);lm.pos.set(m[0]-.27,.05,m[1]+.1);
    const tip=(v,y)=>{const k=LONG*Math.min(1,1.3/(Math.hypot(...v)*LONG||1));return[[m[0],y,m[1]],[m[0]+v[0]*k,y,m[1]+v[1]*k]]};est.move(...tip(p.plain&&!n?[0,0]:g,.12));tru.move(...tip(p.plain&&!n?[0,0]:t.g,.08));
    // the arm tries a few of the runs, then gets out of the way
    if(!arm.job||arm.job.done||!n){const q=B.filter(q=>Math.abs(q[0])<1.8&&Math.abs(q[1])<1.1).slice(0,4);arm.play([...q.flatMap(([x,z])=>[[x,.45,z],[x,.12,z],[x,.45,z]]),PARK],{once:true})}}
  function step(){const p=cur,o=[...m];m=[Math.max(-1.7,Math.min(1.7,m[0]+AL*g[0])),Math.max(-1.1,Math.min(1.1,m[1]+AL*g[1]))];st.line([[o[0],.035,o[1]],[m[0],.035,m[1]]],{color:C.red,width:4,parent:trail});n++;sample(p)}
  const tick=every(.22,()=>{if(left>0){left--;step();ui.refresh()}});
  return{
    controls:[{id:'kind',type:'choice',label:'Reward',value:'near',options:[['near','Reward: closer is better'],['hit','Reward: 1 in the tray, else 0']]},{id:'N',label:'Runs per estimate, N',min:2,max:200,step:1,value:20},{id:'s',label:'Policy width, σ',min:.2,max:1.1,step:.05,value:.5,fmt:v=>(+v).toFixed(2)},
      {id:'go',type:'button',go:1,label:'Take 20 steps',run:()=>{left=20}}],
    steps:[
      {text:'The policy picks where to set the block down: a random spot around $\\mu$ (red dot), with width $\\sigma$ (red circle). Each disc is one run. A yellower disc scored more. The average score of the $N$ runs is our estimate of $J(\\theta)$. Drag <b>N</b> and watch it settle near the true value.',set:{kind:'near',N:20,s:.5,plain:true},run:()=>reset()},
      {text:'Which way should $\\mu$ move? Each run pulls $\\mu$ toward itself, as hard as its reward (yellow lines). The average pull is the red arrow: our gradient estimate. Black is the true gradient. With 5 runs, red is typically about 30° off, sometimes far more.',set:{kind:'near',N:5,s:.5,plain:false},run:()=>reset(START,21)},
      {text:'With 200 runs the two arrows agree. Look at what we used: the spots we tried and their scores. Nobody gave the arm a formula for the reward or for how the block lands.',set:{kind:'near',N:200,s:.5,plain:false},run:()=>reset()},
      {text:'Now the whole loop: run the policy, estimate the gradient, step, repeat. That is REINFORCE. The red trail is $\\mu$ moving over 20 steps, and the chart shows the true average reward climbing.',set:{kind:'near',N:20,s:.5,plain:false},run:()=>reset(START,3,20)},
      {text:'Now a camera only says 1 (in the tray) or 0. This reward is flat everywhere, so its own slope is zero and you could not follow it. The policy gradient still points to the tray, because it asks which <i>actions</i> scored, not how the reward slopes.',set:{kind:'hit',N:60,s:.5,plain:false},run:()=>reset([.35,.15],5)},
      {text:'Your turn. Same 0 or 1 reward, but starting far away with a narrow policy. Every run scores 0, so the estimate is exactly zero and no step helps. Find a width and a number of runs that get $\\mu$ into the tray.',set:{kind:'hit',N:20,s:.3,plain:false},run:()=>reset(START,4)}],
    update(p){sample(p)},
    frame(dt){tick(dt);arm.drive(dt);block.position.set(arm.pos.x,arm.pos.y-.01,arm.pos.z)},
    live(p){const f=v=>(v<0?'−':'')+Math.abs(v).toFixed(2),L=Math.hypot(...g),T=Math.hypot(...t.g),deg=L>1e-9&&T>1e-9?Math.round(Math.acos(Math.max(-1,Math.min(1,(g[0]*t.g[0]+g[1]*t.g[1])/L/T)))*180/Math.PI):null,q=v=>`(${v.map(x=>x.toFixed(2)).join(',\\,')})`;
      const d=Math.hypot(m[0]-TRAY[0],m[1]-TRAY[1]),k=[Math.max(-1.7,Math.min(1.7,m[0]+AL*g[0])),Math.max(-1.1,Math.min(1.1,m[1]+AL*g[1]))];
      return{big:[[f(average(B)),`average reward of these ${p.N} runs`],[f(t.J),'true J(θ), from endless runs'],...(p.plain&&!n?[]:[[deg==null?'none':deg+'°',deg==null?'no direction: every run scored 0':'between our arrow (red) and the true one (black)',deg==null||deg>45]]),[n,'steps taken']],
        tex:String.raw`\begin{aligned}\nabla_\theta J&\approx\tfrac{1}{${p.N}}\textstyle\sum_i\tfrac{a_i-\mu}{${(+p.s).toFixed(2)}^2}\,r_i=${q(g)}\\\mu&\leftarrow${q(m)}+${AL}\cdot${q(g)}=${q(k)}\end{aligned}`,
        note:p.kind==='hit'&&d<HIT*.6?`Solved: μ is in the tray after ${n} steps. The block still lands outside ${Math.round(100-100*t.J)}% of the time, because σ is ${(+p.s).toFixed(2)}. Now try making σ smaller.`:''}},
    plotLabel:'True average reward against gradient steps taken',
    plot(svg,p){const h=hist.map((v,i)=>[i,v]);chart(svg,{x:[0,Math.max(20,n)],y:[0,1],xl:'gradient steps',yl:'true average reward J(θ)',series:[{pts:h.length>1?h:[...h,...h],color:'var(--red)',label:'J(θ)',dots:h.length<2}]})}}}
place.view={eye:[.7,6.1,5.3],look:[.05,.34,-.42]};
