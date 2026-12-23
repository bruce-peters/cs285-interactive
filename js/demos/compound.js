// Clip 2: how mistakes pile up. Each rollout is a tightrope walk: chance eps of a mistake per step,
// and once off the training distribution it keeps making mistakes until it recovers.
import {THREE,C,rng,chart,calm} from '../stage.js';
export function simulate(eps,r,T,n,seed){const u=rng(seed),mean=new Float64Array(T+1);
  for(let k=0;k<n;k++){let off=false,c=0;for(let t=1;t<=T;t++){off=off?u()>=r:u()<eps;c+=off;mean[t]+=c/n}}return mean}
export default function compound(st){
  const X=t=>-3.2+6.4*t,H=z=>.2*z*z;
  const g=new THREE.PlaneGeometry(6.4,4,1,60);g.rotateX(-Math.PI/2);const pos=g.attributes.position,col=[];
  const a=new THREE.Color(0xf6f6f3),b=new THREE.Color(0xeb9a90),c=new THREE.Color();
  for(let i=0;i<pos.count;i++){const z=pos.getZ(i);pos.setY(i,H(z)-.02);c.copy(a).lerp(b,Math.min(1,z*z/3.2));col.push(c.r,c.g,c.b)}
  g.setAttribute('color',new THREE.Float32BufferAttribute(col,3));g.computeVertexNormals();
  st.mesh(g,0xffffff,[0,0,0],{vertexColors:true,side:THREE.DoubleSide}).castShadow=false;
  st.line([[X(0),.03,0],[X(1),.03,0]],{width:6});
  st.label('time →',[2.6,.1,.4]);st.label('training data: the floor of the valley',[-1.9,.05,.45]);st.label('unfamiliar states',[-2,H(1.7),-1.7]);
  const lines=st.group(),heads=[];let mean=[0],prog=0,N=40,runs=[];
  for(let i=0;i<N;i++){const m=st.mesh(new THREE.SphereGeometry(.045,12,8),C.red);heads.push(m)}
  const f=v=>v<10?v.toFixed(1):Math.round(v).toLocaleString();
  function build(p){const T=+p.T,u=rng(7);runs=[];slips=[];lines.wipe();heads.forEach(h=>h.visible=false);const all=[];
    for(let k=0;k<N;k++){let off=false,z=(u()-.5)*.12,dir=1,first=1e9;const base=z,pts=[],cs=[];
      for(let t=0;t<=T;t++){if(t){const was=off;off=off?u()>=p.r:u()<p.eps;if(off&&!was){dir=u()<.5?-1:1;first=Math.min(first,t)}}
        z=off?Math.sign(z*dir)>0||Math.abs(z)<.1?Math.max(-1.9,Math.min(1.9,z+dir*Math.min(.13,6/T)*(.6+.8*u()))):z:base+(z-base)*.35;
        pts.push([X(t/T),H(z)+.03,z]);cs.push(off?[.68,.02,.01]:[.01,.01,.01])}
      all.push({pts,cs,first})}
    // the single-run step shows a run that slips partway
    const show=p.one?[all.reduce((a,b)=>Math.abs(b.first-T*.4)<Math.abs(a.first-T*.4)?b:a)]:all;for(const r of show){runs.push(r.pts);slips.push(r.first);st.line(r.pts,{width:2.6,colors:r.cs,parent:lines})}
    mean=simulate(+p.eps,+p.r,T,4000,3);prog=calm?1:0}
  const plane=st.mesh(new THREE.BoxGeometry(.02,.9,3.6),0x111111,[0,.45,0],{transparent:true,opacity:.18,depthWrite:false}),pl=st.label('',[0,.95,0]);
  let slips=[];
  return{
    controls:[{id:'eps',label:'Mistake chance per step, ε',min:.0001,max:.02,step:.0001,value:.001,fmt:v=>(+v).toFixed(4)},{id:'T',label:'Task length, T',min:20,max:400,step:10,value:100},
      {id:'r',label:'Chance to recover each step',min:0,max:.5,step:.05,value:0,fmt:v=>Math.round(v*100)+'%'},{id:'at',label:'Look at step t',min:1,max:400,step:1,value:100,fmt:v=>v}],
    steps:[
      {text:'This line is one run of a cloned policy. It follows the expert along the valley floor (black) until its first mistake. Then it is somewhere the data never showed it, and it stays wrong (red).',set:{eps:.001,T:100,r:0,at:100,one:true}},
      {text:'Here are 40 runs. Slips are rare: the chance is 0.1% per step. But each early slip ruins every step after it, so the average is far above the $\\epsilon T$ that independent errors would give.',set:{eps:.001,T:100,r:0,at:100,one:false}},
      {text:'Drag <b>Look at step t</b>. Runs are either still clean (black) or have slipped (red). Compare the share that slipped with the rule $\\epsilon t$. This is the main step of the proof.',set:{eps:.001,T:100,r:0,at:50,one:false}},
      {text:'Double the task length. Mistakes go up about 4×, not 2×. That is the $O(\\epsilon T^2)$ from the lecture.',set:{eps:.001,T:200,r:0,at:200,one:false}},
      {text:'Let the robot recover from slips 20% of the time. Now doubling the length only doubles the mistakes. The $\\epsilon T^2$ bound is a worst case that assumes you never recover.',set:{eps:.001,T:200,r:.2,at:200,one:false}},
      {text:'Your turn. A 400-step task with no recovery: how small does $\\epsilon$ have to be to average under 20 mistakes?',set:{eps:.005,T:400,r:0,at:400,one:false}}],
    update(p,ch){const T=+p.T;if(p.at>T)p.at=T;if(!ch||'eps'in ch||'T'in ch||'r'in ch||'one'in ch)build(p);const t=+p.at;plane.position.x=X(t/T);pl.pos.x=X(t/T);pl.text('step '+t)},
    frame(dt){prog=Math.min(1,prog+dt/2.2);const f=prog*(runs[0].length-1);lines.children.forEach((l,i)=>{l.geometry.instanceCount=Math.ceil(f);const h=heads[i];h.visible=true;h.position.set(...runs[i][Math.round(f)])})},
    live(p){const T=+p.T,e=+p.eps,t=+p.at,iid=e*T,half=mean[Math.round(T/2)];const n=slips.filter(s=>s<=t).length,ex=1-(1-e)**t;
      return{big:[[f(iid),'mistakes if errors were independent, εT'],[f(mean[T]),'mistakes measured, average of 4,000 runs',mean[T]>3*iid],[(mean[T]/half).toFixed(1)+'×','compared with half the length'],...(p.r>0?[]:[[(100*ex).toFixed(ex<.1?1:0)+'%',`slipped by step ${t} (rule: εt = ${(100*e*t).toFixed(1)}%)`]])],
      tex:String.raw`\sum_{t=1}^{T}(\epsilon+2\epsilon t)=\epsilon T+\epsilon T(T{+}1)=${f(iid)}+${f(e*T*(T+1))}\quad\text{(worst case)}`,
      note:e*T*(T+2)>T?`The bound is above T here, so it only tells you: at most ${T} mistakes.`:T===400&&p.r==0&&mean[T]<20?`Solved: ${f(mean[T])} mistakes on average. That is ${(100-100*e).toFixed(2)}% accuracy per step.`:''}},
    plotLabel:'Average mistakes so far against time step',
    plot(svg,p){const T=+p.T,s=Math.ceil(T/60),pts=[];for(let t=0;t<=T;t+=s)pts.push([t,mean[t]]);pts.push([T,mean[T]]);
      chart(svg,{x:[0,T],y:[0,Math.max(mean[T],p.eps*T)*1.05],xl:'time step',yl:'average mistakes so far',mark:+p.at,series:[{pts,color:'var(--red)',label:'measured'},{pts:[[0,0],[T,p.eps*T]],color:'currentColor',label:'εT (straight)',dash:1}]})}}}
compound.view={eye:[-1.6,6.6,5.2],look:[0,.1,.1]};
