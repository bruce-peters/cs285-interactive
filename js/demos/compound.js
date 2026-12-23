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
  const lines=st.group(),heads=[];let mean=[0],prog=0,N=26,runs=[];
  for(let i=0;i<N;i++){const m=st.mesh(new THREE.SphereGeometry(.045,12,8),C.red);heads.push(m)}
  const f=v=>v<10?v.toFixed(1):Math.round(v).toLocaleString();
  function build(p){const T=+p.T,u=rng(7);runs=[];lines.wipe();
    for(let k=0;k<N;k++){let off=false,z=(u()-.5)*.12,dir=1;const base=z,pts=[],cs=[];
      for(let t=0;t<=T;t++){if(t){const was=off;off=off?u()>=p.r:u()<p.eps;if(off&&!was)dir=u()<.5?-1:1}
        z=off?Math.sign(z*dir)>0||Math.abs(z)<.1?Math.max(-1.9,Math.min(1.9,z+dir*Math.min(.13,6/T)*(.6+.8*u()))):z:base+(z-base)*.35;
        pts.push([X(t/T),H(z)+.03,z]);cs.push(off?[.68,.02,.01]:[.01,.01,.01])}
      runs.push(pts);st.line(pts,{width:2.6,colors:cs,parent:lines})}
    mean=simulate(+p.eps,+p.r,T,1500,3);prog=calm?1:0}
  return{
    controls:[{id:'eps',label:'Mistake chance per step, ε',min:.0005,max:.05,step:.0005,value:.01,fmt:v=>(+v).toFixed(4)},{id:'T',label:'Task length, T',min:20,max:300,step:10,value:100},
      {id:'r',label:'Chance to recover each step',min:0,max:.5,step:.05,value:0,fmt:v=>Math.round(v*100)+'%'}],
    steps:[
      {text:'Each line is one run of a cloned policy. It follows the expert along the valley floor (black) until its first mistake, then it is somewhere the data never showed it (red).',set:{eps:.01,T:100,r:0}},
      {text:'In ordinary supervised learning, 1% error over 100 predictions costs about 1 mistake: $\\epsilon T$. Compare that with the measured number below. One early slip ruins every step after it.',set:{eps:.01,T:100,r:0}},
      {text:'Double the task length. The $\\epsilon T$ line doubles, but the measured mistakes grow about 3×. That is the $O(\\epsilon T^2)$ behavior from the lecture. It is not quite 4× because a run cannot make more than T mistakes.',set:{eps:.01,T:200,r:0}},
      {text:'Now let the robot recover from slips 20% of the time. The curve drops back towards a straight line. The $\\epsilon T^2$ bound is a worst case, and it assumes you never recover.',set:{eps:.01,T:200,r:.2}},
      {text:'Your turn: set recovery to 0 and find an $\\epsilon$ small enough that a 300-step task averages under 30 mistakes. Read it as accuracy: you need about 99.95% per step just to get 9 steps out of 10 right.',set:{eps:.01,T:300,r:0}}],
    update:build,
    frame(dt){prog=Math.min(1,prog+dt/2.2);const f=prog*(runs[0].length-1);lines.children.forEach((l,i)=>{l.geometry.instanceCount=Math.ceil(f);heads[i].position.set(...runs[i][Math.round(f)])})},
    live(p){const T=+p.T,e=+p.eps,iid=e*T;return{big:[[f(iid),'mistakes if errors were independent, εT'],[f(mean[T]),'mistakes measured over 1,500 runs',mean[T]>3*iid],[(mean[T]/iid).toFixed(1)+'×','how much worse']],
      tex:String.raw`\sum_t \mathbb{E}[c_t]\;\le\;\sum_{t=1}^{T}(\epsilon+2\epsilon t)=\epsilon T+\epsilon T(T{+}1)=${f(iid)}+${f(e*T*(T+1))}${e*T*(T+2)>T?String.raw`\quad\text{(above }T\text{, so it only says: at most }${T}\text{)}`:''}`}},
    plotLabel:'Average mistakes so far against time step',
    plot(svg,p){const T=+p.T,s=Math.ceil(T/60),pts=[];for(let t=0;t<=T;t+=s)pts.push([t,mean[t]]);pts.push([T,mean[T]]);
      chart(svg,{x:[0,T],y:[0,Math.max(mean[T],p.eps*T)*1.05],xl:'time step',yl:'average mistakes so far',series:[{pts,color:'var(--red)',label:'measured'},{pts:[[0,0],[T,p.eps*T]],color:'currentColor',label:'εT (straight)',dash:1}]})}}}
compound.view={eye:[-1.6,6.6,5.2],look:[0,.1,.1]};
