// Lecture 16, clip 1: the expectile is the balance point of a beam when blocks on the right weigh tau and blocks on the left 1 - tau.
import {THREE,C,chart} from '../stage.js';import * as S from './l16-expectile.sim.js';
const SX=.19,Y=.62,x=v=>v*SX;
export default function expectile(st,ui){
  st.mesh(new THREE.BoxGeometry(4.6,.06,1.8),0xf4f4f1,[0,-.035,.1]).castShadow=false;
  const beam=st.group(),plank=new THREE.Mesh(new THREE.BoxGeometry(4.4,.05,.5),new THREE.MeshStandardMaterial({color:0xc9b79a,roughness:.7}));plank.castShadow=plank.receiveShadow=true;const blocks=[],mat=new THREE.MeshStandardMaterial({color:C.ink,roughness:.6});
  const inner=new THREE.Group();beam.add(inner);inner.add(plank);for(let i=0;i<20;i++){const m=new THREE.Mesh(new THREE.BoxGeometry(.15,1,.15),mat);m.castShadow=true;inner.add(m);blocks.push(m)}
  const foot=st.mesh(new THREE.ConeGeometry(.2,Y-.03,4),C.red,[0,(Y-.03)/2,0]);foot.rotation.y=Math.PI/4;
  for(const v of[-10,-5,0,5,10]){st.label((v>0?'+':'')+v,[x(v),0,.95]);st.line([[x(v),.005,.7],[x(v),.005,.85]],{width:2})}
  const lv=st.label('V',[0,.1,.55]),lt=st.label('each block weighs τ',[1.4,1.62,0]),ll=st.label('each block weighs 1 − τ',[-1.4,1.3,0]);let tilt=0,want=0,r,mine=false;
  return{
    controls:[{id:'data',type:'choice',label:'Logged tries in this situation',value:'grips',options:[['grips','11 grips'],['two','Two grips'],['raw','Safe or gamble: raw results'],['q','Safe or gamble: Q-values']]},{id:'tau',label:'τ',min:.5,max:.99,step:.005,value:.5,fmt:v=>(+v).toFixed(3)},{id:'V',label:'Pivot, V',min:-10,max:10,step:.1,value:0,fmt:v=>(+v).toFixed(1)},{id:'auto',type:'toggle',label:'Move the pivot to the balance point',value:true}],
    steps:[
      {text:'One situation, seen 11 times in the log. Each block is one logged grip, standing at its value $Q(s,a)$. All blocks weigh the same, so the beam balances at the average: -0.5. That is the value of doing what the operators did.',set:{data:'grips',tau:.5,auto:true}},
      {text:'Now blocks to the right of the pivot weigh $\\tau=0.9$ and blocks to the left weigh $0.1$. To balance, the pivot has to move right, to 3.7. This balance point is what IQL uses for $V(s)$.',set:{data:'grips',tau:.9,auto:true}},
      {text:'Drag $\\tau$ up to 0.99. $V$ comes close to the best grip in the log, 8, and never passes it. So you get nearly a max, and nobody asked the network about a grip that is not in the log.',set:{data:'grips',tau:.99,auto:true}},
      {text:'The 2026 slides: two grips, worth -10 and +10. The mean is 0, although the robot can choose the good one. With $\\tau=0.985$ the balance point is 9.7. Move the pivot yourself: which way does the beam tip?',set:{data:'two',tau:.985,auto:false,V:5}},
      {text:'A trap. A safe grip always gives 4. A gamble gives +10 or -10 with equal chance, so it is worth 0. Balance the <b>raw results</b> and $V$ goes to 8.5: it mistakes luck for skill.',set:{data:'raw',tau:.95,auto:true}},
      {text:'So IQL first learns $Q(s,a)$, which averages the luck of each grip, and balances those. Your turn: switch to Q-values. Which $\\tau$ gives $V$ above 3.5? And why can it never pass 4 now?',set:{data:'raw',tau:.8,auto:true}}],
    update(p,ch={}){if('V'in ch&&!('auto'in ch)&&!mine&&p.auto)return ui.set({auto:false});const D=S.DATA[p.data],e=S.expectile(D,+p.tau);if(p.auto&&Math.abs(p.V-e)>1e-9){mine=true;ui.set({V:e});mine=false;return}
      const V=+p.V,t=S.torque(D,V,+p.tau);r={D,e,V,t};want=-Math.max(-.16,Math.min(.16,t/D.length*.09));foot.position.x=x(V);lv.pos.x=x(V);beam.position.set(x(V),Y,0);inner.position.x=-x(V);
      const n={};blocks.forEach((b,i)=>{b.visible=i<D.length;if(!b.visible)return;const q=D[i],k=n[q]=(n[q]??-1)+1,h=.05+S.weight(q,V,+p.tau)*.75;b.scale.y=h;b.position.set(x(q)+((k/2|0)-(p.data==='raw'||p.data==='q'?2:0))*.165*(p.data==='raw'||p.data==='q'?.55:1),.025+h/2,(k%2-.5)*.2)});if(D.length<12)blocks.forEach(b=>b.position.z=0);lt.on=V<8.5;ll.on=V>-6;lt.pos.x=Math.min(1.7,Math.max(x(V)+.75,.6));ll.pos.x=Math.max(-1.7,Math.min(x(V)-.8,-.4))},
    frame(dt){tilt+=(want-tilt)*Math.min(1,dt*7);beam.rotation.z=tilt},
    live(p){const{D,V,t}=r,R=D.filter(q=>q>V),L=D.filter(q=>q<=V),a=R.reduce((s,q)=>s+q-V,0),b=L.reduce((s,q)=>s+V-q,0),f=v=>v.toFixed(1);return{big:[[f(V),'V, the pivot'],[f(D.reduce((s,q)=>s+q,0)/D.length),'average of the log'],[f(Math.max(...D)),p.data==='raw'?'luckiest result':'best grip in the log'],[f(r.e),'balance point']],
      tex:String.raw`${(+p.tau).toFixed(3)}\cdot\underbrace{${f(a)}}_{\sum(Q-V)\ \text{right}}\;${Math.abs(t)<.15?'=':t>0?'>':String.raw`\lt`}\;${(1-p.tau).toFixed(3)}\cdot\underbrace{${f(b)}}_{\sum(V-Q)\ \text{left}}`}},
    plotLabel:'Expectile loss for every possible V',
    plot(svg,p){const P=[],M=Math.max(...[-10,10].map(v=>S.loss(r.D,v,+p.tau)));for(let v=-10;v<=10.001;v+=.25)P.push([v,S.loss(r.D,v,+p.tau)]);const m=S.loss(r.D,r.V,+p.tau);chart(svg,{x:[-10,10],y:[0,Math.max(5,M)],xl:'V',yl:'loss',mark:r.V,series:[{pts:P,color:'var(--red)',label:'loss '+m.toFixed(1)}]})}}}
expectile.view={eye:[0,2.1,5.1],look:[0,.55,0]};
