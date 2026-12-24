// Lecture 15, clip 1: Q-learning on logs only. The values of forces nobody tried run away.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp} from '../kit.js';import * as S from './l15-gap.sim.js';
const X=1.7,Z=1.25,H=1.6,BASE=.3,px=s=>-X+2*X*s,pz=a=>Z-2*Z*a;
export default function gap(st){
  const F=S.units(rng(2));st.mesh(new THREE.BoxGeometry(2*X+.3,.06,2*Z+.3),0xf4f4f1,[0,-.035,0]).castShadow=false;
  const surf=surface(st,{x:[-X,X],z:[-Z,Z],n:36,opacity:.62});
  const dots=(c,r,n)=>{const m=new THREE.InstancedMesh(new THREE.SphereGeometry(r,10,8),new THREE.MeshStandardMaterial({color:c,roughness:.6}),n);m.frustumCulled=false;st.scene.add(m);return m},old=dots(C.ink,.021,2400),fresh=dots(C.yellow,.034,1200),M=new THREE.Matrix4();
  const put=(m,D)=>{D.slice(0,m.instanceMatrix.count).forEach((d,i)=>m.setMatrixAt(i,M.makeTranslation(px(d.s),.02,pz(d.a))));m.count=Math.min(D.length,m.instanceMatrix.count);m.instanceMatrix.needsUpdate=true};
  st.line([0,.5,1].map(s=>[px(s),.03,pz(S.best(s))]),{color:C.yellow,width:7});
  const roof=st.group(),frame=[[-X,-Z],[X,-Z],[X,Z],[-X,Z],[-X,-Z]].map(([x,z])=>[x,0,z]);st.line(frame,{color:0xb59400,width:3,parent:roof});const ridge=st.group();
  st.label('small parts',[-X+.1,0,Z+.28]);st.label('large parts',[X-.1,0,Z+.28]);st.label('soft grip',[X+.42,0,Z-.15]);st.label('hard grip',[X+.42,0,-Z+.1]);
  const lb=st.label('best force',[px(0),.03,pz(S.best(0))]),lt=st.label('10: the most you can earn',[-X+.4,1,-Z]),lp=st.label('robot picks this',[0,1,0]),ld=st.label('logged grips',[px(.8),.02,pz(.42)]);
  const cache=new Map();let l,op=0,cur,shown=0;
  const show=(p,k)=>{shown=k;const w=l.W[k],h=l.H[k],top=Math.max(11,h.think*1.12),y=q=>BASE+Math.max(-.15,q/top*H),q=(x,z)=>S.dot(S.phi(F,(x+X)/(2*X),(Z-z)/(2*Z)),w);
    surf.set((x,z)=>y(q(x,z)),(x,z,v)=>ramp((v-BASE)/H,C.red,0xf4f4f1));roof.position.y=y(10);lt.pos.y=y(10);
    ridge.wipe();const P=Array.from({length:S.G},(_,g)=>{const[m,a]=S.pick(l.N,w,g);return[px(g/(S.G-1)),y(m)+.03,pz(a/(S.NA-1))]});st.line(P,{color:C.red,width:7,parent:ridge});lp.pos.set(...P[7]);lp.pos.y+=.1;put(fresh,l.D.filter(d=>d.mine&&d.mine<=k))};
  return{
    controls:[{id:'k',label:'Rounds of Q-learning, k',min:0,max:60,step:1,value:1},{id:'w',label:'How much the operators vary their grip',min:.05,max:.25,step:.01,value:.08,fmt:v=>`± ${(+v).toFixed(2)}`},{id:'n',label:'Logged grips',min:100,max:2400,step:100,value:300},{id:'live',type:'toggle',label:'The robot may try its picks: 5 a round',value:false}],
    steps:[
      {text:'Each black dot is one logged grip: a part size and a force. Operators always grip a bit softly. A good hold pays 1 each time, so with $\\gamma=0.9$ no force can be worth more than 10 (the gold frame). The hill is the learned $Q(s,a)$.',set:{k:1,w:.08,n:300,live:false}},
      {text:'Round 1. The network has to fill in forces nobody used, and it guesses high at the hard end. The red line is the best force according to $Q$. It is as far from the dots as it can be, and every part gets crushed.',set:{k:1,w:.08,n:300,live:false}},
      {text:'Drag <b>rounds</b> up. Each new target uses the highest guess again, so the mistake feeds itself. The hill grows past the gold frame. The robot thinks it earns 40 and really gets the worst score, -10.',set:{k:40,w:.08,n:300,live:false}},
      {text:'More of the same logs do not help. With 2,400 grips the hill is just as wrong, because none of them is at the hard end.',set:{k:40,w:.08,n:2400,live:false}},
      {text:'Let the robot try. After every round it does its own pick on 5 parts (yellow dots). It crushes them once, the hill drops there, and the values stay under 10. This is the check that offline RL does not have.',set:{k:40,w:.08,n:300,live:true}},
      {text:'Your turn, without tries. Find the smallest spread in the operators\' grip that makes the robot earn more than 7. Then compare the value it expects with what it really gets.',set:{k:60,w:.08,n:300,live:false}}],
    update(p,ch){cur=p;const key=[p.w,p.n,p.live].join('|');if(!cache.has(key)){if(cache.size>40)cache.clear();const D=S.logs(+p.n,+p.w,rng(102));cache.set(key,{l:S.learn(D,F,p.live?{tries:5,u:rng(9)}:{}),D,op:S.operator(+p.w,rng(3))})}const c=cache.get(key);l=c.l.to(+p.k);op=c.op;put(old,c.D);show(p,+p.k)},
    live(p){const h=l.H[+p.k];return{big:[[h.think.toFixed(1),'what the robot thinks it will earn',h.think>10.5],[h.get.toFixed(1),'what it really earns',h.get<op],[op.toFixed(1),'what the operators earn']],
      tex:String.raw`Q(s,a)\leftarrow r+0.9\,\max_{a'}Q(s',a')\qquad ${p.k>0?String.raw`\max_{a'}Q\approx ${l.H[p.k-1].think.toFixed(1)}\ \Rightarrow\ \text{target}\approx r+${(.9*l.H[p.k-1].think).toFixed(1)}`:String.raw`Q=0\text{ at the start}`}`}},
    plotLabel:'Thinks and really gets, by round',
    plot(svg,p){const k=+p.k,a=l.H.slice(0,k+1),y=Math.max(12,...a.map(h=>h.think));chart(svg,{x:[0,Math.max(5,k)],y:[-10,y],xl:'rounds of Q-learning',yl:'total reward',series:[{pts:a.map((h,i)=>[i,h.think]),color:'var(--red)',label:'thinks'},{pts:a.map((h,i)=>[i,h.get]),color:'currentColor',label:'really gets'},{pts:[[0,10],[Math.max(5,k),10]],color:'light-dark(#8a7400,#e0bf2e)',label:'most possible',dash:1}]})}}}
gap.view={eye:[2.9,3.5,5],look:[0,.55,0]};
