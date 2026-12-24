// Lecture 16, clip 2: the Lecture 15 grip station again, with the conservative penalty.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp} from '../kit.js';import * as G from './l15-gap.sim.js';import * as S from './l16-cql.sim.js';
const X=1.7,Z=1.25,H=1.6,BASE=.3,px=s=>-X+2*X*s,pz=a=>Z-2*Z*a,AL=[0,.01,.02,.03,.05,.1,.2,.5,1,2],R=60;
export default function cql(st,ui){
  const F=G.units(rng(2)),D=G.logs(300,.08,rng(102)),op=G.operator(.08,rng(3));st.mesh(new THREE.BoxGeometry(2*X+.3,.06,2*Z+.3),0xf4f4f1,[0,-.035,0]).castShadow=false;
  const surf=surface(st,{x:[-X,X],z:[-Z,Z],n:36,opacity:.62}),im=new THREE.InstancedMesh(new THREE.SphereGeometry(.021,10,8),new THREE.MeshStandardMaterial({color:C.ink}),300),M=new THREE.Matrix4();im.frustumCulled=false;D.forEach((d,i)=>im.setMatrixAt(i,M.makeTranslation(px(d.s),.02,pz(d.a))));st.scene.add(im);
  st.line([0,1].map(s=>[px(s),.03,pz(G.best(s))]),{color:C.yellow,width:7});const roof=st.group();st.line([[-X,-Z],[X,-Z],[X,Z],[-X,Z],[-X,-Z]].map(([x,z])=>[x,0,z]),{color:0xb59400,width:3,parent:roof});const ridge=st.group();
  st.label('small parts',[-X+.1,0,Z+.28]);st.label('large parts',[X-.1,0,Z+.28]);st.label('soft grip',[X+.42,0,Z-.15]);st.label('hard grip',[X+.42,0,-Z+.1]);st.label('best force',[px(0),.03,pz(G.best(0))]);const lt=st.label('10: the most you can earn',[-X+.4,1,-Z]),lp=st.label('robot picks this',[0,1,0]);st.label('logged grips',[px(.8),.02,pz(.42)]);
  const cache=new Map(),get=(a,up)=>{const k=a+'|'+up;if(!cache.has(k))cache.set(k,S.learner(D,F,{alpha:a,up}));return cache.get(k)};let l,shown=-1,key='';
  const draw=()=>{const k=shown=Math.min(R,l.H.length-1),w=l.W[k],h=l.H[k],top=Math.max(11,h.think*1.12),lo=Math.min(0,h.think*1.2),y=q=>BASE+Math.max(-.15,(q-lo)/(top-lo)*H),q=(x,z)=>G.dot(G.phi(F,(x+X)/(2*X),(Z-z)/(2*Z)),w);surf.set((x,z)=>y(q(x,z)),(x,z,v)=>ramp((v-BASE)/H,C.red,0xf4f4f1));roof.position.y=y(10);lt.pos.y=y(10);
    ridge.wipe();const P=Array.from({length:G.G},(_,g)=>{const[m,a]=G.pick(l.N,w,g);return[px(g/(G.G-1)),y(m)+.03,pz(a/(G.NA-1))]});st.line(P,{color:C.red,width:7,parent:ridge});lp.pos.set(...P[7]);lp.pos.y+=.1};
  return{
    controls:[{id:'a',label:'Strength of the penalty, α',min:0,max:AL.length-1,step:1,value:0,fmt:v=>AL[v]},{id:'up',type:'toggle',label:'Also push up on logged actions',value:true}],
    steps:[
      {text:'The grip station from Lecture 15: 300 logged grips, 60 rounds of Q-learning, no new tries. With $\\alpha=0$ this is plain Q-learning. The hill at the hard end is made up. The robot expects 41 and gets -10.',set:{a:0,up:true}},
      {text:'Add the penalty. In every state it presses down on the actions with the highest $Q$, whatever they are. A made-up hill cannot survive that. The red line now sits next to the logged grips, and the robot earns 9.2.',set:{a:3,up:true}},
      {text:'Compare the two numbers: it expects 8.1 and gets 9.2. A value that is a bit too low is what we want from offline RL. The surprise is then a good one.',set:{a:3,up:true}},
      {text:'Now $\\alpha=1$, and press down only, never up. Every value sinks, logged ones too: the robot expects -5 and gets 5.5. Tick the box: the picks stay the same, and the values make sense again.',set:{a:8,up:false}},
      {text:'With a very large $\\alpha$ and the push up, the penalty wins over the rewards. $Q$ then mostly says "this is what operators do". The robot slides back toward their soft grip and earns less.',set:{a:9,up:true}},
      {text:'Your turn. Find the range of $\\alpha$ where the robot earns more than 8. How would you choose $\\alpha$ if you could not see the number for what it really earns?',set:{a:1,up:true}}],
    update(p){const k=p.a+'|'+p.up;l=get(AL[p.a],p.up);if(k!==key){key=k;l.to(6)}draw()},
    frame(){if(l&&l.H.length<=R){l.to(Math.min(R,l.H.length+2));draw();ui.refresh()}else if(l&&shown<R){draw();ui.refresh()}},
    live(p){const h=l.H[Math.min(R,l.H.length-1)],a=AL[p.a];return{big:[[h.think.toFixed(1),'what the robot thinks it will earn',h.think>10.5],[h.get.toFixed(1),'what it really earns',h.get<op],[op.toFixed(1),'what the operators earn'],[Math.min(R,l.H.length-1)+'','rounds done']],
      tex:String.raw`\min_Q\ ${a}\,\Big(\mathbb E_{s}\big[\log\textstyle\sum_a e^{Q(s,a)}\big]${p.up?String.raw`-\mathbb E_{(s,a)\sim\mathcal D}[Q(s,a)]`:''}\Big)+\tfrac12\,\mathbb E_{\mathcal D}\big[(Q-y)^2\big]`}},
    plotLabel:'Thinks and really gets, by round',
    plot(svg){const H=l.H.slice(0,R+1),T=H.map(h=>h.think),y=[Math.min(-10,...T),Math.max(12,...T)];chart(svg,{x:[0,R],y,xl:'rounds of Q-learning',yl:'total reward',series:[{pts:H.map((h,i)=>[i,h.think]),color:'var(--red)',label:'thinks'},{pts:H.map((h,i)=>[i,h.get]),color:'currentColor',label:'really gets'}]})}}}
cql.view={eye:[2.9,3.5,5],look:[0,.55,0]};
