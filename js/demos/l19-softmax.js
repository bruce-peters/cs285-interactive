// Lecture 19 clip 2, second demo: V = alpha log sum exp(Q/alpha) next to max Q, and the policy exp((Q-V)/alpha).
import {THREE,C} from '../stage.js';import {bars,ramp} from '../kit.js';import {softmax,probs,entropy,qs} from './l19-softmax.sim.js';
const H=.42,NAMES=['A','B','C','D'];
export default function soft(st){
  const fl=st.mesh(new THREE.BoxGeometry(5.4,.06,3.6),0xc4c9c7,[0,-.03,.2]);fl.castShadow=false;
  const q=bars(st,{n:4,x:[-2.1,1.5],z:-.55,width:.5,depth:.42,height:1,color:C.yellow}),b=bars(st,{n:4,x:[-2.1,1.5],z:1.05,width:.5,depth:.42,height:1.25,color:C.red});
  NAMES.forEach((n,i)=>st.label('grasp '+n,[b.x(i),.02,1.62]));st.label('value Q',[1.95,.05,-.3]);st.label('policy π',[1.95,.05,1.05]);
  const plane=(c,o)=>st.mesh(new THREE.BoxGeometry(4.15,.02,.75),c,[-.3,0,-.55],{transparent:true,opacity:o,depthWrite:false}),pv=plane(0xe0a800,.45),pm=plane(0x111111,.35),lv=st.label('soft max V',[2.1,0,-.55]),lm=st.label('hard max',[2.1,0,-.55]);
  const pl=Array.from({length:4},(_,i)=>st.label('',[b.x(i),0,1.05]));let cur=[0,0,0,0],P=[0,0,0,0],Q=[];
  return{
    controls:[{id:'a',label:'Q of grasp A',min:0,max:3,step:.1,value:2,fmt:v=>(+v).toFixed(1)},{id:'b',label:'Q of grasp B',min:0,max:3,step:.1,value:2,fmt:v=>(+v).toFixed(1)},{id:'k',label:'Multiply all rewards by',min:.2,max:3,step:.1,value:1,fmt:v=>(+v).toFixed(1)},{id:'al',label:'Temperature α',min:.05,max:3,step:.05,value:1,fmt:v=>(+v).toFixed(2)}],
    steps:[
      {text:'One state, four ways to grasp a part. Yellow bars: the value $Q$ of each. The black sheet is the ordinary maximum. The yellow sheet is the soft maximum $V=\\log\\sum_a\\exp Q$. It is always higher, because every extra option that is any good adds something.',set:{a:2,b:2,k:1,al:1}},
      {text:'Red is the policy $\\pi=\\exp(Q-V)$: how often each grasp is picked. B is now a little worse than A, so it is picked less often, but not dropped. Put B back to 2: with a tie, both get the same chance. An ordinary argmax would pick one by accident of the code.',set:{a:2,b:1.6,k:1,al:1}},
      {text:'Multiply all rewards by 3. The gaps between the bars grow, one term takes over the sum, and the yellow sheet sinks onto the black one. For big values, soft max and max are the same thing.',set:{a:2,b:1.6,k:3,al:1}},
      {text:'The same knob from the other side: divide by a temperature, $\\pi=\\exp((Q-V)/\\alpha)$. At a low $\\alpha$ the policy is almost greedy. At a high one it is almost random.',set:{a:2,b:1.6,k:1,al:.1}},
      {text:'Your turn. Someone doubled the reward in the code, so the policy got greedier. Which $\\alpha$ gives back the old chances: 43% for A and 29% for B?',set:{a:2,b:1.6,k:2,al:1}}],
    update(p){Q=qs(+p.a,+p.b,+p.k);P=probs(Q,+p.al)},
    frame(dt){const k=Math.min(1,dt*10),V=softmax(Q,1e-9),s=2.05/Math.max(4.2,V+.2,softmax(Q,+cp.al)),v=softmax(Q,+cp.al);cur=cur.map((c,i)=>c+(P[i]-c)*k);b.set(cur);q.set(Q.map(x=>x*s));const go=(m,y)=>m.position.y+=(y-m.position.y)*k;go(pv,v*s);go(pm,V*s);lv.pos.set(2.1,pv.position.y+.05,-.55);lm.pos.set(2.1,pm.position.y-.05,-.55);pl.forEach((l,i)=>{l.pos.set(b.x(i),cur[i]*1.25+.16,1.05);l.text(Math.round(P[i]*100)+'%')})},
    live(p){cp=p;const al=+p.al,V=softmax(Q,al),m=Math.max(...Q),f=v=>v.toFixed(2);return{big:[[f(m),'hard max'],[f(V),'soft max V'],[f(V-m),`extra, never above α log 4 = ${f(al*Math.log(4))}`],[f(entropy(P)),'entropy of π (even choice: 1.39)']],
      tex:String.raw`V=\alpha\log\sum_a e^{Q(s,a)/\alpha}=${f(al)}\,\log\big(${Q.map(q=>`e^{${f(q/al)}}`).join('+')}\big)=${f(V)}\qquad\allowbreak{\pi(A)=e^{(${f(Q[0])}-${f(V)})/${f(al)}}=${f(P[0])}}`}}}}
let cp={al:1};
soft.view={eye:[.6,3.6,5.7],look:[-.15,.55,.1]};
