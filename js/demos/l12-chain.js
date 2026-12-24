// Lecture 12, clip 1. Backpropagation through a policy and a model, step after step: the gradient grows or shrinks by the same factor every time.
import {THREE,C,Arm,chart} from '../stage.js';import {surface,bars,ramp} from '../kit.js';
import {run,J,backprop,reach} from './l12-chain.sim.js';
const LIM=16,ZC=-.3,HALF=.8,XA=-1.6,XB=1.6,Y0=.44,BAD=5;
const sci=(v,a,b)=>{const x=Math.abs(v);if(x<1e-12)return'0';if(x>=1e6||x<.0005){const e=Math.floor(Math.log10(x));return a(v/10**e,e)}return x>=100?b(Math.round(v)):v.toFixed(x>=10?1:x>=1?2:3)};
const num=v=>sci(v,(m,e)=>`${m.toFixed(1)}·10<sup>${e}</sup>`,n=>n.toLocaleString('en-US')),tnum=v=>sci(v,(m,e)=>`${m.toFixed(1)}\\cdot10^{${e}}`,n=>n.toLocaleString('en-US').replace(/,/g,'{,}'));
export default function chain(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.0215;const sheet=surface(st,{x:[XA-.1,XB+.1],z:[ZC-HALF-.03,ZC+HALF+.03],n:40}),lines=st.group(),B=bars(st,{n:20,x:[XA,XB],z:1.0,depth:.13,height:.4});
  const ball=st.mesh(new THREE.SphereGeometry(.115,24,16),0x5a7f95,[XA,1,ZC]),say=st.label('',[0,.02,1.34]),shape=st.label('',[0,0,0]);
  let cur=null,th=0,hist=[0],b=null,off=false;const h=z=>Y0-(cur.m-1)*1.3*((z-ZC)/HALF)**2,Z=s=>ZC+Math.max(-LIM,Math.min(LIM,s))/LIM*HALF,X=t=>XA+(XB-XA)*t/cur.T;
  // the path on the sheet, cut where the ball leaves it
  const path=(s,y)=>{const P=[];for(let t=0;t<s.length;t++){P.push([X(t),h(Z(s[t]))+y,Z(s[t])]);if(Math.abs(s[t])>LIM){const p=s[t-1]??0,k=(LIM-Math.abs(p))/Math.max(1e-9,Math.abs(s[t])-Math.abs(p));P[P.length-1][0]=X(t-1+Math.max(0,Math.min(1,k)));break}}return P};
  function draw(){const{m,T}=cur;b=backprop(m,th,T);off=b.s.some(s=>Math.abs(s)>LIM);lines.wipe();sheet.set((x,z)=>h(z),()=>ramp(.4,C.grey));
    st.line([[XA,h(ZC)+.012,ZC],[XB,h(ZC)+.012,ZC]],{color:C.yellow,width:5,parent:lines});
    for(const d of[-3,-1.5,1.5,3])st.line(path(run(m,th,T,{t:0,d}).s,.02),{color:C.red,width:1.7,opacity:.75,parent:lines});
    const P=path(b.s,.03);st.line(P,{color:C.red,width:4.5,parent:lines});
    const q=reach(m,th,T).map(Math.abs),top=Math.max(...q),v=Array(20).fill(0);for(let t=0;t<20;t++){B.bar(t).visible=t<T;if(t<T){v[t]=q[t]/top;B.bar(t).position.x=X(t+.5);B.bar(t).scale.x=20/T}}B.set(v);
    say.text(`how far a change of each action moves the end, first action on the left`);shape.text(m>1?'ridge':m<1?'groove':'flat');shape.pos.set(XB+.05,h(ZC)+.25,ZC-.25);
    arm.play(P.map(p=>[p[0],p[1]+.115,p[2]]),{pause:1})}
  const fresh=()=>{th=0;hist=[0]};
  return{
    controls:[{id:'m',label:'Shape: groove to ridge',min:.7,max:1.3,step:.05,value:1.2,fmt:v=>`× ${v.toFixed(2)}`},{id:'T',label:'Steps T',min:3,max:20,step:1,value:20},{id:'lr',label:'Step size α',min:-7,max:0,step:.5,value:-3,fmt:v=>{const e=Math.floor(v);return`${v===e?1:3}e${e}`}},
      {id:'go',type:'button',go:1,label:'One gradient step',disabled:()=>Math.abs(th)>BAD,run:()=>{const e=Math.floor(cur.lr),lr=(cur.lr===e?1:3)*10**e;th+=lr*b.grad;hist.push(th);draw()}},{id:'re',type:'button',label:'Back to θ = 0',run:()=>{fresh();draw()}}],
    steps:[
      {text:'The arm guides a ball along a ridge, left to right, and should keep it on the yellow line. Every step multiplies the sideways error by 1.2. The policy is one number: $a_t=\\theta s_t$. It starts at $\\theta=0$, so it does nothing, and the ball rolls off.',set:{m:1.2,T:20,lr:-3},run:fresh},
      {text:'The thin lines are the same run with the first push changed by up to 3 cm. They fan out, because every step multiplies the change by 1.2. After 19 steps it is 32 times larger. The bars show this factor for each action: huge for the first, 1 for the last. So the slope of the cost is enormous.',set:{m:1.2,T:20,lr:-3},run:fresh},
      {text:'Press <b>One gradient step</b>. The slope is about 142,000, so even with $\\alpha=0.001$ the weight jumps to −142. The gradient was computed correctly. It is only true right here, and the step went far beyond that. This is an <b>exploding gradient</b>.',set:{m:1.2,T:20,lr:-3},run:fresh},
      {text:'Take a tiny step size instead, 3e-6, and press a few times. The first step lands in the safe valley of the chart. From there the slope is about 10 and nothing moves any more. One step size cannot fit both the wall and the valley floor.',set:{m:1.2,T:20,lr:-5.5},run:fresh},
      {text:'In a groove the opposite happens. The thin lines fall back together, and of a change in the first push only 0.1% is left at the end: its gradient <b>vanishes</b>. A network designer can pick an architecture like the LSTM that avoids both. Here the factor belongs to the physics of the track.',set:{m:.7,T:20,lr:-1},run:fresh},
      {text:'Your turn. Back on the ridge with 20 steps. Get the cost below 0.1 in at most six gradient steps from $\\theta=0$. You may change the step size on the way. Then set T to 5 and find one step size that does it alone.',set:{m:1.2,T:20,lr:-5.5},run:fresh}],
    update(p,ch){const o=cur;cur={...p};if(o&&(o.m!==p.m||o.T!==p.T))hist=[th];draw()},
    frame(dt){arm.drive(dt);ball.position.set(arm.pos.x,arm.pos.y,arm.pos.z)},
    live(p){const c=p.m+th,f=c**(p.T-1),cost=-J(p.m,th,p.T);return{big:[[num(th),`policy weight θ after ${hist.length-1} step${hist.length===2?'':'s'}`,Math.abs(th)>BAD],[num(cost),'cost, in cm² summed over the steps',off],[num(-b.grad),'slope of the cost, dC/dθ',Math.abs(b.grad)>1000],[`× ${num(f)}`,'what the end does with a change of the first push',Math.abs(f)>5]],
      tex:String.raw`\frac{ds_{${p.T+1}}}{da_1}=\prod_{t=2}^{${p.T}}\Big(\frac{\partial f}{\partial s}+\frac{\partial f}{\partial a}\,\theta\Big)=(${p.m.toFixed(2)}${th<0?'-':'+'}${tnum(Math.abs(th))})^{${p.T-1}}=${tnum(f)}`,note:Math.abs(th)>BAD?'The weight is far outside the useful range. Press Back to θ = 0.':''}},
    plotLabel:'Cost on a logarithmic scale against the policy weight theta, with the steps taken so far',
    plot(svg,p){const L=[],cost=t=>Math.log10(-J(p.m,t,p.T));for(let t=-2.6;t<=.401;t+=.03)L.push([t,cost(t)]);const cl=t=>Math.max(-2.6,Math.min(.4,t));
      chart(svg,{x:[-2.6,.4],y:[-2,5],xl:'policy weight θ',yl:'cost, in powers of ten',mark:cl(th),series:[{pts:L,color:'currentColor',label:'cost'},{pts:hist.map(t=>[cl(t),Math.min(5,cost(t))]),color:'var(--red)',label:'steps taken',dots:1}]})}}}
chain.view={eye:[0,4.7,4.4],look:[0,.2,-.2]};
