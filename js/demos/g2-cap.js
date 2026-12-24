// Guest talk 2: a reward hides in a small cap on a sphere of possible pushes. A fixed log can miss it. A learner that looks first cannot.
import {THREE,C,rng,chart} from '../stage.js';import {arrow,ball,ramp} from '../kit.js';
import {dot,spread,missed,hidden,online,need,go,reward,unit} from './g2-cap.sim.js';
export const NS=[1,3,5,8,12,20,30,50,80],GS=[.8,.9,.95,.98,.99],W0=unit([.42,.36,.83]),W1=unit([.34,.53,.78]);
const R=2.1,O=[-1,0,-1],at=(a,r=1)=>a.map((v,i)=>O[i]+v*R*r),INK='currentColor';
export default function cap(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(3.6,.05,3.6),0xc6caca,[.25,-.03,.25]);fl.castShadow=false;
  const g=new THREE.SphereGeometry(R,72,72,Math.PI/2,Math.PI/2,0,Math.PI/2),P=g.attributes.position,dirs=Array.from({length:P.count},(_,i)=>[P.getX(i)/R,P.getY(i)/R,P.getZ(i)/R]);g.setAttribute('color',new THREE.BufferAttribute(new Float32Array(P.count*3),3));
  const dome=new THREE.Mesh(g,new THREE.MeshStandardMaterial({vertexColors:true,side:THREE.DoubleSide,roughness:.8,transparent:true,opacity:.93}));dome.position.set(...O);st.scene.add(dome);
  const dots=Array.from({length:NS.at(-1)},()=>ball(st,[0,0,0],{color:C.ink,r:.045})),ring=new THREE.Group();st.scene.add(ring);let rim=null;
  const start=ball(st,O,{color:C.ink,r:.06}),ar=[0,1,2,3].map(()=>arrow(st,O,O,{color:C.red,r:.024})),al=ar.map(()=>st.label('',[0,0,0])),lh=st.label('the reward hides here',[0,0,0]);
  st.label('push right',at([1.16,0,0]));st.label('push up',at([0,1.1,0]));st.label('push forward',at([0,0,1.16]));
  let p={},w=W0,u=rng(8),A=[],m=0,on=null,t=0,shown=0,seen=0,top=0;
  const paint=()=>{const G=GS[+p.g],bat=p.mode==='batch',c=g.attributes.color,q=ramp(1,0xe9a19b,0xe9a19b),n=ramp(1,0xf1f1ee,0xf1f1ee),y=ramp(1,C.yellow),e=ramp(1,0xd8d8d4,0xd8d8d4);
    dirs.forEach((d,i)=>c.setXYZ(i,...(dot(d,w)>=G?y:!bat?n:A.some(a=>dot(a,d)>=G)?e:q)));c.needsUpdate=true;dome.material.opacity=bat?.95:.42;dome.material.depthWrite=bat;dots.forEach((b,i)=>{b.visible=bat&&i<A.length;if(b.visible)b.position.set(...at(A[i],1.01))});
    if(rim){st.scene.remove(rim);rim.geometry.dispose();rim.material.dispose()}const f=Math.sqrt(1-G*G),s=unit([w[1],-w[0],0]),v=[w[1]*s[2]-w[2]*s[1],w[2]*s[0]-w[0]*s[2],w[0]*s[1]-w[1]*s[0]];rim=st.line(Array.from({length:61},(_,k)=>{const a=k/60*2*Math.PI;return at(w.map((x,i)=>x*G+f*(Math.cos(a)*s[i]+Math.sin(a)*v[i])),1.012)}).filter(q=>q.every((x,i)=>x>=O[i]-.01)),{color:C.ink,width:2.5});
    lh.pos.set(O[0]+w[0]*R,O[1]+w[1]*R+Math.sqrt(1-G*G)*R*.9+.16,O[2]+w[2]*R);lh.text(p.plus?'the reward is here':'no reward here')};
  const show=()=>{ar.forEach((a,i)=>{const v=p.mode==='online'&&i<shown;a.visible=v;al[i].on=v;if(v){const l=on.log[i],e=at(l.a,i<3?1:.99);a.move(O,e);a.color(i<3?C.red:C.ink);al[i].pos.set(e[0]+(i===0?-.1:0),e[1]+(i===3?-.34:i===0?.2:.0),e[2]+(i===2?-.35:0)+(i===1?.35:0));al[i].text(i<3?`${i+1}: goes on ${Math.round(l.p*100)}%`:`4: reward ${l.r.toFixed(2)}`)}});lh.on=p.mode==='batch'||shown>3};
  return{
    controls:[{id:'mode',type:'choice',label:'Learner',value:'batch',options:[['batch','Fixed log'],['online','Look, then push']]},{id:'plus',type:'toggle',label:'The reward exists',value:true},{id:'n',label:'Pushes in the log',min:0,max:NS.length-1,step:1,value:2,fmt:v=>NS[v]},{id:'g',label:'Discount γ',min:0,max:GS.length-1,step:1,value:2,fmt:v=>GS[v]},
      {id:'new',type:'button',go:1,label:'Hide it somewhere else',run(){w=hidden(u);refresh(p);ui.refresh()}}],
    steps:[
      {text:'Every point on this dome is one direction to push a stuck drawer. Only pushes inside the yellow cap pay a reward, and nobody told the robot where the cap is. A safe action pays 0.5 for sure. A run that uses the cap well is worth 1.',set:{mode:'batch',plus:true,n:2,g:2},run(){w=W0}},
      {text:'The black dots are a log of 5 pushes, spread as evenly as possible. All five earned 0. If the cap sat anywhere in the red area, this log would miss it. That is about half of the dome.',set:{mode:'batch',plus:true,n:2,g:2},run(){w=W0}},
      {text:'Switch the reward off and on yourself. The log does not change at all: same pushes, same zeros. But the best action does change. With the reward you should push, without it you should take the safe 0.5. No method can tell the two worlds apart from this log.',set:{mode:'batch',plus:false,n:2,g:2},run(){w=W0}},
      {text:'Now the robot may look before the next push. Pushes 1 to 3 go along the axes. They earn nothing, but how often the run goes on tells it the hidden direction. Push 4 goes there and settles the question.',set:{mode:'online',plus:true,n:2,g:2},run(){w=W0}},
      {text:'Raise $\\gamma$ to 0.99, so the robot looks further ahead. The cap shrinks. 20 logged pushes now miss 43% of the places. The chart shows how it grows with the dimension $d$. The other learner needs only $d+1$ pushes.',set:{mode:'batch',plus:true,n:5,g:4},run(){w=W1}},
      {text:'Your turn. Stay with the fixed log. For each $\\gamma$, find the smallest log that misses nothing (0%). Then hide the reward a few times in the online mode. Does it ever need a fifth push?',set:{mode:'batch',plus:true,n:3,g:1},run(){w=W0}}],
    update(q){refresh(q)},
    frame(dt){if(p.mode!=='online')return;t+=dt;const k=Math.min(4,1+Math.floor(t/1.1));if(k!==shown){shown=k;show();ui.refresh()}},
    live(q){const G=GS[+q.g],f=v=>v.toFixed(2),nm=v=>v>=9950?`about ${(+v.toPrecision(2)).toLocaleString()}`:v.toFixed(0);
      if(q.mode==='online'){const L=on.log.slice(0,shown),d=shown>3;return{big:[[shown,'pushes so far, each one chosen after the last'],[d?f(on.log[3].r):'0.00','reward of the last push'],[d?(on.plus?'push there':'play safe'):'not yet','best action known?']],
        tex:String.raw`\hat w=\big(${[0,1,2].map(i=>i<L.length?f(on.est[i]):'?').join(',\\,')}\big)`+(d?String.raw`,\quad r(\hat w)=${q.plus?String.raw`\hat w^\top w-\gamma=1-${G}=${f(on.log[3].r)}`:'0'}`:String.raw`\quad\text{from }\Pr(\text{run goes on})=a^\top w/\gamma`),note:'As in the paper, the learner sees the exact chance that a run goes on. On a real robot you would repeat each push to estimate it.'}}
      return{big:[[A.length,'pushes in the log'],[Math.round(m*100)+'%','of hiding places this log would miss',m>.02],[seen.toFixed(3),'largest reward in the log'],[top>G?(q.plus?'yes':'no'):'unknown','is the reward there?',top<=G]],
        tex:String.raw`\max_i\,a_i^\top w=${top.toFixed(3)}\;${top>G?'>':'\\le'}\;\gamma=${G}\quad\Rightarrow\quad r_i=${top>G?(q.plus?String.raw`${(top-G).toFixed(3)}\text{ for the best push}`:String.raw`0,\text{ so there is no reward}`):String.raw`0\text{ for all pushes, in both worlds}`}`,note:''}},
    plotLabel:'Pushes needed against the dimension, on a log scale',
    plot(svg,q){const G=GS[+q.g],d=Array.from({length:19},(_,i)=>i+2),y=d.map(k=>Math.log10(need(G,k)));chart(svg,{x:[2,20],y:[0,Math.max(4,Math.ceil(y.at(-1)))],xl:'dimension d',yl:'log₁₀(pushes needed)',mark:3,series:[{pts:d.map((k,i)=>[k,y[i]]),color:'var(--red)',label:'fixed log, at least'},{pts:d.map(k=>[k,Math.log10(k+1)]),color:INK,label:'online, d + 1'}]})}};
  function refresh(q){const old=[p.mode,p.g,p.plus].join();p=q;const G=GS[+q.g];A=spread(NS[+q.n]);m=missed(A,G);top=Math.max(...A.map(a=>dot(a,w)));seen=Math.max(...A.map(a=>reward(a,w,G,q.plus)));if(top>G&&!q.plus)seen=0;on=online(w,G,q.plus);t=0;shown=q.mode==='online'?1:0;paint();show()}}
cap.view={eye:[4.1,3.4,4.4],look:[.05,.78,.0]};
