// Lecture 1, 2026: learning (a model from data) and search (try plans in that model).
import {THREE,C,rng,Arm,chart} from '../stage.js';import * as S from './l1-search.sim.js';
const Ms=[1,3,10,30,100,300],cm=v=>(v*18.5).toFixed(1),FAR=1.9;
export default function search(st,ui){
  const tb=st.table(4.6,3.1),arm=new Arm(st);arm.grip=0;const puck=st.mesh(new THREE.CylinderGeometry(.13,.13,.07,32),C.red,[0,.035,0]),pts=st.group(),lines=st.group(),pin=st.mesh(new THREE.TorusGeometry(.15,.035,12,32),C.yellow,[0,.03,0]);pin.rotation.x=-Math.PI/2;
  const lg=st.label('goal',[0,.3,0]),le=st.label('',[0,.3,0]);st.label('puck starts here',[S.P0[0]+.95,.1,S.P0[1]-.05]);le.on=false;
  const dot=new THREE.SphereGeometry(.036,12,8),mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.6}),mk=mat(C.ink),mr=mat(0xf0938b);
  let D=[],f,plan,end,t=0,cache={},down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);
  cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;const b=cv.getBoundingClientRect(),r=new THREE.Raycaster();r.setFromCamera(new THREE.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),st.cam);const h=r.intersectObject(tb)[0];
    if(h)ui.set({gx:Math.max(-1.5,Math.min(1.5,+h.point.x.toFixed(1))),gz:Math.max(-.2,Math.min(1.1,+h.point.z.toFixed(1)))})});
  // the puck slows down along its way, and the slope of the table bends the path
  const at=k=>{const e=k*(2-k),v=plan.v,s=[S.P0[0]+1.9*v[0]*e,S.P0[1]+(end[1]-S.P0[1])*e];return[s[0]+(end[0]-S.P0[0]-1.9*v[0])*e*e,s[1]]};
  return{
    controls:[{id:'how',type:'choice',label:'How to choose the push',value:'copy',options:[['copy','Data only: repeat the closest recorded push'],['plan','Data + search: plan with a learned model']]},{id:'n',label:'Recorded pushes (data)',min:3,max:200,step:1,value:10},{id:'m',label:'Plans imagined (search)',min:1,max:300,step:1,value:100}],
    steps:[
      {text:'The arm pushed the puck 10 times at random. Black dots show where it stopped. Now it must hit the yellow ring. With data only, the best it can do is repeat the push that landed closest.',set:{how:'copy',n:10,m:100,gx:.6,gz:1}},
      {text:'Use the same 10 pushes to fit a model: push in, landing spot out. Then imagine 100 pushes in the model (pink) and do the one it likes best. It lands closer than any push in the data.',set:{how:'plan',n:10,m:100,gx:.6,gz:1}},
      {text:'Search without enough data. With 3 pushes the model is badly wrong, and 300 imagined plans do not fix that. Compare the miss the model expects with the real one. On the chart, more search stops helping.',set:{how:'plan',n:3,m:300,gx:.6,gz:1}},
      {text:'Data without enough search. 200 pushes give a good model: the expected miss is right. But it only imagines 3 plans, and none is any good. Data and search each fix a different error.',set:{how:'plan',n:200,m:3,gx:.6,gz:1}},
      {text:'Your turn. Click the table to move the goal. Find a cheap mix of data and search with an average miss under 4 cm. Pushes cost robot time, imagined plans cost only computing.',set:{how:'plan',n:6,m:10,gx:-1.2,gz:.5}}],
    update(p,ch){if(p.how==='copy'&&!('how'in ch)&&'m'in ch)return ui.set({how:'plan'}); // copying imagines no plans
      p.gx??=.6;p.gz??=1;const g=[+p.gx,+p.gz];D=S.collect(+p.n,rng(3));f=S.fit(D);plan=p.how==='copy'?{v:S.copy(D,g),all:[]}:S.search(f,g,+p.m,rng(8));end=S.land(plan.v);
      pin.position.set(g[0],.03,g[1]);lg.pos.set(g[0]+.45,.05,g[1]);pts.wipe();const add=(q,m,h)=>{if(Math.abs(q[0])>2.25||q[1]>1.5||q[1]<-1.4)return;const b=new THREE.Mesh(dot.clone(),m.clone());b.position.set(q[0],h,q[1]);pts.add(b)};D.forEach(d=>add(d.q,mk,.035));plan.all.forEach(q=>add(q,mr,.03));
      lines.wipe();st.line(Array.from({length:21},(_,i)=>{const q=at(i/20);return[q[0],.02,q[1]]}),{color:C.red,width:3,parent:lines});t=0;le.on=false},
    frame(dt){t+=dt;const v=plan.v,L=Math.hypot(1.9*v[0],v[1]+.4),d=[1.9*v[0]/L,(v[1]+.4)/L],back=Math.min(1,t/.9),hit=Math.max(0,Math.min(1,(t-1)/.22));if(t<.9){const a=arm.pos,b=[S.P0[0]-d[0]*.42,.09,S.P0[1]-d[1]*.42],k=Math.min(1,back*.3);arm.tip(a.x+(b[0]-a.x)*k,t<.55?a.y+(.55-a.y)*k:a.y+(b[1]-a.y)*.3,a.z+(b[2]-a.z)*k);puck.position.set(S.P0[0],.035,S.P0[1])}
      else{const o=-.42+hit*.26;arm.tip(S.P0[0]+d[0]*o,.09,S.P0[1]+d[1]*o)}
      const k=Math.max(0,Math.min(1,(t-1.2)/1.4)),q=at(k);puck.position.set(q[0],.035,q[1]);if(k>=1&&!le.on){le.on=true;le.text(`missed by ${cm(S.dist(end,[pin.position.x,pin.position.z]))} cm`);le.pos.set(q[0]-.15,.05,q[1]+.36)}if(t>5&&!st.paused){t=0;le.on=false}},
    live(p){const g=[+p.gx,+p.gz],m=S.dist(end,g),c=p.how==='copy',a=cache[p.n+'|'+(c?0:p.m)]??=S.miss(+p.n,c?0:+p.m,rng(9),8);return{big:[[cm(m)+' cm','miss on this push',m>.3],...(c?[]:[[cm(plan.hope)+' cm','miss the model expects']]),[cm(a)+' cm','average miss over 8 goals and 8 datasets',a>.32]],
      tex:c?String.raw`a=\text{the recorded push that landed closest, out of }${p.n}`:String.raw`a^*=\arg\min_{a\in\{a^1,\dots,a^{${p.m}}\}}\lVert f_\phi(a)-\text{goal}\rVert\qquad f_\phi\text{ fit on }${p.n}\text{ pushes}`}},
    plotLabel:'Average miss against number of plans imagined',
    plot(svg,p){const n=+p.n,k='c'+n,y=cache[k]??=Ms.map(m=>S.miss(n,m,rng(9),8)*18.5),b=cache[n+'|0']??=S.miss(n,0,rng(9),8);chart(svg,{x:[0,300],y:[0,20],xl:'plans imagined',yl:'average miss, cm',mark:p.how==='copy'?null:+p.m,series:[{pts:Ms.map((m,i)=>[m,y[i]]),color:'var(--red)',label:'data + search'},{pts:[[0,b*18.5],[300,b*18.5]],color:'currentColor',label:'data only',dash:1}]})}}}
search.view={eye:[1.4,5.6,5.6],look:[0,.45,-.2]};
