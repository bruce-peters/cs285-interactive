// Lecture 21 clip 1: feel for a peg that is hidden under beans. The same finger, with and without memory.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {bars} from '../kit.js';
import {N,START,T,PEGS,move,prior,update,blind,path,bestP,plan} from './l21-search.sim.js';
const SP=.5,X=i=>(i-START)*SP,ZT=.35,TOP=.2;
export default function search(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.002;const HOME=[0,1.15,ZT];arm.tip(...HOME);
  const wood=0x8d7a5e;st.mesh(new THREE.BoxGeometry(3.9,.1,.75),wood,[0,.05,ZT]);for(const[w,d,x,z]of[[3.9,.05,0,ZT-.37],[3.9,.05,0,ZT+.37],[.05,.75,-1.93,ZT],[.05,.75,1.93,ZT]])st.mesh(new THREE.BoxGeometry(w,.24,d),wood,[x,.12,z]);
  {const u=rng(2),n=1500,I=new THREE.InstancedMesh(new THREE.SphereGeometry(.036,8,6),new THREE.MeshStandardMaterial({color:0xd9cba8,roughness:.7}),n),M=new THREE.Matrix4();for(let i=0;i<n;i++)I.setMatrixAt(i,M.makeTranslation((u()-.5)*3.76,TOP-.05+u()*.05,ZT+(u()-.5)*.66));I.castShadow=I.receiveShadow=true;st.scene.add(I)}
  st.mesh(new THREE.BoxGeometry(3.7,.16,.22),0xc6caca,[0,.08,-.42]);const B=bars(st,{n:N,x:[X(0)-SP/2,X(N-1)+SP/2],z:-.42,y:.16,depth:.16,width:.6,height:1.15,color:C.yellow}),bl=st.label('',[X(0)-.1,.78,-.42]),num=Array.from({length:N},(_,i)=>st.label('',[X(i),0,-.42]));
  const marks=st.group(),pegG=st.group();let p={},auto=0,run=null,b=prior(),x=START,seen=[],stats=[0,0],u=rng(5),key='',res=null,msg=st.label('',[0,1.0,ZT+.2]),dl=st.label('dots: pokes so far',[X(0)-.1,.02,ZT+.86]);msg.on=false;
  const mem=()=>p.mem==='yes',feel=()=>+p.feel;
  const show=()=>{const on=mem();B.set(Array.from(b),b.map(()=>on?C.yellow:0xb4babc));bl.text(on?'belief: where can the peg be?':'belief, not used');b.forEach((v,i)=>{num[i].pos.set(X(i),.16+1.15*v+.12,-.42);num[i].text(Math.round(v*100)+'%')});
    marks.wipe();dl.on=seen.length>0;const c=Array(N).fill(0);seen.forEach(i=>{const m=new THREE.Mesh(new THREE.CylinderGeometry(.05,.05,.02,20),new THREE.MeshStandardMaterial({color:C.ink}));m.position.set(X(i),.012+.024*c[i]++,ZT+.62);marks.add(m)})};
  const reset=()=>{run=null;b=prior();x=START;seen=[];pegG.wipe();msg.on=false;arm.job=null;arm.play([[0,.9,ZT],HOME],{once:true,pause:0});show()};
  const poke=()=>{const d=mem()?plan(b,x,feel(),Math.min(9,T-seen.length)):(u()<+p.right?1:-1);x=move(x,d);arm.play([[X(x),.62,ZT],[X(x),.13,ZT],[X(x),.62,ZT]],{once:true,pause:0});arm.job.way=arm.job.way.map((w,i)=>i<arm.lead?[w[0],.62,w[2],w[3]]:w);run.touch=false};
  const begin=()=>{reset();const peg=PEGS[Math.floor(u()*6)];run={peg,touch:true};poke()};
  function felt(){seen.push(x);const hit=x===run.peg&&u()<feel();b=update(b,x,feel(),hit);show();if(hit||seen.length>=T){const m=new THREE.Mesh(new THREE.CylinderGeometry(.07,.07,.34,24),new THREE.MeshStandardMaterial({color:C.yellow}));m.position.set(X(run.peg),TOP+.1,ZT+(hit?.2:0));m.castShadow=true;pegG.add(m);stats[1]++;stats[0]+=hit;msg.on=true;msg.pos.set(X(run.peg),.62,ZT+.35);msg.text(hit?`found after ${seen.length}`:'missed: it was here');run.done=true}ui.refresh()}
  return{
    controls:[{id:'mem',type:'choice',label:'The policy uses',value:'no',options:[['no','Only what it feels now'],['yes','Everything felt so far']]},{id:'right',label:'Chance to go right',min:0,max:1,step:.05,value:1,fmt:v=>Math.round(v*100)+'%'},{id:'feel',label:'Chance to feel the peg',min:.2,max:1,step:.05,value:1,fmt:v=>Math.round(v*100)+'%'},
      {id:'go',type:'button',go:1,label:'Hide the peg and search',disabled:()=>!!run&&!run.done,run(){if(!run||run.done)begin()}}],
    steps:[
      {text:'A peg lies under the beans at one of the 6 spots left and right of the finger. Each step the finger moves one spot and pokes. It feels <i>peg</i> or <i>beans</i>, and the camera sees nothing. This policy knows only what it feels right now, so it always does the same: go right. Press <b>Hide the peg and search</b> a few times.',set:{mem:'no',right:1,feel:1}},
      {text:'Always going right finds the peg only when it is on the right, half the time. Flip a coin each step instead and it goes up to 59%. That is the best you can do without memory: a <b>random</b> policy. With full observations you never need one.',set:{mem:'no',right:.5,feel:1},run(){auto=1}},
      {text:'Now the policy remembers. The yellow bars are its belief. A poke that finds only beans takes that spot down to 0, and the rest goes up. It clears one side, walks back and clears the other: always found, in 9 pokes at most.',set:{mem:'yes',right:.5,feel:1},run(){auto=1}},
      {text:'A dull finger notices the peg only 60% of the time. Now a poke with no result makes a spot <i>less</i> likely, but does not rule it out. After both sides, the finger pokes the far end twice and turns back to check again. It finds the peg 80% of the time.',set:{mem:'yes',right:.5,feel:.6},run(){auto=1}},
      {text:'Your turn. How dull can the finger get before the policy with memory is only as good as the best one without memory and a <i>perfect</i> finger (59%)? And how well does the coin flip do with that dull finger?',set:{mem:'yes',right:.5,feel:.7}}],
    update(q,ch){p=q;const k=[q.mem,q.right,q.feel].join();if(k!==key){key=k;res={blind:blind(+q.right,+q.feel),mem:path(+q.feel).f,best:bestP(+q.feel)};stats=[0,0];u=rng(5);reset()}if(auto){auto=0;begin()}},
    frame(dt){if(!run||run.done)return void(arm.job&&arm.drive(dt*1.6));if(!arm.job)return;arm.drive(dt*1.8);const j=arm.job;if(!run.touch&&j.i>=j.way.length-1){run.touch=true;felt()}if(j.done&&!run.done)poke()},
    live(q){const f=mem()?res.mem:res.blind,c=v=>Math.round(v*100)+'%',l=seen.at(-1);let t;
      if(!mem())t=String.raw`\pi(\text{right}\mid o_t=\text{beans})=${(+q.right).toFixed(2)}\quad\text{after every history }o_1,\dots,o_t`;
      else if(l==null||msg.on&&b[l]>.999)t=String.raw`b'(\text{spot})=\frac{(1-${feel().toFixed(2)})\,b(\text{spot})}{1-${feel().toFixed(2)}\,b(\text{spot})}\quad\text{if you poke it and feel beans}`;
      else{const o=path(feel()),i=seen.length,bb=o.bs[i-1]?.[l]??0;t=String.raw`b'(\text{spot ${l+1}})=\frac{(1-${feel().toFixed(2)})\times${bb.toFixed(2)}}{1-${feel().toFixed(2)}\times${bb.toFixed(2)}}=${b[l].toFixed(2)}`}
      return{big:[[c(f[T]),`found within ${T} pokes, this policy`,f[T]<.6],[c(res.best[0]),`best without memory (go right ${c(res.best[1])})`],[c(res.mem[T]),'with memory'],[stats[1]?`${stats[0]} of ${stats[1]}`:'none yet','of your searches found it']],tex:t}},
    plotLabel:'Chance of having found the peg, against the number of pokes',
    plot(svg,q){const P=a=>Array.from(a,(v,i)=>[i,v]);chart(svg,{x:[0,T],y:[0,1],xl:'pokes',yl:'found',mark:seen.length||null,series:[{pts:P(blind(1,+q.feel)),color:'currentColor',label:'always right',dash:1},{pts:P(blind(+q.right,+q.feel)),color:'currentColor',label:`right ${Math.round(q.right*100)}%`},{pts:P(res.mem),color:'var(--red)',label:'with memory'}]})}}}
search.view={eye:[0,2.85,4.35],look:[0,.4,-.05]};
