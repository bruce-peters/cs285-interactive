// Guest talk 4: you are the person. The robot shows two paths, you say which one you like, and it works out what you want.
import {THREE,C,rng,Arm,chart} from '../stage.js';
import {PATHS,PAIRS,GUESS,NW,flat,bayes,choose,score,like,guess,off,dot} from './g4-ask.sim.js';
export const WISH=[.9,-.436]; // the wish of the simulated person: far from the laptop, and low
const LAP=-.75,zm=f=>LAP+(f+1)/2*1.75,ym=f=>.46+(f+1)/2*.8,route=(f,n=28)=>Array.from({length:n+1},(_,i)=>{const s=Math.sin(Math.PI*i/n);return[-1.5+3*i/n,.46+(ym(f[1])-.46)*s,.3+(zm(f[0])-.3)*s]});
const GOLD='light-dark(#8a7400,#e0bf2e)',NAME={info:'Information gain',volume:'Volume removal',random:'Random'};
export default function askme(st,ui){
  st.table(4.4,3.1);const arm=new Arm(st);arm.grip=.022;const cup=st.mesh(new THREE.CylinderGeometry(.1,.08,.2,24),0xffffff,[0,0,0]);
  const lap=[st.mesh(new THREE.BoxGeometry(.75,.035,.5),0x3a3f43,[0,.02,LAP]),st.mesh(new THREE.BoxGeometry(.6,.01,.24),0x9aa3a8,[0,.043,LAP-.07])];st.label('laptop',[.62,.1,LAP]);
  const g=st.group(),la=st.label('A',[0,0,0]),lb=st.label('B',[0,0,0]),lr=st.label('best path, as the robot sees it',[0,0,0]);
  let B,used,k,n,hist,how='info',u,turn=0,sc;
  const paths=()=>PAIRS[k].map(i=>PATHS[i]),best=()=>{const a=guess(B),w=[Math.cos(a),Math.sin(a)];return PATHS.reduce((m,f)=>dot(w,f)>dot(w,m)?f:m)};
  const draw=()=>{const[a,b]=paths(),A=route(a),Z=route(b),near=Math.hypot(a[0]-b[0],a[1]-b[1])<.7;g.wipe();st.line(A,{color:C.ink,width:6,parent:g});st.line(Z,{color:C.yellow,width:6,parent:g});for(const[f,l,i]of[[a,la,near?10:14],[b,lb,near?18:14]]){const q=route(f)[i];l.pos.set(q[0],q[1]+.13,q[2])}
    lr.on=n>0;if(n){const r=route(best());st.line(r.map(([x,y,z])=>[x,y+.03,z+.03]),{color:C.red,width:3.5,parent:g});lr.pos.set(r[22][0]+.1,r[22][1]-.14,r[22][2]+.12)}
    turn=0;arm.play(A,{pause:.35,next:()=>{turn=1-turn;const q=paths()[turn];return route(q)}})};
  const next=()=>{k=choose(B,how,u,used);used.add(k);sc=score(B,k)};
  const reset=(h,seed=3)=>{how=h;u=rng(seed);B=flat();used=new Set();n=0;hist=[];next()};
  const answer=yes=>{B=bayes(B,PAIRS[k],yes);n++;hist.push(off(B,WISH));next()};
  const auto=()=>answer(u()<like(WISH,...PAIRS[k]));const many=(h,m,seed)=>()=>{reset(h,seed);for(let i=0;i<m;i++)auto()};reset('info');
  return{
    controls:[{id:'how',type:'choice',label:'How the robot picks its questions',value:'info',options:Object.entries(NAME)},{id:'a',type:'button',go:1,label:'I like A better',run(){answer(true);draw()}},{id:'b',type:'button',go:1,label:'I like B better',run(){answer(false);draw()}},{id:'s',type:'button',label:'Simulated person answers',run(){auto();draw()}},{id:'r',type:'button',label:'Start again',run(){reset(how,3+Math.floor(Math.random()*1e6));draw()}}],
    steps:[
      {text:'The arm carries a cup of coffee past a laptop. A path has two features: how far it stays from the laptop, and how high it goes. The robot shows path A (black) and path B (yellow) and asks which one you like better.',set:{how:'info'},run:()=>{reset('info')}},
      {text:'Play the person. Say you want the cup far from the laptop, and low. Answer three questions with that in mind. The chart shows which wishes still fit your answers. The red path is the best guess so far.',set:{how:'info'},run:()=>{reset('info')}},
      {text:'A simulated person with that same wish answered 5 questions. The robot always asked the question with the most information gain: one where it does not know your answer, but you do. Its guess is now 7° off.',set:{how:'info'},run:many('info',5,793)},
      {text:'The same with volume removal, an older rule. It only asks: is the robot unsure? In the next question here the two paths look almost the same. So you are unsure too, and your answer says little.',set:{how:'volume'},run:many('volume',5,793)},
      {text:'Random questions. Many are easy for you, but often the robot already knew the answer. On average over 400 runs, five questions leave the guess 22° off. With volume removal it is 14°, and with information gain 8°.',set:{how:'random'},run:many('random',5,793)},
      {text:'Your turn. Start again with your own wish, for example "low, and I do not care about the laptop". Answer honestly. How many questions until the red path is the one you wanted?',set:{how:'info'},run:()=>{reset('info')}}],
    update(q){if(q.how!==how)reset(q.how);draw()},
    frame(dt){arm.drive(dt);cup.position.set(arm.pos.x,arm.pos.y-.09,arm.pos.z)},
    live(){const l=like(WISH,...PAIRS[k]),s=Math.max(l,1-l),f=v=>v.toFixed(2);return{big:[[n,'questions answered'],[n?hist.at(-1).toFixed(0)+'°':'?','off the wish "far from the laptop, and low"'],[Math.round(s*100)+'%','how sure that person is about this question',s<.65],[f(sc.info)+' bits','information gain of this question',sc.info<.15]],
      tex:String.raw`\underbrace{${f(sc.robot)}}_{\text{robot unsure of the answer}}-\underbrace{${f(sc.human)}}_{\text{person unsure of the answer}}=${f(sc.robot-sc.human)}\text{ bits}`,note:`Volume removal gives this question ${f(sc.volume)}. Its best possible score is 0.50, and two identical paths would get exactly that.`}},
    plotLabel:'How well each wish fits the answers so far. The further from the centre, the better the fit',
    plot(svg){const m=Math.max(...B),r=B.map(p=>.12+.88*p/m),P=GUESS.map((w,i)=>[w[0]*r[i],w[1]*r[i]]);P.push(P[0]);const a=guess(B);chart(svg,{x:[-1.5,1.5],y:[-1.15,1.15],xl:'wants it far from the laptop →',yl:'wants it high →',series:[{pts:P,color:'var(--red)',label:'fits the answers'},{pts:[[0,0],WISH],color:GOLD,label:'simulated wish'}]})}}}
askme.view={eye:[.6,3.3,4.7],look:[0,.55,-.1]};
