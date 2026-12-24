// Clip 1: why delayed reward is hard. A row of buttons that must be pressed in the right order, learned with real tabular Q-learning.
import {THREE,C,rng,Arm} from '../stage.js';import {tiles,ramp} from '../kit.js';import {lock} from './l13-lock.sim.js';
const S=.4,OX=-.22,short=v=>v<1e4?v.toLocaleString():v<1e6?Math.round(v/1e3)+'k':(v/1e6).toFixed(1)+'M';
export default function lockDemo(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;let T=null,L=null,p={},seed=1,rate=2,acc=0,tick=0,sig='',lastTry=null,open=0;
  const marks=st.group(),box=st.group(),bm=(g,c,q)=>{const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:c,roughness:.6}));m.position.set(...q);m.castShadow=m.receiveShadow=true;box.add(m);return m};
  bm(new THREE.BoxGeometry(.4,.02,.4),0x5b6266,[0,.01,0]);for(const[w,d,x,z]of[[.4,.03,0,.185],[.4,.03,0,-.185],[.03,.4,.185,0],[.03,.4,-.185,0]])bm(new THREE.BoxGeometry(w,.22,d),0x5b6266,[x,.12,z]);
  const gem=bm(new THREE.IcosahedronGeometry(.1),C.yellow,[0,.12,0]),lid=new THREE.Group();lid.position.set(0,.235,-.2);box.add(lid);const lm=bm(new THREE.BoxGeometry(.42,.03,.42),0x40464a,[0,0,.2]);lid.add(lm);
  const lb=st.label('reward inside',[0,.5,0]),l1=st.label('first press',[0,.1,0]),l2=st.label('last press',[0,.1,0]);
  const X=i=>OX+(i-(+p.n-1)/2)*S,Z=j=>(j-(+p.A-1)/2)*S;
  const route=path=>path.flatMap((a,i)=>[[X(i),.34,Z(a)],[X(i),.12,Z(a)],[X(i),.34,Z(a)]]);
  function fresh(){L=lock(+p.n,+p.A,rng(seed*37+5));rate=3;acc=0;lastTry=null;T?.group.wipe();marks.wipe();T=tiles(st,{nx:+p.n,nz:+p.A,size:S,gap:.05});T.group.position.x=OX;
    L.key.forEach((a,i)=>{const m=new THREE.Mesh(new THREE.BoxGeometry(S-.005,.03,S-.005),new THREE.MeshStandardMaterial({color:C.yellow}));m.position.set(X(i),.015,Z(a));marks.add(m)});
    const e=X(+p.n-1)+S/2+.3;box.position.set(e,0,0);lb.pos.set(e+.42,.42,-.1);l1.pos.set(X(0),.05,Z(+p.A-1)+.42);l2.pos.set(X(+p.n-1),.05,Z(+p.A-1)+.42);l2.on=+p.n>2;arm.job=null;paint()}
  function paint(){const m=Math.max(1e-9,...L.Q.map(q=>Math.max(...q)));for(let i=0;i<L.n;i++)for(let a=0;a<L.A;a++)T.tile(i,a).set({color:ramp(L.Q[i][a]/m,C.red),h:.07,text:short(L.N[i][a]),ink:L.Q[i][a]/m>.6?'#fff':'#111'})}
  const expect=()=>L.A**L.n,shown=()=>L.solved?L.key:lastTry?.path;
  return{
    controls:[{id:'n',label:'Presses in a row, n',min:1,max:8,step:1,value:6},{id:'A',label:'Buttons to choose from, |A|',min:2,max:4,step:1,value:3},
      {id:'pay',type:'choice',label:'When reward is paid',value:'end',options:[['each','Pay for every right press'],['end','Pay only when the box opens']]},{id:'again',type:'button',go:1,label:'New lock',run(){seed++;fresh()}}],
    steps:[
      {text:'To open the box, press the right button in every column (yellow edges). The robot does not know which ones are right. A wrong press ends the try. Here each right press pays a little, so Q-learning gets the order in a few tries.',set:{n:6,A:3,pay:'each'},run(){sig='';seed=1}},
      {text:'Same lock, but now only the open box pays. Wrong presses pay 0, and so do right ones. The robot can only press at random until it is lucky. Numbers on the buttons count presses: the last column is hardly ever reached.',set:{n:6,A:3,pay:'end'},run(){sig='';seed=1}},
      {text:'Two fewer presses. That is 9 times fewer tries, because each extra press multiplies the search by $|\\mathcal A|$. A long chain with no reward on the way is what makes Montezuma\'s Revenge so hard.',set:{n:4,A:3,pay:'end'},run(){sig='';seed=2}},
      {text:'Eight presses, four buttons. Look at the time a real arm would need at 10 seconds per try. More training time does not fix this. The robot has to search in a smarter way, which is what the rest of the lecture is about.',set:{n:8,A:4,pay:'end'},run(){sig='';seed=3}},
      {text:'Your turn. Keep four buttons, pay only at the end. What is the longest lock a real arm would open within a day of random tries, on average?',set:{n:7,A:4,pay:'end'},run(){sig='';seed=4}}],
    update(q){p=q;const s=[q.n,q.A,q.pay,seed].join();if(s!==sig){sig=s;fresh()}},
    frame(dt){if(!L)return;if(!L.solved){rate=Math.min(1500,rate*(1+.6*dt));acc+=rate*dt;while(acc>=1&&!L.solved){acc--;lastTry=L.try(p.pay)}}
      if(!arm.job||arm.job.done&&arm.job.wait>.35){if(shown())arm.play(route(shown()),{once:true})}arm.drive(dt);
      const done=L.solved&&arm.job?.done;open+=((done?1:0)-open)*Math.min(1,dt*6);lid.rotation.x=-1.9*open;gem.position.y=.12+.16*open;
      if((tick+=dt)>.2){tick=0;paint();ui.refresh()}},
    live(){const e=expect(),s=e*10,t=s<120?s+' s':s<7200?Math.round(s/60)+' min':s<172800?(s/3600).toFixed(1)+' h':(s/86400).toFixed(1)+' days';
      return{big:[[short(L.tries),L.solved?'tries, and it knows the order':'tries so far'],[L.first?short(L.first):'not yet','try that first opened the box',!L.first&&L.tries>50],[short(e),'tries on average for a random robot'],[t,'on a real arm, 10 s per try',s>86400]],
      tex:String.raw`P(\text{random try works})=\Big(\frac{1}{|\mathcal A|}\Big)^{n}=\Big(\frac{1}{${p.A}}\Big)^{${p.n}}=\frac{1}{${e.toLocaleString('en-US').replace(/,/g,'{,}')}}`,
      note:p.pay==='each'?'With pay for every right press, the robot learns one button at a time: about n times |A| tries, not |A| to the power n.':''}}}}
lockDemo.view={eye:[.9,4.9,5],look:[-.02,.55,-.55]};
