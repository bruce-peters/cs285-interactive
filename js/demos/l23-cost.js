// Lecture 23 clip 1, second demo: from "10 million steps" to weeks in the lab.
import {THREE,C} from '../stage.js';import {M,TRY,WEEK,steps,cost} from './l23-cost.sim.js';
const X=i=>-1.75+i*1.12,LO=-1,S=.34,Y=h=>Math.max(.02,(Math.log10(Math.max(h,1e-3))-LO)*S),SL=0x4f6472,say=h=>h<1?Math.round(h*60)+' min':h<200?(h<10?h.toFixed(1):Math.round(h))+' h':h<8760?Math.round(h/24)+' days':(h/8760).toFixed(1)+' years';
export default function costDemo(st){
  const fl=st.mesh(new THREE.BoxGeometry(5.4,.06,2.6),0xc4c9c7,[0,-.03,0]);fl.castShadow=false;
  const T=M.map((m,i)=>{const b=st.mesh(new THREE.BoxGeometry(.62,1,.62),SL,[X(i),0,0]);st.label(m[1],[X(i),.02,.72]);return b}),top=M.map((_,i)=>st.label('',[X(i),1,0]));
  [[1,'1 hour'],[24,'1 day'],[24*30,'1 month'],[8760,'1 year']].forEach(([h,t])=>{st.line([[-2.3,Y(h),-.75],[2.1,Y(h),-.75]],{width:1.5,opacity:.45});st.label(t,[2.42,Y(h),-.75])});
  const wk=st.mesh(new THREE.BoxGeometry(4.7,.012,1.5),0xe0a800,[-.08,Y(WEEK),0],{transparent:true,opacity:.42,depthWrite:false});st.label('one work week, 40 h',[-2.05,Y(WEEK),.75]);wk.renderOrder=2;let cur=M.map(()=>.1),H=[];
  return{
    controls:[{id:'m',type:'choice',label:'Kind of method',value:'pg',options:M.map(m=>[m[0],m[1]])},{id:'f',label:'Actions per second',min:2,max:50,step:1,value:10},{id:'r',label:'Reset after each 10 s try',min:0,max:60,step:1,value:0,fmt:v=>v+' s'},{id:'n',label:'Robot arms',min:1,max:10,step:1,value:1}],
    steps:[
      {text:'How long would each kind of RL keep a real arm busy? Every line up is a much longer time (log scale). The step counts are the ones from the lecture, for a simulated runner called half-cheetah. Your task will differ, but the gaps between the towers are the point: 10 to 30 times each.',set:{m:'pg',f:10,r:0,n:1}},
      {text:'Now count the resets. After each 10 s try, someone puts the part back, which takes 20 s. Every time triples. For the replay buffer method that is 83 hours, and 56 of them are a person moving parts.',set:{m:'replay',f:10,r:20,n:1}},
      {text:'Send 50 actions per second in place of 10, and the towers shrink by 5. Do not trust this one. The part does not move faster, so five actions in the same tenth of a second teach about as much as one. See it as the best case.',set:{m:'replay',f:50,r:20,n:1}},
      {text:'Eight arms side by side. Policy gradient still needs 104 hours of all eight. Now you see why it is mostly trained in simulation, where a thousand arms cost little extra.',set:{m:'pg',f:10,r:20,n:8}},
      {text:'Your turn. Fit the replay buffer method at 10 actions per second into one work week. Do it once with more arms. Then do it with one arm. What did you have to change?',set:{m:'replay',f:10,r:20,n:1}}],
    update(p){H=M.map(m=>cost(m[2],+p.f,+p.r,+p.n));T.forEach((b,i)=>b.material.color.setHex(M[i][0]===p.m?C.red:SL));top.forEach((l,i)=>l.text(say(H[i].total)))},
    frame(dt){const k=Math.min(1,dt*9);cur=cur.map((c,i)=>c+(Y(H[i].total)-c)*k);T.forEach((b,i)=>{b.scale.y=cur[i];b.position.y=cur[i]/2;top[i].pos.y=cur[i]+.12})},
    live(p){const N=steps(p.m),c=cost(N,+p.f,+p.r,+p.n),K=v=>Math.round(v).toLocaleString('en-US'),P=Math.log10(N),e=N===3e4?'3\\times10^4':`10^{${P}}`;return{big:[[say(c.total),'robot time per arm',c.total>WEEK],[K(c.tries),'tries of 10 s'],[say(c.resets),'spent on resets, all arms together',c.resets>c.move],[(c.total/WEEK<10?(c.total/WEEK).toFixed(1):K(c.total/WEEK)),'work weeks']],
      tex:String.raw`\text{hours}=\frac{\text{steps}}{\text{rate}\cdot3600}\cdot\frac{1+\text{reset}/\text{try}}{\text{arms}}=\frac{${e}}{${p.f}\cdot3600}\cdot\frac{1+${p.r}/${TRY}}{${p.n}}=${c.total<10?c.total.toFixed(2):Math.round(c.total)}`}}}}
costDemo.view={eye:[.4,2.4,5.3],look:[.05,.72,0]};
