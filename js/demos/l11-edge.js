// Lecture 11, clip 2, second half. Plan next to an edge with an uncertain model: best guess, expected reward, or caution.
import {THREE,C,Arm,chart,rng} from '../stage.js';import {ball} from '../kit.js';
import {EDGE,FIRST,SIG,slide,fit,predict,reward,expected,plan} from './l11-edge.sim.js';
import {pdf} from './l11-math.sim.js';
const CM=18.5,X0=-1.25,XE=X0+EDGE/CM,Z=.35,B=.2,px=cm=>X0+cm/CM;
export default function edge(st,ui){
  const w=XE+2.2,t=st.mesh(new THREE.BoxGeometry(w,.12,5.4),C.table,[-2.2+w/2,-.06,-1.25]);t.castShadow=false;
  const arm=new Arm(st);arm.grip=.002;const block=st.mesh(new THREE.BoxGeometry(B,B,B),0x5a7f95,[X0,B/2,Z]);
  st.line([[XE,.012,1.45],[XE,.012,-1.2]],{color:C.yellow,width:5});st.label('edge',[XE+.05,.02,1.5]);const start=st.label('start',[X0,.02,Z+.5]),bell=st.group(),marks=st.group(),say=st.label('',[0,0,0]);say.on=false;const guess=st.label('where the model expects it to stop',[0,0,0]);
  let cur=null,D=[],hist=[],u=null,m=null,pl=null,ph='idle',tt=0,shot=null,seed=1;
  const reset=()=>{u=rng(seed);D=FIRST.map(a=>[a,slide(a,u)]);hist=[];if(cur)think();ph='idle';say.on=false;block.position.set(X0,B/2,Z);block.rotation.z=0};
  function think(){m=fit(D);pl=plan(m,cur.how,cur.L);draw()}
  function draw(){bell.wipe();marks.wipe();const P=[];for(let i=-40;i<=40;i++){const x=pl.mean+i/40*3.2*pl.std;if(px(x)<2.6)P.push([px(x),.02,-.55-.62*pdf((x-pl.mean)/pl.std)/.4])}st.line(P,{color:C.red,width:4,parent:bell});st.line([[P[0][0],.02,-.55],[P.at(-1)[0],.02,-.55]],{color:C.red,width:1.5,parent:bell});st.line([[px(pl.mean),.02,-.55],[px(pl.mean),.02,-1.17]],{color:C.red,width:2,parent:bell});guess.pos.set(Math.min(.9,px(pl.mean)-.35),.02,-1.62);
    D.forEach(([a,x],i)=>{const g=ball(st,[px(Math.min(x,EDGE+9)),x<EDGE?.03:-.3,Z+.38+.09*(i%5)],{color:i<3?C.ink:x<EDGE?C.yellow:C.red,r:.035});marks.add(g)})}
  function shoot(){if(ph!=='idle')return;shot={a:pl.a,x:slide(pl.a,u),p:pl};ph='push';tt=0;say.on=false;if(st.paused)end()}
  function end(){D.push([shot.a,shot.x]);hist.push({x:shot.x,r:reward(shot.x,cur.L)});say.text(shot.x<EDGE?`stopped ${(EDGE-shot.x).toFixed(1)} cm before the edge`:'fell off the table');say.pos.set(Math.min(1.2,px(shot.x)),.55,Z);say.on=true;ph='rest';tt=0;think();ui.refresh()}
  return{
    controls:[{id:'how',type:'choice',label:'How the plan is chosen',value:'mean',options:[['mean','Trust the best guess'],['expected','Best expected reward'],['worst','Safe at 2 std']]},
      {id:'L',label:'Price of a fall',min:0,max:300,step:10,value:100},{id:'go',type:'button',go:1,label:'Plan, push, learn',disabled:()=>ph!=='idle',run:shoot},{id:'new',type:'button',label:'Forget the runs',run:()=>{seed++;reset()}}],
    steps:[
      {text:'The arm shoves a block to the right and lets it slide. The reward is the distance in cm, as long as the block stays on the table. The friction is unknown. The arm made three gentle shoves (black dots, all under 20 cm) and fitted one number, the slide per unit of push.',set:{how:'mean',L:100},run:()=>{seed=1;reset()}},
      {text:'The planner trusts the best guess and aims just short of the edge. The red bell curve shows the full prediction. Its peak is on the table and nearly half of it hangs over the edge. Press <b>Plan, push, learn</b> five times and count the falls.',set:{how:'mean',L:100},run:()=>{seed=1;reset()}},
      {text:'Now score each push by its <b>expected</b> reward: average over the whole bell curve, with every fall costing 100. The best guess for a push has not changed, but close to the edge the falls ruin the average. The plan backs off on its own.',set:{how:'expected',L:100},run:()=>{seed=1;reset()}},
      {text:'Push five times. Every run adds a data point near the edge (yellow), the bell curve gets narrower, and the plan moves closer to the edge. The caution goes away as the model improves. What stays is the noise of the slide itself, 2 cm.',set:{how:'expected',L:100},run:()=>{seed=1;reset()}},
      {text:'Expected reward is not the same as playing safe. The price of a fall is now 0, so a fall costs only the lost distance. The plan moves closer to the edge. <b>Safe at 2 std</b> ignores the price and always keeps a margin of 2 std.',set:{how:'expected',L:0},run:()=>{seed=1;reset()}},
      {text:'Your turn. A dropped part costs you 300. With <b>Best expected reward</b>, how close to the edge does the first plan aim, and how close after eight pushes? The gap that is left cannot be removed by learning.',set:{how:'expected',L:300},run:()=>{seed=1;reset()}}],
    update(p){cur=p;if(!D.length)reset();else if(ph!=='push')think()},
    frame(dt){tt+=dt;const x0=X0-.2;
      if(ph==='push'){const T1=.5,run=.55,s=shot.x/CM;if(tt<T1){arm.tip(...lerp([arm.pos.x,arm.pos.y,arm.pos.z],[x0,.1,Z],Math.min(1,dt*9)));return}
        const q=tt-T1;if(q<.18){const d=q/.18*.12;arm.tip(x0+d,.1,Z);block.position.x=X0+d;return}arm.tip(x0+.12,.1,Z);
        const w=Math.min(1,(q-.18)/(run+s*.35)),k=1-(1-w)**2,x=X0+.12+(s-.12)*k;block.position.x=x;if(x>XE){shot.f??=tt;const f=tt-shot.f;block.position.y=B/2-4*f*f;block.rotation.z=-f*3}if(w>=1&&(shot.x<EDGE||tt-(shot.f??tt)>.5))end()}
      else if(ph==='rest'){const g=Math.min(1,tt/.6),h=Math.sin(Math.PI*Math.min(1,Math.max(0,(tt-1.2)/.8)));arm.tip(x0+.12-.12*g,.1+.5*g*(tt<1.2?1:1),Z);if(tt>1.4){block.position.set(X0,B/2,Z);block.rotation.z=0}if(tt>1.6){ph='idle';ui.refresh()}}
      else arm.tip(...lerp([arm.pos.x,arm.pos.y,arm.pos.z],[x0,.5,Z],Math.min(1,dt*5)))},
    live(p){const f=hist.filter(h=>h.x>=EDGE).length,av=hist.length?hist.reduce((a,h)=>a+h.r,0)/hist.length:0;return{big:[[(EDGE-pl.mean).toFixed(1)+' cm','from the edge: where the plan aims'],[Math.round(pl.fall*100)+'%','chance of a fall, says the model',pl.fall>.1],[`${f} of ${hist.length}`,'pushes fell',f>0],[hist.length?av.toFixed(0):'–','average reward so far']],
      tex:String.raw`E[r]=\int r(s')\,p(s'\mid a)\,ds'=${pl.r.toFixed(1)},\qquad s'\sim\mathcal N(${pl.mean.toFixed(1)},\ ${pl.std.toFixed(1)}^2)`,note:`Spread ${pl.std.toFixed(1)} cm = model not sure (${pl.model.toFixed(1)}) and slide noise (${SIG}), added as squares.`}},
    plotLabel:'Expected reward and best-guess reward against the distance the plan aims for',
    plot(svg,p){const E=[],M=[];for(let a=20;a<=66;a+=.5){const q=predict(m,a);if(q.mean>62)break;E.push([q.mean,expected(m,a,p.L).r]);if(q.mean<EDGE)M.push([q.mean,q.mean])}M.push([EDGE,EDGE],[EDGE,Math.max(-19,-p.L)]);
      chart(svg,{x:[20,62],y:[-20,60],xl:'distance the plan aims for (cm)',yl:'reward',mark:pl.mean,series:[{pts:E.filter(q=>q[1]>-20),color:'var(--red)',label:'expected'},{pts:M.filter(q=>q[1]>-20||1),color:'currentColor',label:'best guess',dash:1}]})}}}
const lerp=(a,b,k)=>a.map((v,i)=>v+(b[i]-v)*k);
edge.view={eye:[.1,4.3,5.3],look:[.1,.05,-.25]};
