// Clip 3: online Q-learning, DQN and fitted Q-iteration are one loop. The three lanes show when each process runs.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,arrow,ball,ramp} from '../kit.js';import {Loop,NX,NZ,GOAL,MOVES,WALL,presets,cells} from './l8-rates.sim.js';
const Ks=[.25,.5,1,2,4,8,16],Ns=[1,5,10,20,50,100,200,500],caps=[1,50,200,1000],SPAN=900,W=6.4,DX=W/SPAN,LANE={collect:0,copy:1,grad:2},names={online:'Online',dqn:'DQN',fqi:'Fitted'};
export default function rates(st,ui){
  const grid=tiles(st,{nx:NX,nz:NZ,size:.66}),oz=-1;grid.group.position.z=oz;const xz=s=>{const[x,z]=grid.at(s%NX,Math.floor(s/NX));return[x,z+oz]};
  for(const w of WALL){const[i,j]=w.split(',').map(Number),[x,z]=grid.at(i,j);st.mesh(new THREE.BoxGeometry(.6,.5,.6),0x55595c,[x,.25,z+oz])}
  const goal=GOAL[1]*NX+GOAL[0],way=cells.map(()=>arrow(st,[0,0,0],[0,0,.1],{color:C.red,r:.022})),bot=ball(st,[0,.2,0],{r:.11});st.label('bin',[xz(goal)[0]+.45,.2,xz(goal)[1]]);
  const zs=[1.05,1.6,2.15],M=new THREE.Matrix4(),lanes=zs.map((z,k)=>{const base=st.mesh(new THREE.BoxGeometry(W,.04,.4),C.table,[0,-.02,z]);base.castShadow=false;const m=new THREE.InstancedMesh(new THREE.BoxGeometry(k===1?.045:.018,k===1?.2:.1,.3),new THREE.MeshStandardMaterial({color:[C.ink,C.yellow,C.red][k],roughness:.6}),SPAN+4);m.count=0;m.at=[];m.frustumCulled=false;const g=new THREE.Group();g.position.set(0,.05,z);g.add(m);st.scene.add(g);m.g=g;return m});
  ['1 collect data','2 copy target','3 gradient step'].forEach((t,k)=>st.label(t,[-W/2+.15,.05,zs[k]+.02]));st.label('now',[W/2+.1,.25,1.05]);
  let run=null,prev=null,sig='',cur=null,acc=0,clock=0,hist=[],seed=1,events=0,mode='online';
  const cfg=p=>({M:presets[p.mode].M,K:Ks[+p.K],N:Ns[+p.N],cap:caps[+p.cap]}),title=p=>`${names[p.mode]}, ${Ks[+p.K]} / ${Ns[+p.N]}`;
  const fresh=p=>{if(run&&hist.length>3)prev={pts:hist,name:mode};run=new Loop(rng,seed);hist=[[0,0]];events=0;mode=title(p);lanes.forEach(l=>{l.at=[];l.count=0})};
  const step=()=>{const what=run.tick(cur),l=lanes[LANE[what]];events++;l.at.push(events);if(what==='collect'&&run.n.collect%10===0){hist.push([run.n.collect,100*run.success()])}};
  const drawLanes=()=>lanes.forEach(l=>{while(l.at.length&&l.at[0]<events-SPAN)l.at.shift();l.count=l.at.length;l.at.forEach((e,i)=>l.setMatrixAt(i,M.makeTranslation(W/2-(events-e)*DX,0,0)));l.instanceMatrix.needsUpdate=true});
  const drawGrid=()=>{cells.forEach((s,i)=>{const v=run.value(0,s),t=grid.tile(s%NX,Math.floor(s/NX)),[x,z]=xz(s),h=.05+.55*v;t.set({h,color:ramp(v,C.yellow)});const q=run.q.subarray(s*4,s*4+4),m=Math.max(...q),a=way[i];if(m<1e-6)a.visible=false;else{const[dx,dz]=MOVES[q.indexOf(m)];a.move([x-dx*.17,h+.04,z-dz*.17],[x+dx*.2,h+.04,z+dz*.2])}});
    grid.tile(...GOAL).set({h:.12,color:ramp(1,C.yellow)});const[x,z]=xz(run.s);bot.position.set(x,.05+.55*run.value(0,run.s)+.13,z)};
  return{
    controls:[{id:'mode',type:'choice',label:'Which algorithm',value:'online',options:[['online','Online Q-learning'],['dqn','DQN'],['fqi','Fitted Q-iteration']]},
      {id:'K',label:'Gradient steps per robot step',min:0,max:6,step:1,value:2,fmt:v=>Ks[v]},{id:'N',label:'Gradient steps per target copy',min:0,max:7,step:1,value:0,fmt:v=>Ns[v]},{id:'cap',label:'Buffer size, steps kept',min:0,max:3,step:1,value:0,fmt:v=>caps[v].toLocaleString()}],
    steps:[
      {text:'A gripper (red ball) learns to reach the bin. Tile height is the learned value, red arrows are the best action so far. The three lanes show when each process runs. In online Q-learning all three run at the same speed, and every step is thrown away after one use.',set:{mode:'online',K:2,N:0,cap:0}},
      {text:'DQN keeps 1,000 steps and takes one gradient step per robot step, so lanes 1 and 3 still run at the same speed. Only the target copy is slow: once every 50 gradient steps. Compare the chart with the online run in grey.',set:{mode:'dqn',K:2,N:4,cap:3}},
      {text:'Fitted Q-iteration runs the same three processes nested. First 200 robot steps, then 800 gradient steps with a copy every 50, then more data. Look at the gaps in lane 1: the robot sits still while the network trains.',set:{mode:'fqi',K:4,N:4,cap:3}},
      {text:'Back to DQN, with 4 gradient steps per robot step. Robot time drops because each step is reused more. The price is computing: compare the gradient step count. This ratio is called K here, and "update to data ratio" in papers.',set:{mode:'dqn',K:4,N:4,cap:3}},
      {text:'Your turn. Robot steps are expensive and computing is cheap. Starting from plain DQN, get the gripper to succeed from 95% of the tiles in fewer than 200 robot steps. Each change starts a new run and keeps the last one in grey.',set:{mode:'dqn',K:2,N:4,cap:3}}],
    update(p,ch){if(ch.mode&&ch.K==null){const q=presets[p.mode];return ui.set({K:Ks.indexOf(q.K),N:Ns.indexOf(q.N),cap:caps.indexOf(q.cap)})}cur=cfg(p);const s=JSON.stringify([p.mode,cur]);if(s!==sig){sig=s;fresh(p)}},
    frame(dt){if(!run)return;acc+=dt*(st.paused?250:70)*(1+cur.K);const done=run.solved!=null&&run.n.collect>run.solved+150;while(acc>=1){acc--;if(!done)step()}drawLanes();drawGrid();clock+=dt;if(clock>.3&&!st.paused){clock=0;ui.refresh()}},
    live(){const n=run.n,ok=Math.round(100*run.success());return{big:[[ok+'%','of tiles where the arrows lead to the bin',ok<50],[run.solved??'not yet','robot steps until that reached 95%'],[n.collect.toLocaleString(),'robot steps so far'],[n.grad.toLocaleString(),'gradient steps, '+n.copy.toLocaleString()+' copies']],
      tex:String.raw`\text{collect }${cur.M}\ \to\ ${+(cur.M*cur.K).toFixed(2)}\times\Big\{\phi\leftarrow\phi-\alpha\,\nabla_\phi\tfrac12\big(Q_\phi-y\big)^2\Big\},\quad\phi'\leftarrow\phi\text{ every }${cur.N}`}},
    plotLabel:'Share of tiles solved against robot steps',
    plot(svg){const m=Math.max(300,hist.at(-1)[0],prev?.pts.at(-1)[0]??0);chart(svg,{x:[0,m],y:[0,100],xl:'robot steps',yl:'% of tiles solved',series:[...(prev?[{pts:prev.pts,color:'light-dark(#8b8b86,#9a9a94)',label:'last run'}]:[]),{pts:hist,color:'var(--red)',label:'this run'}]})}}}
rates.view={eye:[-1.2,6.2,7.1],look:[.1,.1,.85]};
