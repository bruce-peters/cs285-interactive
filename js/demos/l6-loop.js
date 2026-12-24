// Clip 2: the online actor-critic loop, running live on a small grid.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ball,ramp} from '../kit.js';import {head} from './l6-pick.js';
import {NX,NZ,TRAY,WALL,MOVES,isWall,isTray,best,Learner,mean} from './l6-loop.sim.js';
const s2=v=>(v<-.005?'-':'')+Math.abs(v).toFixed(2);
export default function loop(st,ui){
  const T=tiles(st,{nx:NX,nz:NZ,size:.55}),heads=T.all.map(()=>head(st,T.group,C.red,.06)),me=ball(st,[0,0,0],{color:C.ink,r:.1});
  let L,todo=0,runs=[],k=0;const reset=(seed=1)=>{L=new Learner(rng(seed));todo=0;runs=[]};reset();
  const draw=()=>{T.all.forEach((c,s)=>{const i=s%NX,j=s/NX|0,hd=heads[s];if(isWall(i,j)){hd.visible=false;return void c.set({color:ramp(1,C.ink),h:.22})}if(isTray(i,j)){hd.visible=false;return void c.set({color:ramp(1),h:.1,text:'tray'})}
      const v=L.V[s],p=L.pi(s),m=Math.max(...p),h=.05+.5*Math.max(0,v);c.set({color:ramp(v),h,text:v>.995?'1.0':v.toFixed(2).replace(/^0/,'')+'\u200b'});hd.visible=m>.27;hd.scale.setScalar(.45+m*.75);hd.scale.z=.3;hd.put(c.x,h+.02,c.z,MOVES[p.indexOf(m)],.24)});
    const c=T.all[L.s];me.position.set(c.x-.17,c.h+.1,c.z-.16)};
  const one=p=>{const n=L.runs.length;L.go({g:+p.g,av:.3,ap:1,frozen:p.f});if(L.runs.length>n)runs.push([L.steps,mean(L.runs,8)])};
  return{
    controls:[{id:'step',type:'button',label:'One step',run(){one(ui.p);draw()}},{id:'go',type:'button',go:true,label:'Run 4,000 steps',run(){todo+=4000}},{id:'new',type:'button',label:'Start over',run(){reset();draw()}},{id:'f',type:'toggle',label:'Keep the critic at 0',value:false},
      {id:'g',label:'Discount γ',min:.3,max:.99,step:.01,value:.95,fmt:v=>(+v).toFixed(2)}],
    steps:[
      {text:'The black ball must find the tray, which pays 1. Nothing else pays. Tiles show the critic $\\hat V(s)$, red heads show the move the actor likes most. Both start blank. Press One step a few times: each transition updates both, with no need to finish the run.',run(){reset()},set:{g:.95,f:false}},
      {text:'4,000 steps later. Reaching the tray made the tile next to it valuable, then the tile before that. The critic now rewards good moves long before the tray is reached.',run(){reset();todo=4000},set:{g:.95,f:false}},
      {text:'16,000 steps. The value reaches the start and the runs are close to 14 moves, the fewest possible. The chart shows the length of the last runs.',run(){reset();todo=16000},set:{g:.95,f:false}},
      {text:'Same 16,000 steps with the critic stuck at 0. The advantage is now just $r$, so the actor only learns from the single step that enters the tray. Everything before it stays random.',run(){reset();todo=16000},set:{g:.95,f:true}},
      {text:'The critic works again, but $\\gamma=0.5$. A reward 13 steps away is worth $0.5^{13}\\approx 0.0001$ now, so tiles near the start have almost no value to learn from.',run(){reset();todo=16000},set:{g:.5,f:false}},
      {text:'Your turn. Find the lowest $\\gamma$ that still gets the runs under 20 moves within 16,000 steps. Press Start over between tries.',run(){reset();todo=8000},set:{g:.7,f:false}}],
    update(){draw()},
    frame(dt,t,p){if(!todo)return;const n=Math.min(todo,Math.max(1,Math.round(5000*Math.min(dt,.05))));for(let i=0;i<n;i++)one(p);todo-=n;draw();if(!todo||++k%6===0)ui.refresh()},
    live(p){const x=L.last,m=mean(L.runs,30);return{big:[[L.steps.toLocaleString(),'steps taken, each with one update'],[m==null?'none yet':m.toFixed(0),'moves per run, average of the last 30',m!=null&&m>60],[String(best),'fewest moves possible']],
      tex:x?String.raw`\hat A=r+\gamma\hat V(s')-\hat V(s)=${x.r}+${(+p.g).toFixed(2)}\cdot ${s2(x.vn)}-${s2(x.vs)}=${s2(x.A)}\qquad\pi(a|s):${x.p.toFixed(2)}\to${x.p2.toFixed(2)}`:String.raw`\hat A(s,a)=r+\gamma\hat V(s')-\hat V(s)\qquad\text{no step taken yet}`}},
    plotLabel:'Moves per run against steps taken',
    plot(svg){const q=runs.length>160?runs.filter((_,i)=>i%Math.ceil(runs.length/160)===0||i===runs.length-1):runs;chart(svg,{x:[0,Math.max(4000,L.steps)],y:[0,300],xl:'steps',yl:'moves per run (cut off at 300)',series:[{pts:q.length?q:[[0,300]],color:'var(--red)',label:q.length?'actor-critic':''},{pts:[[0,best],[Math.max(4000,L.steps),best]],color:'currentColor',label:'best possible',dash:1}]})}}}
loop.view={eye:[.2,4,3.6],look:[0,.17,.05]};
