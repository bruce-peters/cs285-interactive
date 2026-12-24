// 2026 recording: start from off-policy actor-critic, make the actor sharper and sharper, and Q-learning is what is left.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,bars,ramp} from '../kit.js';import {pick,head,wide} from './l6-pick.js';
import {NX,NZ,S,TRAY,WALL,G,MOVES,open,move,buffer,actor,next,fresh,learn,solve,steps} from './l7-noactor.sim.js';
const NM=['right','left','back','front'],f=v=>v.toFixed(2),BEG=18;
export default function noactor(st,ui){
  wide(st);
  const T=tiles(st,{nx:NX,nz:NZ,size:.56}),H=T.all.map(()=>[0,1,2,3].map(()=>head(st,T.group,C.red,.06))),BQ=bars(st,{n:4,x:[1.95,3.55],z:-.35,width:.7,depth:.26,height:1.05,color:C.yellow}),BP=bars(st,{n:4,x:[1.95,3.55],z:.75,width:.7,depth:.26,height:.7,color:C.red}),ring=st.mesh(new THREE.BoxGeometry(.6,.02,.6),C.ink,[0,0,0]);T.group.position.x=-.75;
  NM.forEach((n,a)=>st.label(n,[BP.x(a),-.06,1.12]));st.label('Q(s′, a′)',[2.75,1.2,-.35]);st.label('actor π(a′|s′)',[2.75,-.06,1.5]);const m=st.mesh(new THREE.BoxGeometry(1.75,.015,.4),C.ink,[2.75,0,-.35],{transparent:true,opacity:.5,depthWrite:false});
  let Q=fresh(),D=buffer(2000,rng(3)),u=rng(4),n=0,todo=0,hist=[],k=0,best={},sig='';const reset=()=>{Q=fresh();u=rng(4);n=0;todo=0;hist=[[0,0]]};reset();
  const goal=T=>best[T]??=next(solve(T)[BEG],T);
  const draw=p=>{const t=+p.t,s2=+p.s;T.all.forEach((c,s)=>{H[s].forEach(h=>h.visible=false);if(WALL.includes(s))return void c.set({color:ramp(1,C.ink),h:.1});if(s===TRAY)return void c.set({color:ramp(1),h:.12,text:'tray'});const v=next(Q[s],t),w=actor(Q[s],t),any=Math.max(...Q[s])>0;c.set({color:ramp(v),h:.05,text:f(v).replace('0.','.')+'\u200b'});if(any)w.forEach((q,a)=>{const h=H[s][a];h.visible=q>.03;h.scale.setScalar(.3+q*.8);h.scale.z=.3;h.put(c.x,.07,c.z,MOVES[a],.24)})});
    const c=T.all[s2];ring.position.set(c.x-.75,.03,c.z);const q=Q[s2],w=actor(q,t);BQ.set(q);BP.set(w);m.position.y=next(q,t)*1.05+.01};
  pick(st,T.all.map(x=>x.m),s=>{if(open(s))ui.set({s})});
  return{
    controls:[{id:'t',label:'Actor temperature',min:0,max:.5,step:.01,value:.3,fmt:v=>+v?(+v).toFixed(2):'0, argmax'},{id:'go',type:'button',go:true,label:'Train 400 batches',run(){todo+=400}},{id:'new',type:'button',label:'Start over',run(){reset();draw(ui.p)}}],
    steps:[
      {text:'Off-policy actor-critic. The buffer holds 2,000 steps of a policy that moved at random. The critic is $Q$, the actor turns $Q$ into chances (small red heads, red bars). For the marked tile, the dark sheet is what the target uses: the average of the yellow bars under the actor.',run(){reset();todo=400},set:{t:.3,s:9}},
      {text:'Make the actor sharper. It puts more weight on the best move, so the sheet climbs toward the highest bar and all values go up. Nothing about the buffer changed.',run(){reset();todo=400},set:{t:.1,s:9}},
      {text:'All the way: the actor always takes the argmax. The average is then simply $\\max_{a\'}Q(s\',a\')$. The actor is not a network any more, only a rule for reading $Q$. This is Q-learning with a replay buffer.',run(){reset();todo=400},set:{t:0,s:9}},
      {text:'The start tile is now worth $0.9^7=0.48$, exactly the best possible path, learned from steps that were all random. Click other tiles to see their bars.',run(){reset();todo=400},set:{t:0,s:18}},
      {text:'Your turn. How warm may the actor be and still get from the front left corner to the tray in under 10 moves on average? Train after each change.',run(){reset();todo=400},set:{t:.2,s:18}}],
    update(p){draw(p)},
    frame(dt,t,p){if(!todo)return;const c=Math.min(todo,Math.max(1,Math.round(170*Math.min(dt,.05))));for(let i=0;i<c;i++){learn(Q,D,+p.t,u);n++}todo-=c;hist.push([n,next(Q[BEG],+p.t)]);draw(p);if(!todo||++k%5===0)ui.refresh()},
    live(p){const t=+p.t,s=+p.s,q=Q[s],w=actor(q,t),v=next(q,t),any=Math.max(...Q[BEG])>0,m=any?steps(Q,t,BEG):null;return{big:[[f(v),'value the target uses for this tile'],[f(Math.max(...q)),'highest bar'],[m==null?'not trained':m>150?'over 150':m.toFixed(1),'moves from the front left corner to the tray',m>10],[n.toLocaleString(),'batches trained']],
      tex:t?String.raw`y=r+\gamma\sum_{a'}\pi_\theta(a'|s')\,Q(s',a')\qquad ${w.map((x,a)=>`${f(x).replace('0.','.')}\\cdot${f(q[a]).replace('0.','.')}`).join('+')}=${f(v)}`:String.raw`y=r+\gamma\max_{a'}Q(s',a')\qquad\max(${q.map(f).join(',\\;')})=${f(v)}`}},
    plotLabel:'Value of the start tile against training batches',
    plot(svg,p){const X=Math.max(400,n),y=goal(+p.t);chart(svg,{x:[0,X],y:[0,.55],xl:'batches',yl:'value of the front left corner',series:[{pts:hist,color:'var(--red)',label:'critic'},{pts:[[0,y],[X,y]],color:'light-dark(#8a7400,#e0bf2e)',label:'exact',dash:1}]})}}}
noactor.view={eye:[.64,3.75,4.15],look:[.62,.2,.12]};
