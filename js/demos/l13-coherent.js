// Clip 5: dithering against committing. A real bootstrapped set of Q-tables on a small grid where only "right" at every step reaches the prize.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {sea,first} from './l13-coherent.sim.js';
const W=3.3,D=2.3,cache=new Map(),SEEDS=15,CAP=1500,NS=[4,5,6,7,8,9,10];
export const NAME={eps:'random actions',swap:'head per step',boot:'head per episode'};
const med=(rule,N,K)=>{const k=[rule,N,rule==='eps'?0:K].join();if(!cache.has(k))cache.set(k,first({rule,N,K},SEEDS,CAP,rng).mid);return cache.get(k)},have=(rule,N,K)=>cache.has([rule,N,rule==='eps'?0:K].join());
export default function coherent(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;let T=null,E=null,p={},sig='',seed=1,last=null,old=st.group(),now=st.group(),trail=[],pend=0,tick=0,hold=0;
  const ls=st.label('start',[0,.1,0]),lg=st.label('prize',[0,.1,0]),lh=st.label('',[0,0,0]);lh.on=false;
  const X=c=>-W/2+W*(c+.5)/+p.N,Z=r=>-1.12+D*(r+.5)/+p.N;let boxes=[];const grid=st.group();
  function fresh(){E=sea({N:+p.N,K:+p.K,rule:p.rule},rng(seed*13+2));last=null;trail=[];hold=0;old.wipe();now.wipe();grid.wipe();boxes=[];lh.on=false;arm.job=null;
    for(let r=0;r<+p.N;r++)for(let c=0;c<+p.N;c++){const m=new THREE.Mesh(new THREE.BoxGeometry(W/p.N-.03,.04,D/p.N-.03),new THREE.MeshStandardMaterial({color:0xf1f1ee,roughness:.8}));m.position.set(X(c),.02,Z(r));m.receiveShadow=true;m.visible=c<=r;grid.add(m);boxes.push(m)}
    ls.pos.set(X(0)-.02,.1,Z(0)-.22);lg.pos.set(X(p.N-1),.1,Z(p.N-1)+D/p.N/2+.16);paint()}
  function paint(){const N=+p.N;for(let r=0;r<N;r++)for(let c=0;c<=r;c++){const n=E.visits[r*N+c],m=boxes[r*N+c];if(r===N-1&&c===N-1)m.material.color.setHex(C.yellow);else m.material.color.setRGB(...ramp(n?.12+.8*Math.sqrt(n/E.episodes):0,C.red))}}
  const pts=q=>q.map((c,r)=>[X(c),.075,Z(r)]);
  function episode(show){last=E.episode();trail.push(last.path);if(trail.length>12)trail.shift();if(show){old.wipe();trail.slice(0,-1).forEach(q=>st.line(pts(q),{width:1.6,color:C.ink,opacity:.35,parent:old}));now.wipe();st.line(pts(last.path),{width:5,color:C.red,parent:now});paint();
      arm.play(pts(last.path).map(q=>[q[0],.14,q[2]]),{once:true,pause:0});if(p.rule==='boot'){lh.on=true;lh.text('head '+(last.head+1));lh.pos.set(X(Math.min(last.path.at(-1),p.N-3)),.1,Z(p.N-1)+D/p.N/2+.16)}else lh.on=false}}
  return{
    controls:[{id:'rule',type:'choice',label:'How to explore',value:'eps',options:[['eps','Random actions (ε-greedy)'],['swap','New head every step'],['boot','One head per episode']]},{id:'N',label:'Grid size N',min:4,max:12,step:1,value:8},{id:'K',label:'Q-functions (heads) K',min:1,max:20,step:1,value:10},
      {id:'one',type:'button',go:1,label:'Next episode',run(){hold=0;episode(true)}},{id:'many',type:'button',label:'50 episodes',run(){pend+=50}}],
    steps:[
      {text:'Every step moves the gripper one row forward and one column to the left or right. At the left edge, "left" goes straight on. Only "right" at every step reaches the prize. ε-greedy has seen no reward yet, so it flips a coin at each step. Watch the red path wiggle.',set:{rule:'eps',N:8,K:10},run(){sig='';seed=7}},
      {text:'After 60 episodes the red cells show where it has been. Left and right cancel out, so most paths end in the left half. The chance to go right 7 times in a row is $(1/2)^7$, about 1 in 128.',set:{rule:'eps',N:8,K:10},run(){sig='';seed=6;pend=60}},
      {text:'Now keep 10 Q-functions that all start different. Draw one at random and obey it for the whole episode. Its values are random but smooth, so it has habits, such as "always right". On average a path changes direction about 1 time, not 3, and the prize is found early.',set:{rule:'boot',N:8,K:10},run(){sig='';seed=13;pend=12}},
      {text:'Same 10 Q-functions, but draw a new one at every step. The heads disagree, so the arm is back to wiggling, and it needs many more episodes to find the prize. Sticking to one head for a whole episode is what does the work.',set:{rule:'swap',N:8,K:10},run(){sig='';seed=22;pend=60}},
      {text:'Your turn. With one head per episode, lower $K$ to 1 and run 50 episodes a few times. Why can it get stuck for good? Then use the chart to compare the three rules as $N$ grows.',set:{rule:'boot',N:10,K:4},run(){sig='';seed=4;pend=20}}],
    update(q,ch){p=q;const s=[q.rule,q.N,q.K].join();if(s!==sig){const k=ch&&'rule'in ch&&'N'in ch?pend:0;sig=s;fresh();pend=k;if(!pend)episode(true)}},
    frame(dt){if(!E)return;if(pend>0){const n=Math.min(pend,4);for(let i=0;i<n;i++)episode(--pend===0);if(pend)paint();ui.refresh();return}
      if(arm.job){arm.drive(dt);if(arm.job.done)arm.job=null}else if((hold+=dt)>.7&&last){hold=0;episode(true);ui.refresh()}
      // measure the chart one point at a time
      if((tick+=dt)>.12){tick=0;for(const rule of['boot','swap','eps'])for(const N of NS)if(!have(rule,N,+p.K)){if(rule!=='eps'&&+p.K<3)continue;med(rule,N,+p.K);ui.refresh();return}}},
    live(q){const N=+q.N,ends=trail.map(t=>t.at(-1)),m=2**(N-1),front=Array.from({length:N},(_,c)=>E.visits[(N-1)*N+c]>0).filter(Boolean).length,acts=last?last.acts.map(a=>a?'R':'L').join(''):'',turns=last?last.acts.filter((a,i)=>i&&a!==last.acts[i-1]).length:0;
      return{big:[[E.episodes,'episodes'],[E.first||'not yet','episode that first reached the prize',!E.first&&E.episodes>50],[turns,`changes of direction in the last path (${acts})`],[`${front} of ${N}`,'front cells reached so far']],
      tex:q.rule==='eps'?String.raw`P(\text{reach the prize by coin flips})=\Big(\tfrac12\Big)^{N-1}=\Big(\tfrac12\Big)^{${N-1}}=\frac1{${m}}`:q.rule==='boot'?String.raw`Q_i\sim p(Q),\; i=${E.head+1}\text{ of }${q.K}\qquad a_t=\arg\max_a Q_{${E.head+1}}(s_t,a)\;\text{ for all }t\text{ in the episode}`:String.raw`\text{at every step: draw } i\in\{1..${q.K}\},\quad a_t=\arg\max_a Q_i(s_t,a)`,
      note:E.hits>1?`It has reached the prize ${E.hits} times.`:''}},
    plotLabel:'Median episodes until the prize is first reached, against grid size',
    plot(svg,q){const S=[];for(const rule of['eps','swap','boot']){const pts=NS.filter(N=>have(rule,N,+q.K)).map(N=>[N,med(rule,N,+q.K)]);if(pts.length>1)S.push({pts,color:rule===q.rule?'var(--red)':'currentColor',label:NAME[rule],dash:rule!==q.rule})}
      if(S.length)chart(svg,{x:[4,10],y:[0,Math.max(...S.flatMap(s=>s.pts.map(a=>a[1])))*1.05],xl:'grid size N',yl:'episodes until the prize is first reached (median of 15 runs)',mark:Math.min(10,+q.N),series:S});else svg.innerHTML=''}}}
coherent.view={eye:[-.9,5.2,4.9],look:[0,.5,-.4]};
