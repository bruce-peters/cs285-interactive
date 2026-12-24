// Clip 2: optimism, posterior sampling and information gain on the same five grasps. The rule with the regret curve that bends wins.
import {THREE,C,rng,chart} from '../stage.js';import {start,feed,draw,pick,run,logpdf,gain,emax} from './l13-bandit.sim.js';
export const P=[.45,.65,.8,.35,.6],T=1000,GOAL={greedy:300,eps:300,ucb:300,ts:300,info:150},NAME={greedy:'greedy',eps:'ε-greedy',ucb:'UCB',ts:'Thompson',info:'info gain'};
const XS=[-2.3,-1.15,0,1.15,2.3],H=1.4,CAP=2.1,L='ABCDE',M=48;
const jobs=new Map(),job=(rule,k)=>{const id=rule+(rule==='eps'||rule==='ucb'?k:'');if(!jobs.has(id))jobs.set(id,{rule,k,n:0,sum:new Float64Array(T+1),u:rng(77)});return jobs.get(id)};
export const work=j=>{run(j.rule,j.k,P,T,j.u,j.sum);j.n++};
// root sign without \sqrt, whose svg clashes with the chart styles in the live panel
const root=x=>String.raw`\surd\overline{\,${x}\,}`;
export default function race(st,ui){
  const u=rng(8),mat=(c,o={})=>new THREE.MeshStandardMaterial({color:c,roughness:.7,side:THREE.DoubleSide,...o});
  const floor=st.mesh(new THREE.BoxGeometry(6.4,.06,1.3),C.table,[0,-.03,0]);floor.castShadow=false;
  const cols=XS.map((x,i)=>{const g=new THREE.BufferGeometry(),pos=new Float32Array((M+1)*6),ix=[];for(let k=0;k<M;k++)ix.push(2*k,2*k+1,2*k+2,2*k+1,2*k+3,2*k+2);g.setAttribute('position',new THREE.BufferAttribute(pos,3));g.setIndex(ix);
    const shape=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:0xe58a83,side:THREE.DoubleSide}));shape.position.set(x,.05,0);shape.frustumCulled=false;st.scene.add(shape);
    const back=st.mesh(new THREE.BoxGeometry(.98,H,.02),0xf4f4f1,[x,.05+H/2,-.06]),tick=st.mesh(new THREE.BoxGeometry(.98,.028,.03),C.ink,[x,.05+P[i]*H,.02]),mean=st.mesh(new THREE.BoxGeometry(.5,.03,.05),C.red,[x,0,.03]),bonus=st.mesh(new THREE.BoxGeometry(.09,1,.05),C.yellow,[x,0,.05]),ball=st.mesh(new THREE.SphereGeometry(.105,28,20),C.yellow,[x,0,.12]),plate=st.mesh(new THREE.BoxGeometry(.98,.07,.5),0xd9d9d4,[x,.035,.2]);
    return{g,pos,shape,back,mean,bonus,ball,plate,lb:st.label(L[i],[x,.02,.62]),y:0,to:0}});
  st.label('true rate (black)',[-3.42,.05+P[0]*H+.02,0]);const top=st.label('highest ball is tried next',[0,CAP*H+.42,0]);
  let b=start(5),cur=null,p={},reg=0,best=0,todo=0,sig='',tick=0,kept=false;
  const knob=q=>q.rule==='eps'?+q.eps:+q.C;
  function think(){cur=pick(p.rule,b,knob(p),u);paint()}
  function go(){const a=cur.a;feed(b,a,draw(P[a],u));reg+=.8-P[a];best+=P[a]===.8;cur=pick(p.rule,b,knob(p),u)}
  function reset(keep){b=start(5);reg=0;best=0;todo=0;kept=keep}
  function paint(){const mx=Math.max(...cur.s.filter(v=>v<1e5));cols.forEach((c,i)=>{const a=1+b.win[i],q=1+b.n[i]-b.win[i],n=b.n[i],mu=n?b.win[i]/n:0;let m=0;const d=[];for(let k=0;k<=M;k++){const v=Math.exp(logpdf(Math.min(.9995,Math.max(.0005,k/M)),a,q));d.push(v);m=Math.max(m,v)}
      for(let k=0;k<=M;k++){const w=.46*d[k]/m,y=k/M*H;c.pos.set([-w,y,0,w,y,0],k*6)}c.g.attributes.position.needsUpdate=true;
      const s=cur.s[i],un=s>1e5,v=p.rule==='info'?1.05*s/mx:un?CAP:Math.min(CAP,s);c.to=.05+v*H;c.mean.visible=n>0;c.mean.position.y=.05+mu*H;const bo=p.rule==='ucb'&&!un;c.bonus.visible=bo;if(bo){const h=Math.max(.01,(v-mu)*H);c.bonus.scale.y=h;c.bonus.position.y=.05+mu*H+h/2}
      c.plate.material.color.setHex(i===cur.a?C.yellow:0xd9d9d4);c.lb.text(`${L[i]}: ${b.win[i]} of ${n}`)});top.text(cur.dice?'random pick this time':p.rule==='info'?'ball: learning per regret':'highest ball is tried next')}
  return{
    controls:[{id:'rule',type:'choice',label:'How to choose',value:'ucb',options:[['eps','ε-greedy'],['ucb','UCB'],['ts','Thompson'],['info','Information gain']]},
      {id:'C',label:'Bonus size C (UCB)',min:0,max:1.5,step:.05,value:1,fmt:v=>(+v).toFixed(2)},{id:'eps',label:'Random share ε',min:0,max:.5,step:.05,value:.1,fmt:v=>(+v).toFixed(2)},
      {id:'one',type:'button',go:1,label:'Next try',run(){go();paint()}},{id:'many',type:'button',label:'50 tries',run(){todo+=50}}],
    steps:[
      {text:'Five grasps with hidden success rates (black lines). The red shape is what the robot believes about each one: wide means unsure. UCB puts a ball at the average (red tick) plus a bonus (yellow bar), and tries the highest ball. Press <b>Next try</b>.',set:{rule:'ucb',C:1},run(){reset(true);for(let i=0;i<14;i++)step1('ucb',1)}},
      {text:'Same rule after 200 more tries. Bonuses shrank where $N(a)$ is large, so the best grasp now gets the most tries. The others still get one now and then, because $\\ln T$ keeps growing while their $N(a)$ stands still.',set:{rule:'ucb',C:1},run(){reset(true);for(let i=0;i<214;i++)step1('ucb',1)}},
      {text:'Thompson sampling needs no bonus. It draws one random value from each red shape and acts as if the draw were true. A wide shape sometimes draws high, so it gets tried. A narrow, low shape almost never does.',set:{rule:'ts'},run(){reset(true);for(let i=0;i<20;i++)step1('ts',0)}},
      {text:'Information gain asks two things: what does this try cost, $\\Delta(a)$, and how much does it teach, $g(a)$? The ball is high when learning is cheap. The rule takes the smallest $\\Delta^2/g$.',set:{rule:'info'},run(){reset(true);for(let i=0;i<20;i++)step1('info',0)}},
      {text:'Now the chart: regret averaged over many full runs. ε-greedy never stops its random picks, so its line keeps climbing. UCB bends, yet with $C=1$ it loses more in the first 1,000 tries. Its guarantee is about growth as $T$ gets large, not about 1,000 tries.',set:{rule:'eps',eps:.1,C:1},run(){reset(true);for(let i=0;i<200;i++)step1('eps',.1)}},
      {text:'Your turn. Pick a $C$ that brings the average UCB regret under 25 after 1,000 tries. Then try $C=0$, and explain what goes wrong.',set:{rule:'ucb',C:.8,eps:.1},run(){reset(true);for(let i=0;i<60;i++)step1('ucb',.8)}}],
    update(q,ch){const s=q.rule+q.C+q.eps;p=q;if(ch&&'rule'in ch&&sig&&q.rule!==sig.split('|')[0]&&!kept)reset();kept=false;sig=q.rule+'|'+s;think()},
    frame(dt){if(todo>0){const k=Math.min(todo,Math.max(1,Math.round(dt*50)));for(let i=0;i<k;i++)go();todo-=k;paint()}
      for(const c of cols){c.y+=(c.to-c.y)*Math.min(1,dt*12);c.ball.position.y=c.y}
      const t0=performance.now(),q=['greedy','eps','ucb','ts','info'].map(r=>job(r,r==='eps'?+p.eps:+p.C)).filter(j=>j.n<GOAL[j.rule]).sort((a,b)=>(b.rule===p.rule)-(a.rule===p.rule)||a.n-b.n);
      while(q.length&&performance.now()-t0<7){work(q[0]);if(q[0].n>=GOAL[q[0].rule])q.shift();else if(q[0].rule!==p.rule||q[0].n>60)q.sort((a,b)=>a.n-b.n)}
      if((tick+=dt)>.3){tick=0;if(q.length||todo)ui.refresh()}else if(todo===0&&tick<dt*1.5)ui.refresh()},
    live(q){const a=cur.a,n=b.n[a],mu=n?b.win[a]/n:0,j=job(q.rule,knob(q)),f=v=>v.toFixed(2),A=L[a],t=Math.max(1,b.t),al=1+b.win[a],be=1+n-b.win[a];let tex;
      if(q.rule==='ucb')tex=n?String.raw`\hat\mu_${A}+C\,${root(`2\\ln T/N(${A})`)}=${f(mu)}+${f(+q.C)}\,${root(`2\\ln ${t}/${n}`)}=${f(cur.s[a])}\quad\text{(highest, so try ${A})}`:String.raw`N(${A})=0\;\Rightarrow\;\text{no average yet, so try ${A} first}`;
      else if(q.rule==='ts')tex=String.raw`\theta_${A}\sim\text{Beta}(1+${b.win[a]},\,1+${n-b.win[a]})\;\rightarrow\;${f(cur.s[a])}\quad\text{(highest draw, so try ${A})}`;
      else if(q.rule==='eps')tex=String.raw`a=\begin{cases}\text{random}&\text{with chance }${f(+q.eps)}\\\arg\max_a\hat\mu_a=${n?A:'\\text{any}'}&\text{otherwise}\end{cases}`;
      else{const m=emax(b),d=Math.max(1e-4,m-al/(al+be)),g=gain(al,be);tex=String.raw`\frac{\Delta(${A})^2}{g(${A})}=\frac{${d.toFixed(3)}^2}{${g.toFixed(4)}}=${(d*d/g).toFixed(2)}\quad\text{(smallest, so try ${A})}`}
      return{big:[[b.t,'tries so far, T'],[reg.toFixed(1),'regret in this run'],[b.t?Math.round(best/b.t*100)+'%':'0%','of tries used the best grasp'],[j.n?(j.sum[T]/j.n).toFixed(0):'...',`average regret after 1,000 tries (${j.n} runs)`,j.n&&j.sum[T]/j.n>60]],tex,note:''}},
    plotLabel:'Average regret against number of tries, for five rules',
    plot(svg,q){const S=['greedy','eps','ucb','ts','info'].map(r=>[r,job(r,r==='eps'?+q.eps:+q.C)]).filter(([,j])=>j.n),pts=j=>{const o=[];for(let t=0;t<=T;t+=20)o.push([t,j.sum[t]/j.n]);return o};if(!S.length)return void(svg.innerHTML='');
      chart(svg,{x:[0,T],y:[0,Math.max(...S.map(([,j])=>j.sum[T]/j.n))*1.05],xl:'tries',yl:'average regret',mark:Math.min(T,b.t),series:S.map(([r,j])=>({pts:pts(j),color:r===q.rule?'var(--red)':'currentColor',label:NAME[r],dash:r!==q.rule}))})}};
  function step1(rule,k){const c=pick(rule,b,k,u),a=c.a;feed(b,a,draw(P[a],u));reg+=.8-P[a];best+=P[a]===.8}}
race.view={eye:[0,2.5,7.6],look:[0,1.42,0]};
