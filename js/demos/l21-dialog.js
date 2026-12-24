// Lecture 21 clip 3: a bot at a tool bench learns from logged dialogues when to ask and when to hand over a tool.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {bars} from '../kit.js';
import {P0,TOOLS,WRONG,MAX,S0,belief,next,exact,logs,learn,pick,score,turns} from './l21-dialog.sim.js';
export const NL=[100,300,1000,3000,10000],CARE=.3,LEARN={one:[1,0],full:[99,0],care:[99,CARE]};
const TX=i=>-1.2+i*.8,ZR=-.2,PAD=[1.5,1.22],BX=i=>-2.04+(i+.5)*.68,NAMES=['“long?”','“dark?”','tool 1','tool 2','tool 3','tool 4'];
export default function dialog(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.03;const HOME=[0,1.35,-.55];arm.tip(...HOME);
  st.mesh(new THREE.BoxGeometry(3.3,.14,.36),0x7d8488,[0,.07,ZR]);const pad=st.mesh(new THREE.CylinderGeometry(.24,.24,.02,40),0xf4f4f1,[PAD[0],.01,PAD[1]]);pad.castShadow=false;st.label('hand-over',[PAD[0],.05,PAD[1]+.33]);
  const LEN=i=>TOOLS[i][0]?.3:.62,tool=TOOLS.map(([s,l],i)=>{const g=new THREE.Group(),L=LEN(i),add=(r,h,y,c,o={})=>{const m=new THREE.Mesh(new THREE.CylinderGeometry(r,r,h,20),new THREE.MeshStandardMaterial({color:c,...o}));m.position.y=y;m.castShadow=true;g.add(m)};add(.02,L,L/2,0x9aa0a4,{metalness:.8,roughness:.3});add(.062,.26,L+.13,l?0xd8dadb:0x23272a);g.position.set(TX(i),.08,ZR);st.scene.add(g);g.top=L+.2;return g});
  const B=bars(st,{n:4,x:[TX(0)-.4,TX(3)+.4],z:-.72,width:.34,depth:.12,height:.85,color:C.yellow});st.label('belief: which tool is wanted',[TX(0)-.35,1.32,ZR]);const pct=TOOLS.map((_,i)=>st.label('',[TX(i),.08+tool[i].top+.12,ZR]));
  const Q=bars(st,{n:6,x:[-2.04,2.04],z:.38,width:.45,depth:.13,height:.4,color:C.red}),qv=NAMES.map((_,i)=>st.label('',[BX(i),0,.38]));const ql=NAMES.map((n,i)=>st.label(n,[BX(i),.03,.84]));st.label('red: value of each reply',[-.4,.03,1.42]);const say=st.label('',[0,1.25,.2]);say.on=false;
  let p={},s=S0,L=null,avg={},want=0,u=rng(7),busy=null,over=false,hist=[],key='',K=null,ends=[0,0];
  const logCache=new Map(),D=(n,seed)=>{const k=n+','+seed;if(!logCache.has(k))logCache.set(k,logs(n,rng(seed)));return logCache.get(k)};
  const vals=()=>L.Q(s),policy=t=>pick(L.Q(t));
  // on a phone the labels get shorter, so that they stay side by side
  let slim=null;const fit=()=>{const n=st.w<480;if(n===slim)return false;slim=n;ql.forEach((l,i)=>l.text(n?['long?','dark?','1','2','3','4'][i]:NAMES[i]));return true};
  const show=()=>{fit();const b=belief(s),q=vals(),best=pick(q);B.set(b);b.forEach((v,i)=>{pct[i].text((slim?'':`${i+1}: `)+Math.round(v*100)+'%')});const y=q.map(v=>v==null?0:Math.max(0,Math.min(1.25,v)));Q.set(y,y.map((_,i)=>i===best?C.red:0xd9a19d));q.forEach((v,i)=>{qv[i].pos.set(BX(i),.4*y[i]+.13,.38);qv[i].text(v==null?'no data':v.toFixed(2))})};
  const fresh=(w=null)=>{s=S0;hist=[];over=false;busy=null;say.on=false;arm.job=null;let r=u();want=0;while(want<3&&(r-=P0[want])>0)want++;if(w!=null)want=w;tool.forEach((g,i)=>{g.position.set(TX(i),.08,ZR);g.visible=true});arm.grip=.03;arm.tip(...HOME);show()};
  const finish=g=>{over=true;const ok=g===want;ends[1]++;ends[0]+=ok;say.on=true;say.pos.set(PAD[0]-.1,1.15,PAD[1]-.2);say.text(ok?'"Yes, that one."':`"No, I meant tool ${want+1}."`);ui.refresh()};
  const turn=()=>{if(over){fresh();ui.refresh();return}const a=policy(s);if(a<2&&turns(s)<MAX){const lie=u()<WRONG,v=lie?1-TOOLS[want][a]:TOOLS[want][a],w=[['Long.','Short.'],['Dark.','Light.']][a][v];s=next(s,a,v);hist.push(w);say.on=true;say.pos.set(0,1.3,.2);say.text(`"${a?'Dark or light?':'Long or short?'}"  "${w}"`);show();ui.refresh()}
    else{const g=a<2?pick([null,null,...belief(s)])-2:a-2,h=tool[g].top+.08,x=TX(g);say.on=false;busy={g,held:false};arm.play([[x,1.25,ZR],[x,h,ZR],[x,1.25,ZR],[PAD[0],1.25,PAD[1]],[PAD[0],h-.06,PAD[1]]],{once:true,pause:0});ui.refresh()}};
  const compute=()=>{const c=+p.cost,n=NL[+p.n],[look,care]=LEARN[p.how];L=learn(D(n,1),c,look,care);K={me:score(policy,c),promise:Math.max(...L.Q(S0).filter(v=>v!=null)),best:score(t=>pick(exactQ(c).Q(t)),c)}};
  const ex=new Map(),exactQ=c=>{if(!ex.has(c))ex.set(c,exact(c));return ex.get(c)};
  const AV=20,av=(how,n)=>{const k=[how,n,p.cost].join();return avg[k]??=({n:0,s:0})};
  return{
    controls:[{id:'how',type:'choice',label:'What it learned',value:'one',options:[['one','Best reply now'],['full','Q over the dialogue'],['care','Careful Q']]},{id:'n',label:'Logged dialogues',min:0,max:NL.length-1,step:1,value:4,fmt:v=>NL[v].toLocaleString()},{id:'cost',label:'Cost of a question',min:.02,max:.4,step:.02,value:.1,fmt:v=>(+v).toFixed(2)},
      {id:'go',type:'button',go:1,label:'Next turn',disabled:()=>!!busy&&!over,run(){if(!busy||over)turn()}}],
    steps:[
      {text:'Someone needs one of these 4 tools, and the bot does not know which. Yellow: how likely each one is. It may <b>ask</b> “long?” or “dark?” (costs 0.10), or <b>hand over</b> a tool (1 point if right, then it ends). Trained on single replies, it sees no gain in asking and hands over the popular tool. Press <b>Next turn</b>.',set:{how:'one',n:4,cost:.1}},
      {text:'Now Q-learning on whole dialogues. The state is everything said so far. A question is worth more than any tool now, because the answer leads to a better hand-over later. Press <b>Next turn</b> until it hands something over. One answer in 10 is wrong, since people mumble.',set:{how:'full',n:4,cost:.1}},
      {text:'Less data: 1,000 logged dialogues of an old bot that asked and guessed at random. The red values look great, but the true result is far below what they promise. Taking the maximum picks out replies that were lucky a few times.',set:{how:'full',n:2,cost:.1}},
      {text:'Careful Q takes points off replies with little data, a simple version of what CQL does. It promises less and does better. The chart shows the average over 20 different logs, so it is not just this one.',set:{how:'care',n:2,cost:.1}},
      {text:'Your turn. Raise the cost of a question, with 10,000 dialogues. At what cost does the careful bot stop asking and just hand over tool 1? Does that match what the tools are worth without asking (0.40)?',set:{how:'care',n:4,cost:.1}}],
    update(q,ch){p=q;const k=[q.how,q.n,q.cost].join();if(k!==key){key=k;compute();ends=[0,0];u=rng(7);fresh()}},
    frame(dt){if(fit())show();if(arm.job){arm.drive(dt*1.5);const j=arm.job,l=j.way.length;if(busy&&!busy.held&&j.i>=l-3){busy.held=true;arm.grip=.0115}if(busy?.held){const g=tool[busy.g];g.position.set(arm.pos.x,arm.pos.y-g.top,arm.pos.z)}if(j.done){arm.job=null;if(busy){arm.grip=.03;const g=busy.g;busy=null;finish(g);arm.play([[PAD[0],1.35,PAD[1]],HOME],{once:true,pause:0})}}}
      for(const how of['full','care','one'])for(const n of NL){const a=av(how,n);if(a.n<AV){const Lq=learn(D(n,a.n+1),+p.cost,...LEARN[how]);a.s+=score(t=>pick(Lq.Q(t)),+p.cost)[0];a.n++;if(how==='one'&&n===NL.at(-1)&&a.n%5===0)ui.refresh();return}}},
    live(q){const v=vals(),a=pick(v),f=x=>x.toFixed(2),c=+q.cost;return{big:[[f(K.promise),'reward it promises itself'],[f(K.me[0]),'true average reward',K.me[0]<K.best[0]-.1],[Math.round(K.me[1]*100)+'%','right tool handed over'],[f(K.best[0]),'best possible']],
      tex:a<2&&!over?String.raw`Q(s_t,\text{ask})=-${f(c)}+\mathbb E\big[\max_{a'}Q(s_{t+1},a')\big]${q.how==='care'?String.raw`-\tfrac{${CARE}}{\sqrt n}`:''}=${f(v[a])}`:String.raw`Q(s_t,\text{give ${a-1}})=\text{share right in the log}${q.how==='care'?String.raw`-\tfrac{${CARE}}{\sqrt n}`:''}=${f(v[Math.max(2,a)]??0)}`,
      note:hist.length?`State so far: ${hist.join(' ')}`:'State so far: nothing said yet.'}},
    plotLabel:'True average reward against logged dialogues (20 logs each)',
    plot(svg,q){const S=[['full','Q','currentColor'],['care','careful Q','var(--red)'],['one','best reply now','light-dark(#8a7400,#e0bf2e)']].map(([h,label,color])=>({label,color,dots:1,pts:NL.map(n=>[Math.log10(n),av(h,n)]).filter(([,a])=>a.n).map(([x,a])=>[x,a.s/a.n])})).filter(s=>s.pts.length>1);if(!S.length)return void(svg.innerHTML='');chart(svg,{x:[2,4],y:[.2,.8],xl:'log₁₀(dialogues)',yl:'reward',mark:Math.log10(NL[+q.n]),series:S})}}}
dialog.view={eye:[0,3.35,4.45],look:[0,.2,.12]};
