// Lecture 11, clip 3. One network says how noisy the world is. Only several networks show where the model itself is a guess.
import {THREE,C,Arm,chart,rng} from '../stage.js';import {every} from '../kit.js';import {board,follow} from './l11-view.js';
import {TRUE,data,team,train,out,split,N} from './l11-ens.sim.js';
const NS=[12,40,200],STEPS=600,GX=[...Array(61)].map((_,i)=>-1+i/30);
export default function ens(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.003;const b=board(st,{x:[-1,1],y:[-1.5,1.7]}),dots=st.group(),nets=st.group(),mark=st.group();
  b.line(GX.map(x=>[x,TRUE(x)]),{color:C.ink,width:3,opacity:.45});st.label('slow push',[-1.5,.02,1.38]);st.label('fast push',[1.5,.02,1.38]);st.label('slides farther',[-1.35,.02,-1.28]);
  let cur=null,key='',D=[],T=[],k=0,q=null,u=null,curve=null;
  const active=()=>cur.mode==='one'?T.slice(0,1):T;
  function restart(){u=rng(5);D=data(NS[cur.n],cur.sig,rng(12));T=team(D,cur.mode==='one'?'same':cur.mode,u);k=0;dots.wipe();D.forEach(([x,y])=>b.dot(x,y,{parent:dots,r:NS[cur.n]>60?.022:.033}));draw()}
  function draw(){const A=active();nets.wipe();A.forEach(m=>b.line(GX.map(x=>[x,out(m,x)[0]]),{color:C.red,width:A.length>1?2:4,opacity:A.length>1?.65:1,parent:nets,y:.03}));const S=GX.map(x=>split(A,x));curve={noise:S.map((s,i)=>[GX[i],s.noise]),model:S.map((s,i)=>[GX[i],s.model])};point()}
  function point(){q=split(active(),cur.x);mark.wipe();const c=v=>Math.max(-1.5,Math.min(1.7,v)),col=(d,color,s,w)=>st.line([b.at(cur.x+d,c(q.mean-s),.045),b.at(cur.x+d,c(q.mean+s),.045)],{color,width:w,parent:mark});
    st.line([b.at(cur.x,-1.5,.015),b.at(cur.x,1.7,.015)],{color:0x7d8280,width:1.5,parent:mark});col(-.022,C.ink,q.noise,7);if(cur.mode!=='one')col(.022,C.red,q.model,7)}
  const slow=every(.12,()=>{draw();ui.refresh()});
  return{
    controls:[{id:'mode',type:'choice',label:'Which model',value:'one',options:[['one','One network'],['boot','Eight, resampled data'],['same','Eight, same data']]},
      {id:'x',label:'Push speed to ask about',min:-1,max:1,step:.05,value:-.7,fmt:v=>v.toFixed(2)},{id:'n',label:'Pushes to learn from',min:0,max:2,step:1,value:1,fmt:v=>NS[v]},{id:'sig',label:'Noise of the real slide',min:.05,max:.25,step:.05,value:.1,fmt:v=>v.toFixed(2)}],
    steps:[
      {text:'How far does a block slide for each push speed? The grey line is the truth. Black dots are 40 real pushes, slow ones and medium ones, with none in the gap and none on the right. One network (red) learns the slide and also how noisy it is.',set:{mode:'one',x:-.7,n:1,sig:.1}},
      {text:'Ask where there is data. The network reports a noise close to the true 0.10, drawn as the black bar. This is <b>aleatoric</b> uncertainty: the same push gives a different slide each time, and more data will not change that.',set:{mode:'one',x:-.7,n:1,sig:.1}},
      {text:'Ask on the far right, where there is no data. The network still reports a small noise. It is confident, and it is far from the grey line. Its output noise answers "how much do pushes vary?" and never "have I seen this before?".',set:{mode:'one',x:1,n:1,sig:.1}},
      {text:'Now eight networks, each with its own random start and its own resampled copy of the 40 pushes. Near the dots they agree. In the gap and on the right they split up. The spread of their means (red bar) is the <b>epistemic</b> uncertainty.',set:{mode:'boot',x:-.15,n:1,sig:.1}},
      {text:'Give them 200 pushes in the same two places. At the dots the red part shrinks and the black noise stays. In the empty right part the networks are still wrong by more than they admit. Eight networks are a rough estimate, so treat the spread as a warning light and not as an exact error bar.',set:{mode:'boot',x:1,n:2,sig:.1}},
      {text:'Your turn. Does resampling matter? Compare <b>resampled data</b> with <b>same data</b> in the gap and at the far right, first with 12 pushes and then with 200. In the second choice only the random start differs between the networks.',set:{mode:'boot',x:-.15,n:0,sig:.1}}],
    update(p){cur=p;const s=[p.mode==='one'?'same':p.mode,p.n,p.sig].join();if(s!==key){key=s;restart()}else draw()},
    frame(dt){if(k<STEPS){const n=Math.min(8,STEPS-k);T.forEach(m=>train(m,n,u));k+=n;if(k>=STEPS){draw();ui.refresh()}else slow(dt)}follow(arm,b.at(cur.x,q.mean,.09),dt,2.2)},
    live(p){const e=Math.abs(q.mean-TRUE(p.x)),one=p.mode==='one',f=v=>v.toFixed(2);return{big:[[f(q.noise),'noise the model reports (aleatoric)'],[one?'–':f(q.model),one?'model disagreement needs several models':'disagreement of the eight (epistemic)',!one&&q.model>.1],[f(e),'real error of the prediction',e>.2]],
      tex:one?String.raw`p(s'\mid s,a)=\mathcal N(\mu,\sigma^2)=\mathcal N(${f(q.mean)},\ ${f(q.noise)}^2)`:String.raw`\underbrace{\tfrac18\textstyle\sum_i\sigma_i^2}_{\text{noise}}+\underbrace{\tfrac18\textstyle\sum_i(\mu_i-\bar\mu)^2}_{\text{disagreement}}=${f(q.noise)}^2+${f(q.model)}^2`,
      note:k<STEPS?`Training: step ${k} of ${STEPS}.`:'Trained for 600 steps.'}},
    plotLabel:'Reported noise and disagreement for every push speed',
    plot(svg,p){chart(svg,{x:[-1,1],y:[0,.6],xl:'push speed',yl:'standard deviation',mark:p.x,series:[{pts:curve.noise,color:'currentColor',label:'noise'},...(p.mode==='one'?[]:[{pts:curve.model,color:'var(--red)',label:'disagreement'}])]})}}}
ens.view={eye:[0,5.9,4.1],look:[0,.1,-.25]};
