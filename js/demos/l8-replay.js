// Clip 1: the same Q-learning update fed by the last step, by 8 arms, or by a replay buffer. The sheet is the value estimate over time.
import {THREE,C,rng,chart} from '../stage.js';import {surface,bars,ball,ramp} from '../kit.js';import {Learner,W,LR} from './l8-replay.sim.js';
const X=s=>3*s,H=.36,N=48,Z0=-3.3,Z1=1.1,EVERY=40,caps=[30,100,300,1000,3000,10000];
export default function replay(st,ui){
  let learn=new Learner(rng,2),rows=[],errs=[],p={src:'last',L:600,B:32,cap:4},acc=0,show=0;
  const S=[...Array(N+1)].map((_,i)=>-1+2*i/N),truth=S.map(s=>{const k=(s+1)*20,i=Math.min(39,Math.floor(k));return W.V[i]+(W.V[i+1]-W.V[i])*(k-i)});
  const put=()=>{const v=S.map(s=>learn.value(s));rows.unshift(v);if(rows.length>N+1)rows.pop();errs.push([learn.t,learn.error()]);if(errs.length>170)errs.shift()};
  const cfg=()=>({src:p.src,L:+p.L,B:+p.B,cap:caps[+p.cap]});
  const go=n=>{for(let i=0;i<n;i++){learn.step(cfg());if(learn.t%EVERY===0)put()}};put();go(4000);
  const sheet=surface(st,{x:[-3,3],z:[Z0,Z1],n:N}),draw=()=>{const at=(x,z)=>{const r=rows[Math.min(rows.length-1,Math.round((Z1-z)/(Z1-Z0)*N))];return r[Math.round((x+3)/6*N)]};
    sheet.set((x,z)=>Math.max(-.2,Math.min(2.6,H*at(x,z))),(x,z)=>ramp(Math.abs(at(x,z)-truth[Math.round((x+3)/6*N)])/1.6,C.red))};
  st.line(S.map((s,i)=>[X(s),H*truth[i],Z1+.02]),{width:6});st.label('true value',[-2.55,H*3.4+.35,Z1]);st.label('older versions',[2.5,1.7,Z0+.3]);st.label('network now',[3,.75,Z1]);
  const floor=st.mesh(new THREE.BoxGeometry(6.3,.06,1.5),C.table,[0,-.04,2]);floor.castShadow=false;
  for(const[s,t]of[[-.6,'bin, reward 0.7'],[.6,'bin, reward 1']]){st.mesh(new THREE.BoxGeometry(1.2,.02,.3),C.yellow,[X(s),0,2.45]);st.label(t,[X(s),.02,2.62])}
  const mem=bars(st,{n:40,x:[-3.075,3.075],z:1.55,height:.5,color:C.ink,width:.9}),arms=[...Array(8)].map(()=>ball(st,[0,.08,2.05],{r:.1})),picks=[...Array(64)].map(()=>ball(st,[0,.05,1.8],{color:C.yellow,r:.045}));const la=st.label('arm',[0,.3,2.1]);
  const late=()=>{const z=errs.slice(-50);return z.reduce((a,e)=>a+e[1],0)/z.length};
  return{
    controls:[{id:'src',type:'choice',label:'What each update uses',value:'last',options:[['last','Last step only'],['arms','8 arms at once'],['buffer','Replay buffer']]},
      {id:'L',label:'Steps before the arm changes area',min:20,max:1000,step:20,value:600},{id:'cap',label:'Buffer size, steps kept',min:0,max:5,step:1,value:4,fmt:v=>caps[v].toLocaleString()},{id:'B',label:'Batch size from the buffer',min:1,max:64,step:1,value:32}],
    steps:[
      {text:'The arm (red ball) works in one area for about 600 steps, then moves to another. Each update uses only the step it just took. The front edge of the sheet is the network now, and rows behind it are older versions. Black is the true value.',set:{src:'last',L:600}},
      {text:'Red patches are far from the truth. The network gets good where the arm is and ruins what it knew elsewhere, because neighboring steps all pull the shared weights the same way. That is what "correlated samples" does.',set:{src:'last',L:600}},
      {text:'Same update, but now the arm changes area every 100 steps. Give it a moment. The ridges fade and the error drops, although nothing about the math changed. Only the order of the data did.',set:{src:'last',L:100}},
      {text:'Real work is not shuffled, so go back to 600. First fix on the slides: run 8 arms in different areas and update on all 8 steps at once. The batch (yellow) now covers more of the rail.',set:{src:'arms',L:600}},
      {text:'Second fix: one arm, but keep the last 3,000 steps (black bars show where they are) and train on 32 random ones. Old areas stay in the mix, so the network keeps them.',set:{src:'buffer',L:600,cap:4,B:32}},
      {text:'Your turn. This buffer keeps 100 steps, all from the area the arm is in, so it forgets like before. Find the smallest buffer that holds the error under about 0.6 for a while.',set:{src:'buffer',L:600,cap:1,B:32}}],
    update(q){p=q},
    frame(dt){acc+=dt*(st.paused?250:900);const n=Math.floor(acc);acc-=n;go(n);const a=p.src==='arms'?8:1;
      arms.forEach((b,i)=>{b.visible=i<a;const x=X(learn.arms[i].s);b.position.x+=(x-b.position.x)*Math.min(1,dt*14)});la.pos.x=arms[0].position.x;la.text(a>1?'8 arms':'arm');
      const c=new Array(40).fill(0),src=p.src==='buffer'?learn.buf:[];for(const t of src)c[Math.min(39,Math.floor((t[0]+1)*20))]+=1/src.length;mem.group.visible=!!src.length;mem.set(c.map(v=>Math.min(1,v*9)));
      picks.forEach((b,i)=>{const t=learn.batch[i];b.visible=!!t;if(t)b.position.x=X(t[0])});draw();show+=dt;if(show>.35){show=0;if(!st.paused)ui.refresh()}},
    live(){const s=learn.batch.map(t=>t[0]),n=s.length,w=n?Math.max(...s)-Math.min(...s):0,e=late(),mem=p.src==='buffer'?Math.min(learn.buf.length,caps[+p.cap]):0;
      return{big:[[e.toFixed(2),'value error, last 2,000 steps',e>.8],[Math.round(w*50)+'%','of the rail covered by this batch',w<.2],[mem?mem.toLocaleString():'0','old steps in memory'],[learn.t.toLocaleString(),'updates so far']],
        tex:String.raw`\phi\leftarrow\phi-${LR}\cdot\tfrac{1}{${n}}\sum_{i=1}^{${n}}\tfrac{dQ_\phi}{d\phi}(s_i,a_i)\big(Q_\phi(s_i,a_i)-[r_i+${W.gamma}\max_{a'}Q_\phi(s'_i,a')]\big)`}},
    plotLabel:'Value error against updates',
    plot(svg){const a=errs[0][0],b=errs.at(-1)[0];chart(svg,{x:[a,b],y:[0,Math.max(2,...errs.map(e=>e[1]))],xl:'updates',yl:'value error',series:[{pts:errs,color:'var(--red)',label:'network'}]})}}}
replay.view={eye:[-2.6,5.6,7.6],look:[0,.35,-.2]};
