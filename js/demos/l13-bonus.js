// Clip 3: a count bonus on a small grid. The arm's gripper moves one cell at a time and learns with Q-learning on r + beta*B(N).
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {NX,NZ,WALLS,START,GOAL,SMALL,PAY,id,cells,isWall,agent} from './l13-bonus.sim.js';
const S=.33,BS=[0,.001,.003,.01,.03,.05,.1,.15,.2,.3,1],MAX=2000,RUNS=12,cache=new Map(); // beta slider positions
const curve=(b,form)=>{const k=b+form;if(!cache.has(k))cache.set(k,{n:0,sum:new Float64Array(41),big:0,b,form});return cache.get(k)};
const work=c=>{const a=agent({beta:c.b,form:c.form},rng(900+c.n));for(let t=1;t<=MAX;t++){a.act();if(t%50===0)c.sum[t/50]+=a.seen/cells;if(t===1000)c.h=a.hits}c.sum[0]+=1/cells;c.big+=a.hits-c.h;c.n++};
// root sign without \sqrt, whose svg clashes with the chart styles in the live panel
const root=x=>String.raw`\surd\overline{\,${x}\,}`;
export default function bonus(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;const T=tiles(st,{nx:NX,nz:NZ,size:S,gap:.02}),at=s=>T.at(s%NX,s/NX|0);
  for(const w of WALLS){const[x,z]=T.at(...w),m=st.mesh(new THREE.BoxGeometry(S-.01,.24,S-.01),0x5b6266,[x,.12,z]);T.tile(...w).set({h:.02})}
  const pt=c=>T.at(...c),g=pt(GOAL),s0=pt(START),sm=pt(SMALL),ring=(p,r)=>{const m=st.mesh(new THREE.TorusGeometry(r,.022,10,36),C.ink,[p[0],.09,p[1]]);m.rotation.x=-Math.PI/2};ring(g,.13);ring(sm,.08);
  st.label('start',[s0[0]-.1,.1,s0[1]-.32]);st.label('big prize: 1',[g[0],.1,g[1]+.36]);st.label(`small prize: ${PAY}`,[sm[0],.1,sm[1]+.36]);
  let A=null,p={},sig='',seed=1,q=[],to=null,skip=0,tick=0,recent=[];
  const beta=()=>BS[+p.beta];
  function fresh(){A=agent({beta:beta(),form:p.form},rng(seed));to=null;recent=[];paint();arm.job=null}
  function paint(){const mx=Math.max(1e-9,A.bonus(-1)||0),top=Math.max(...A.N);for(let s=0;s<NX*NZ;s++){if(isWall(s))continue;const n=A.N[s];T.all[s].set({color:n?ramp(Math.min(1,Math.log(1+n)/Math.log(1+Math.max(40,top))),C.red):[1,.66,0],h:.05,text:n?n>999?(n/1000).toFixed(1)+'k':n:'',ink:n>.35*Math.max(40,top)?'#fff':'#111'})}}
  function act(){const e=A.act();recent.push(e.to===id(...GOAL)?1:0);if(recent.length>500)recent.shift();return e}
  return{
    controls:[{id:'beta',label:'Bonus weight β',min:0,max:10,step:1,value:0,fmt:v=>String(BS[+v])},{id:'form',type:'choice',label:'Bonus formula',value:'mbie',options:[['ucb','√(2 ln n / N)'],['mbie','√(1/N)'],['beb','1/N']]},
      {id:'skip',type:'button',go:1,label:'Skip 500 steps',run(){skip+=500}},{id:'new',type:'button',label:'Start over',run(){seed++;fresh()}}],
    steps:[
      {text:'The gripper moves one cell per step. Numbers count visits, and yellow cells were never visited. Reward is 0 everywhere except at two prizes. With no bonus, Q-learning starts with random moves. Press <b>Skip 500 steps</b> a few times.',set:{beta:0,form:'mbie'},run(){seed=3;sig='';skip=300}},
      {text:'It found the small prize and stopped looking. Its Q-values say that is the best thing there is, and nothing in the reward tells it otherwise. The big prize behind two walls pays ten times more.',set:{beta:0,form:'mbie'},run(){seed=3;sig='';skip=2000}},
      {text:'Now add a bonus to the reward: $r^+=r+\\beta\\sqrt{1/N(s)}$. A new cell feels like a small prize, and that feeling fades with every visit. The arm works its way through the gaps and finds the big prize.',set:{beta:3,form:'mbie'},run(){seed=3;sig='';skip=600}},
      {text:'Make the bonus 100 times bigger. It still sees every cell, but it hardly ever collects the prize. The bonus drowns out the real reward, so it keeps wandering. This is the weak point on the slide: you must tune the weight.',set:{beta:10,form:'mbie'},run(){seed=3;sig='';skip=2000}},
      {text:'Your turn. Each change runs 3,000 new steps. Find the largest $\\beta$ that still collects 10 or more big prizes in the last 500 steps. Then do the same with the other two formulas. Which one forgives a large weight best?',set:{beta:9,form:'mbie'},run(){seed=3;sig='';skip=3000}}],
    update(v,ch){p=v;const s=v.beta+v.form;if(s!==sig){const k=ch&&'beta'in ch&&'form'in ch?skip:0;sig=s;fresh();skip=k||(ch&&!('beta'in ch&&'form'in ch)?3000:0)}},
    frame(dt){if(!A)return;
      if(skip>0){const n=Math.min(skip,120);for(let i=0;i<n;i++)act();skip-=n;to=null;paint();if(!skip)ui.refresh()}
      else{ // follow the agent cell by cell; lift and fly back after a reset
        if(arm.job){arm.drive(dt);if(arm.job.done)arm.job=null}
        else{let left=dt;while(left>0){if(!to){const[x,z]=at(A.s);if(Math.hypot(arm.pos.x-x,arm.pos.z-z)>S*1.2||arm.pos.y>.3){arm.play([[x,.12,z]],{once:true,pause:0});break}const e=act();to=[...at(e.to),e.reset]}
          const dx=to[0]-arm.pos.x,dz=to[1]-arm.pos.z,d=Math.hypot(dx,dz),m=left*2.6;if(m>=d){arm.tip(to[0],.12,to[1]);left-=Math.max(d/2.6,.04);to=null}else{arm.tip(arm.pos.x+dx/d*m,.12,arm.pos.z+dz/d*m);left=0}}}}
      const t0=performance.now(),Q=[curve(0,'mbie'),curve(beta(),p.form)].filter(c=>c.n<RUNS);if(Q.length&&skip<=0){work(Q[0].n>Q.at(-1).n?Q.at(-1):Q[0])}
      if((tick+=dt)>.25){tick=0;paint();ui.refresh()}},
    live(){const s=A.s,n=A.N[s],b=beta(),h=recent.reduce((a,b)=>a+b,0),f=v=>v===0?'0':v<.001?v.toExponential(1):v.toFixed(3),B={ucb:String.raw`${root(`2\\ln ${Math.max(2,A.t)}/${n}`)}`,mbie:String.raw`${root('1/'+n)}`,beb:String.raw`\tfrac{1}{${n}}`}[p.form];
      return{big:[[A.t.toLocaleString(),'steps taken'],[Math.round(100*A.seen/cells)+'%','of cells visited',A.seen/cells<.6&&A.t>500],[A.found||'not yet','step that first reached the big prize',!A.found&&A.t>1000],[h,'big prizes in the last 500 steps',h<10&&A.t>1500]],
      tex:String.raw`r^+=r+\beta\,\mathcal B(N(s))=0+${b}\times${B}=${f(A.bonus(s))}\quad\text{here, visit ${n}}`,note:''}},
    plotLabel:'Share of cells visited against steps, average of 12 runs',
    plot(svg){const w=curve(beta(),p.form),o=curve(0,'mbie'),P=c=>Array.from(c.sum,(v,i)=>[i*50,v/c.n]),S=[];if(o.n)S.push({pts:P(o),color:'currentColor',label:'no bonus',dash:1});if(w!==o&&w.n)S.push({pts:P(w),color:'var(--red)',label:'with bonus'});if(S.length)chart(svg,{x:[0,MAX],y:[0,1],xl:'steps',yl:'share of cells visited, average of 12 runs',mark:Math.min(MAX,A.t),series:S})}}}
bonus.view={eye:[.6,5.3,4.9],look:[0,.5,-.35]};
