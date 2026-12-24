// Clip 4: overestimation. Height is the value estimate everywhere, so the guesses and the two histograms share one axis.
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';import {truth,draw,average,BEST} from './l8-over.sim.js';
const MAX=30,H=2,NB=34,lo=-.1,hi=1.6,Ms=[1,2,3,5,8,12,16,20,25,30],DRAWS=3000;
export default function over(st,ui){
  const g=st.group(),box=(w,h,d,c,x,y,z,o={})=>{const m=st.mesh(new THREE.BoxGeometry(w,h,d),c,[x,y,z],o);g.add(m);return m};
  const floor=box(7.2,.06,2.4,C.table,.2,-.04,0);floor.castShadow=false;
  let rowA,rowB,n=0,lines=st.group();
  const wall=box(7,.02,.02,C.ink,.2,H*BEST,.75);wall.castShadow=false;st.label('true best value',[-3.1,H*BEST+.2,.75]);
  const hist=(x,z,c)=>Array.from({length:NB},(_,i)=>box(1,H*(hi-lo)/NB*.86,.3,c,x,H*(lo+(i+.5)*(hi-lo)/NB),z)),hx=[1.05,2.45],hs=hist(hx[0],.2,C.red),hd=hist(hx[1],.2,C.yellow);for(const x of hx)box(.03,H*1.45,.03,0x55595c,x-.03,H*.72,.2);
  st.label('red’s own max',[hx[0]+.4,.12,.75]);st.label('yellow at red’s pick',[hx[1]+.6,.12,.75]);const la=st.label('red picks this',[0,0,0]);
  const dots=[C.red,C.yellow].map((c,i)=>st.mesh(new THREE.SphereGeometry(.09,20,14),c,[hx[i]-.03,1,.42])),avg=[0,1].map(i=>{const m=box(1.05,.03,.05,C.ink,hx[i]+.5,1,.4);return m});
  let q=[],u=rng(3),res=null,now=null,t=0,curve=[],sig='',a=[],b=[];
  const build=m=>{if(rowA){for(const r of[rowA,rowB])st.scene.remove(r.group)}const w=Math.min(1.75,.2+m*.17);rowA=bars(st,{n:m,x:[-1.45-w,-1.45+w],z:.45,depth:.26,color:C.red,height:H});rowB=bars(st,{n:m,x:[-1.45-w,-1.45+w],z:-.45,depth:.26,color:C.yellow,height:H});a=new Array(m).fill(0);b=new Array(m).fill(0);n=m};
  const next=p=>{now=draw(u,q,+p.sigma,+p.rho)};
  return{
    controls:[{id:'m',label:'Candidate grasps',min:1,max:MAX,step:1,value:10},{id:'sigma',label:'Size of the errors',min:0,max:.3,step:.01,value:.15,fmt:v=>(+v).toFixed(2)},{id:'gap',label:'Best grasp minus worst',min:0,max:.6,step:.02,value:0,fmt:v=>(+v).toFixed(2)},{id:'rho',label:'How alike the two errors are',min:0,max:1,step:.05,value:0,fmt:v=>(+v).toFixed(2)}],
    steps:[
      {text:'Ten candidate grasps, all truly worth 0.70 (thin black line). Each red bar is a network’s guess: right on average, off by about 0.15 each time. Q-learning uses the tallest red bar as its target. Watch where that bar lands. Leave yellow for later.',set:{m:10,sigma:.15,gap:0,rho:0}},
      {text:'The red pile on the right collects 3,000 such targets. Their average (black bar) is about 0.93. No grasp is worth that much. The max picks whichever guess happened to err upward, so $E[\\max(X_1,X_2)]\\ge\\max(E[X_1],E[X_2])$.',set:{m:10,sigma:.15,gap:0,rho:0}},
      {text:'More candidates, more chances for a lucky error. With 30 grasps the average target is about 1.0. Drag the slider down to 1 and the problem disappears, because then there is nothing to choose.',set:{m:30,sigma:.15,gap:0,rho:0}},
      {text:'Double Q-learning: red chooses the grasp, a second network (yellow) says what it is worth. Yellow’s errors have nothing to do with red’s luck, so the yellow pile centers on 0.70 again.',set:{m:10,sigma:.15,gap:0,rho:0}},
      {text:'In a real DQN the second network is the target network, an older copy of the first. Their errors are alike. At 0.80 alike, 80% of the bias is still there. That is why double Q-learning in practice reduces overestimation without removing it.',set:{m:10,sigma:.15,gap:0,rho:.8}},
      {text:'Your turn. Real grasps differ, so here the worst is 0.30 below the best. Make the yellow average land below 0.70 by at least 0.05. What did red do wrong when that happens?',set:{m:10,sigma:.15,gap:.3,rho:.8}}],
    update(p){const s=[p.m,p.sigma,p.gap,p.rho].join();if(s===sig)return;sig=s;q=truth(+p.m,+p.gap);if(n!==+p.m)build(+p.m);
      const v=rng(7),cs=new Array(NB).fill(0),cd=new Array(NB).fill(0),bin=x=>Math.max(0,Math.min(NB-1,Math.floor((x-lo)/(hi-lo)*NB)));res={single:0,double:0,real:0};for(let i=0;i<DRAWS;i++){const d=draw(v,q,+p.sigma,+p.rho);cs[bin(d.single)]++;cd[bin(d.double)]++;for(const k in res)res[k]+=d[k]/DRAWS}
      const put=(h,c,x)=>{const m=Math.max(...c);h.forEach((b,i)=>{const L=1.05*c[i]/Math.max(m,DRAWS*.16);b.visible=c[i]>0;b.scale.x=Math.max(.004,L);b.position.x=x+L/2})};put(hs,cs,hx[0]);put(hd,cd,hx[1]);[res.single,res.double].forEach((r,i)=>avg[i].position.y=H*r);
      curve=Ms.map(m=>[m,average(rng(11),truth(m,+p.gap),+p.sigma,+p.rho,500)]);
      lines.wipe();const xs=rowA.group.children.map(c=>c.position.x),w=xs.length>1?(xs[1]-xs[0])/2:.15;st.line([[xs[0]-w,H*q[0],.62],...xs.map((x,i)=>[x,H*q[i],.62]),[xs.at(-1)+w,H*q.at(-1),.62]],{width:5,parent:lines});next(p);t=0},
    frame(dt,_,p){t+=dt;if(t>1.5&&!st.paused){t=0;next(p)}const k=st.paused?1:Math.min(1,dt*9);a=a.map((v,i)=>v+(now.A[i]-v)*k);b=b.map((v,i)=>v+(now.B[i]-v)*k);rowA.set(a.map(v=>Math.max(0,v)),a.map((_,i)=>i===now.k?0xff5a50:0x8f1d18));rowB.set(b.map(v=>Math.max(0,v)),b.map((_,i)=>i===now.k?C.yellow:0x9a8a35));
      la.pos.set(rowA.x(now.k),H*Math.max(0,a[now.k])+.22,.45);dots[0].position.y+=(H*now.single-dots[0].position.y)*k;dots[1].position.y+=(H*now.double-dots[1].position.y)*k},
    live(p){const f=v=>v.toFixed(2),d=(v,s=v-BEST)=>Math.abs(s)<.005?'about right':(s>0?'+':'−')+Math.abs(s).toFixed(2);return{big:[[f(res.single),`average max of red (${d(res.single)})`,res.single-BEST>.05],[f(res.double),`average double Q (${d(res.double)})`,Math.abs(res.double-BEST)>.05],[f(res.real),'true value of the grasps red picks'],[f(BEST),'true value of the best grasp']],
      tex:String.raw`E[\max_{a'}Q_A(a')]=${f(res.single)}\qquad E[Q_B(\arg\max_{a'}Q_A(a'))]=${f(res.double)}\qquad \max_{a'}Q(a')=${f(BEST)}`}},
    plotLabel:'Average target against the number of candidate grasps',
    plot(svg,p){const top=Math.max(1.05,...curve.map(c=>c[1].single)),bot=Math.min(.6,...curve.map(c=>c[1].double));chart(svg,{x:[1,MAX],y:[bot,top],xl:'candidate grasps',yl:'average target',mark:+p.m,series:[{pts:[[1,BEST],[MAX,BEST]],color:'currentColor',label:'true best',dash:1},{pts:curve.map(c=>[c[0],c[1].single]),color:'var(--red)',label:'max'},{pts:curve.map(c=>[c[0],c[1].double]),color:'light-dark(#8a7400,#e0bf2e)',label:'double Q'}]})}}}
over.view={eye:[-.4,2.7,7],look:[.2,1,0]};
