// Clip 2: learning to learn. Touch a new panel a few times and guess its whole shape, with and without what earlier panels taught.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {surface,ramp,ball} from '../kit.js';import {fly} from './l22-fly.js';import * as O from './l22-touch.sim.js';
const KS=[1,2,3,4,5,6,8,10,12],Y=.1;let ALL=null;const memo=new Map();
export default function touchDemo(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.002;ALL??=O.scan(60,rng(2));
  const flat=ramp(0),sf=surface(st,{x:O.X,z:O.Z,n:36,opacity:.9}),wire=st.group(),pts=st.group(),l1=st.label('the guess',[-1.5,.4,1.05]),l2=st.label('true panel',[1.5,.4,1.05]);
  let p={},seed=6,f=null,D=[],th=null,w=null,err=0,sig='',shape='';
  const theta=q=>O.metaTrain(ALL.slice(0,+q.n));
  const curveOf=(key,kind,t)=>{const k=key+kind;if(!memo.has(k))memo.set(k,KS.map(n=>[n,O.test(t,n,kind,rng(9),30)]));return memo.get(k)};
  function build(q){const s=q.kind+seed;if(s!==shape){shape=s;const u=rng(seed*31+7);f=O.panel(q.kind,u);D=O.touch(f,O.spread(12,seed*3),u);wire.wipe();const N=26;
      for(let j=0;j<=6;j++){const z=O.Z[0]+(O.Z[1]-O.Z[0])*j/6;st.line(Array.from({length:N+1},(_,i)=>{const x=O.X[0]+(O.X[1]-O.X[0])*i/N;return[x,Y+f(x,z)+.006,z]}),{width:2,parent:wire})}
      for(let i=0;i<=8;i++){const x=O.X[0]+(O.X[1]-O.X[0])*i/8;st.line(Array.from({length:N+1},(_,j)=>{const z=O.Z[0]+(O.Z[1]-O.Z[0])*j/N;return[x,Y+f(x,z)+.006,z]}),{width:2,parent:wire})}}
    th=theta(q);const T=D.slice(0,+q.k);w=O.adapt(th,T);err=O.error(w,f);const e=(x,z)=>Math.min(1,Math.abs(O.predict(w,x,z)-f(x,z))/.16);sf.set((x,z)=>Y+O.predict(w,x,z),(x,z)=>ramp(.12+.88*e(x,z),C.red));
    pts.wipe();for(const[x,z,h]of T){const m=new THREE.Mesh(new THREE.SphereGeometry(.055,20,14),new THREE.MeshStandardMaterial({color:C.yellow,roughness:.5}));m.position.set(x,Y+h+.03,z);m.castShadow=true;pts.add(m)}
    fly(arm,T.flatMap(([x,z,h])=>[[x,Y+h+.45,z],[x,Y+h+.05,z],[x,Y+h+.45,z]]),{once:true})}
  return{
    controls:[{id:'kind',type:'choice',label:'New panel',value:'press',options:[['press','Same family'],['wave','A shape never seen']]},
      {id:'k',label:'Touches on the new panel',min:1,max:12,step:1,value:4},{id:'n',label:'Earlier panels scanned',min:0,max:60,step:1,value:0},{id:'new',type:'button',go:1,label:'New panel',run(){seed++;build(p)}}],
    steps:[
      {text:'A new pressed panel lies on the table. Black lines: its true shape, hidden from the robot. The arm touches it 4 times (yellow) and has to guess the whole surface. It has seen no other panel, so it only knows that surfaces are smooth. Red parts of the guess are wrong.',set:{kind:'press',k:4,n:0},run(){seed=6}},
      {text:'Same panel, same 4 touches. This learner has scanned 40 other panels from the same press before. It knows what such panels look like and how they differ: two bumps of different height and a twist. Four touches are enough to pin that down.',set:{kind:'press',k:4,n:40},run(){seed=6}},
      {text:'Those 40 panels are the meta-training set. With only 2 of them, the learner has little to go on, and the guess gets worse. More <i>tasks</i> make the learner better. More touches make it better on <i>this</i> panel.',set:{kind:'press',k:4,n:2},run(){seed=6}},
      {text:'Now a corrugated sheet, which is not in the family. The learner still expects two bumps and bends the guess that way. On such sheets it does worse than the learner from scratch, even after 12 touches. Meta-learning helps for tasks like the ones it saw.',set:{kind:'wave',k:6,n:40},run(){seed=6}},
      {text:'Your turn. Back in the family with 40 panels. How many touches does the meta-learner need to get under 4 mm on average? How many from scratch? The chart shows both.',set:{kind:'press',k:1,n:40},run(){seed=14}}],
    update(q){p=q;const s=[q.kind,q.k,q.n,seed].join();if(s===sig)return;sig=s;build(q)},
    frame(dt){arm.drive(dt)},
    live(q){const a=curveOf('m'+q.n,q.kind,th),at=k=>{for(let i=1;i<KS.length;i++)if(k<=KS[i]){const t=(k-KS[i-1])/(KS[i]-KS[i-1]);return a[i-1][1]*(1-t)+a[i][1]*t}return a[0][1]};
      return{big:[[err.toFixed(1)+' mm','average error on this panel',err>8],[at(+q.k).toFixed(1)+' mm','average over 30 new panels'],[q.k+(+q.k===1?' touch':' touches'),!+q.n?'and no earlier panels':`and ${q.n} earlier panels`]],
      tex:!+q.n?String.raw`\theta^\star=\arg\min_\theta\ \mathcal L(\theta,\mathcal D^{tr}),\qquad \mathcal D^{tr}=\{${q.k}\text{ ${+q.k===1?'touch':'touches'}}\}`:String.raw`\theta^\star=\arg\min_\theta\sum_{i=1}^{${q.n}}\mathcal L(\phi_i,\mathcal D^{ts}_i),\quad \phi_i=f_\theta(\mathcal D^{tr}_i),\qquad \text{now: }\phi=f_{\theta^\star}(${q.k}\text{ ${+q.k===1?'touch':'touches'}})`,note:+q.n?'θ is the average earlier panel and how panels vary around it. This simple model estimates both straight from the scans, as a shortcut for the minimisation above.':''}},
    plotLabel:'Average error on new panels against the number of touches',
    plot(svg,q){const s=curveOf('s',q.kind,O.scratch()),m=curveOf('m'+q.n,q.kind,th);chart(svg,{x:[1,12],y:[0,q.kind==='press'?20:28],xl:'touches on the new panel',yl:'average error on new panels, mm',mark:+q.k,series:[{pts:s,color:'currentColor',label:'from scratch',dash:1},...(+q.n?[{pts:m,color:'var(--red)',label:'meta-learned'}]:[])]})}}}
touchDemo.view={eye:[1.3,4.1,4.7],look:[0,.5,-.25]};
