// 2026 lecture 8: value moves back along the corridor by n cells for each target copy.
import {THREE,C,rng,chart} from '../stage.js';import {ball,ramp} from '../kit.js';import {Corridor,wait} from './l8-prop.sim.js';
const Ns=[100,300,1000,3000,10000,30000],H=1.35,time=s=>s<60?`${Math.round(s)} s`:s<3600?`${Math.round(s/60)} min`:`${(s/3600).toFixed(1)} h`;
export default function prop(st,ui){
  const g=st.group(),cell=(w,x,z,c,h=.06)=>{const m=new THREE.Mesh(new THREE.BoxGeometry(w*.94,1,w*.94),new THREE.MeshStandardMaterial({color:c,roughness:.75}));m.castShadow=m.receiveShadow=true;m.position.set(x,h/2,z);m.scale.y=h;g.add(m);return m};
  const bot=ball(st,[0,.2,0],{r:.12}),ls=st.label('start S',[0,0,0]),lg=st.label('+1',[0,0,0]),lold=st.label('target copy',[0,0,0]),ld=st.label('dark: falls, episode ends',[0,.1,-1]),lines=st.group();
  let sim=null,P=null,X=[],top=[],W=.6,sig='',last=null,t=0,walk=0,clock=0,name='';
  const build=D=>{g.wipe();W=Math.min(.62,6.2/(D+1));X=Array.from({length:D+1},(_,i)=>(i-D/2)*W);top=X.map((x,i)=>{cell(W,x,-W,0x5b6166,.03);cell(W,x,W,0x5b6166,.03);return cell(W,x,0,i===D?C.yellow:0xf1f1ee)});ls.pos.set(X[0],.02,W*1.75);lg.pos.set(X[D],H+.25,0);ld.pos.set(X[Math.ceil(D/2)],.02,W*1.75);top[D].scale.y=H;top[D].position.y=H/2;bot.scale.setScalar(Math.min(1,W/.5))};
  const total=()=>Math.max(1500,(wait(+P.D,Ns[+P.N],+P.n)+300)*1.15);
  const fresh=()=>{if(sim&&sim.hist.length>10)last={pts:sim.hist,name};build(+P.D);sim=new Corridor(rng,{D:+P.D,N:Ns[+P.N],n:+P.n});name=`N ${Ns[+P.N].toLocaleString()}, n ${P.n}, K ${P.K}`;t=walk=0};
  return{
    controls:[{id:'N',label:'N, updates between copies',min:0,max:5,step:1,value:4,fmt:v=>Ns[v].toLocaleString()},{id:'n',label:'n, real rewards in the target',min:1,max:8,step:1,value:1},{id:'K',label:'K, updates per robot step',min:1,max:16,step:1,value:1},{id:'D',label:'Moves from S to the reward',min:3,max:14,step:1,value:7}],
    steps:[
      {text:'The corridor from the slides. The only reward is +1 at the end, and tile height is the learned value. The target copy starts at zero, so at first only the last cell before the reward can learn. The yellow line is the copy used for targets.',set:{N:4,n:1,K:1,D:7}},
      {text:'Each copy moves the value one cell back. With a copy every 10,000 updates (gradient steps), the start S sees nothing before update 60,000. At 10 robot steps per second that is 1.7 hours during which the robot has no reason to go right.',set:{N:4,n:1,K:1,D:7}},
      {text:'Use 4-step returns. Now each copy carries value 4 cells, so S waits for one copy: 10,000 updates. This speedup is why n-step returns help so much early in training. They are only right if the stored actions match the current policy.',set:{N:4,n:4,K:1,D:7}},
      {text:'Or keep $n=1$ and make 8 updates per robot step. The total number of updates is the same as at the start, but the robot needs 8 times fewer steps. K is the update-to-data ratio (UTD). In a real network, too high a K overfits the small buffer. This small table cannot show that.',set:{N:4,n:1,K:8,D:7}},
      {text:'Your turn. The reward is 14 moves away and you have 10 minutes of robot time at 10 steps per second. Find two different settings that get value to S in time. What does each one risk with a real network?',set:{N:4,n:1,K:1,D:14}}],
    update(p){P={...p};const s=[p.N,p.n,p.K,p.D].join();if(s!==sig){sig=s;fresh()}},
    frame(dt){const T=total();t=Math.min(T,t+dt*T/7);const k=Math.floor(t)-sim.t;if(k>0){const parts=4;for(let i=0;i<parts;i++){sim.run(Math.floor(k*(i+1)/parts)-Math.floor(k*i/parts));}sim.hist.push([sim.t,sim.v[0]/sim.truth(0)])}
      const D=sim.D;for(let i=0;i<D;i++){const h=.04+H*sim.v[i];top[i].scale.y=h;top[i].position.y=h/2;top[i].material.color.setRGB(...ramp(sim.v[i]*.9,C.yellow))}
      lines.wipe();const pts=[];for(let i=0;i<D;i++)pts.push([X[i]-W/2,.06+H*sim.old[i],W*.5],[X[i]+W/2,.06+H*sim.old[i],W*.5]);st.line(pts,{color:0xd9b300,width:5,parent:lines});lold.pos.set(X[D-1]-W*.3,.06+H*sim.old[D-1]+.28,W*.5);lold.on=sim.copies>0&&D>3;
      walk=sim.first!=null?Math.min(D,walk+dt*3.2):0;if(walk>=D&&!st.paused){walk=D}const i=Math.floor(walk),f=walk-i,hh=j=>j>=D?H:.04+H*sim.v[j];bot.position.set(X[0]+walk*W,hh(i)+(hh(Math.min(D,i+1))-hh(i))*f+.13,0);
      clock+=dt;if(clock>.3&&!st.paused){clock=0;ui.refresh()}},
    live(p){const N=Ns[+p.N],K=+p.K,w=wait(+p.D,N,+p.n),r=Math.round(w/K);return{big:[[r.toLocaleString(),'robot steps before S gets any value',r>6000],[time(r/10),'of robot time at 10 steps per second',r>6000],[sim.t.toLocaleString(),`updates so far, ${sim.copies} copies`],[sim.first?'yes':'not yet','has S learned that right is good']],
      tex:String.raw`\frac{N}{K}\Big(\Big\lceil\frac{D}{n}\Big\rceil-1\Big)=\frac{${N}}{${K}}\Big(\Big\lceil\frac{${p.D}}{${p.n}}\Big\rceil-1\Big)=${r.toLocaleString().replace(/,/g,'{,}')}\text{ robot steps}`}},
    plotLabel:'Value at S, as a share of the true value, against updates',
    plot(svg){const m=Math.max(total(),last?.pts.at(-1)[0]??0);chart(svg,{x:[0,m],y:[0,1],xl:'updates',yl:'value at S, share of the truth',series:[...(last?[{pts:last.pts,color:'light-dark(#8b8b86,#9a9a94)',label:'last run'}]:[]),{pts:sim.hist,color:'var(--red)',label:'this run'}]})}}}
prop.view={eye:[-1.5,3.7,5.6],look:[.05,.3,0]};
