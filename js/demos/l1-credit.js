// Lecture 1, clip 2: many choices, one reward at the end. Which choice earned it?
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';import {runs,credit,top,right,GRID} from './l1-credit.sim.js';
const K=2,ROWS=10,W=3.6;let cache={};
export default function creditDemo(st){
  const g=st.group(),box=(w,h,d,c,p)=>{const m=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),new THREE.MeshStandardMaterial({color:c,roughness:.75}));m.position.set(...p);m.castShadow=m.receiveShadow=true;g.add(m);return m};
  const lr=st.label('reward at the end',[2.55,.35,1.75]),la=st.label('one row = one run',[-.95,.02,2.02]),lb=st.label('',[0,1,-1.35]),lt=st.label('time →',[.9,.02,2.02]);let bs=null,Tn=0,D=[],cr=[],b=0,y=null;
  return{
    controls:[{id:'n',label:'Runs collected, N',min:2,max:200,step:1,value:10},{id:'T',label:'Choices per run, T',min:3,max:12,step:1,value:8},{id:'l',label:'Results that are pure luck',min:0,max:.9,step:.1,value:0,fmt:v=>Math.round(v*100)+'%'},{id:'d',type:'toggle',label:'Reward right after each step',value:false}],
    steps:[
      {text:'Each row is one run: 8 choices from left to right, option A (red) or B (white). The reward comes at the end (yellow = success). Only step 3 matters, plus some luck. The robot does not know that. After 6 runs it blames another step (yellow bar).',set:{n:6,T:8,l:.3,d:false}},
      {text:'How the bars work. For each step: average reward when it chose A, minus average reward when it chose B. That is the credit for that step. With 60 runs step 3 stands out, and it is the right one.',set:{n:60,T:8,l:.3,d:false}},
      {text:'Now 7 in 10 results are pure luck. With 20 runs a useless step gets the most credit, just by chance. The chart shows how often the right step wins. More runs fix it, slowly.',set:{n:20,T:8,l:.7,d:false}},
      {text:'Now pay the reward at the step that earned it. No other step gets any, so nothing is left to untangle. Good intermediate rewards make learning faster. Bad ones teach the wrong thing.',set:{n:20,T:8,l:.7,d:true}},
      {text:'Your turn. End reward only, 12 choices, 50% luck. How many runs do you need before the right step wins 95% of the time? Guess first, then use the chart.',set:{n:10,T:12,l:.5,d:false}}],
    update(p,ch){const T=+p.T,l=+p.l;D=runs(200,T,K,l,rng(79));cr=credit(D,T,+p.n);if(p.d)cr=cr.map((v,t)=>t===K?v:0);b=top(cr);y=cache[T+'|'+l]??=right(T,K,l,rng(5));
      g.wipe();const w=W/T,x=t=>-2.05+(t+.5)*w;
      for(let r=0;r<Math.min(ROWS,+p.n);r++){const z=-.75+r*.255;for(let t=0;t<T;t++)box(w*.86,.07,.2,D[r].a[t]?C.red:0xf4f4f1,[x(t),.035,z]);
        if(p.d)box(w*.4,.05,.13,D[r].r?C.yellow:0x6f7472,[x(K),.095,z]);else box(.42,.12,.2,D[r].r?C.yellow:0x6f7472,[2,.06,z])}
      if(Tn!==T){if(bs)st.scene.remove(bs.group);bs=bars(st,{n:T,x:[-2.05,-2.05+W],z:-1.35,height:1.25,width:.7,depth:.2,color:C.grey});Tn=T}
      bs.set(cr.map(v=>Math.max(0,v)),cr.map((_,t)=>t===b?C.yellow:0x9b9f9c));lb.text(`most credit: step ${b+1}`);lb.pos.set(x(b),cr[b]*1.25+.22,-1.35);lr.on=!p.d;{const z=-.75+Math.min(ROWS,+p.n)*.255;la.pos.z=lt.pos.z=z+.22;lr.pos.set(2.35,.05,z+.22)}},
    frame(){},
    live(p){const n=+p.n,A=D.slice(0,n),m=v=>{const q=A.filter(d=>d.a[b]===v);return q.length?q.reduce((s,d)=>s+d.r,0)/q.length:0},ok=b===K,j=Math.max(1,GRID.findIndex(v=>v>=n)),c=y[j-1]+(y[j]-y[j-1])*(n-GRID[j-1])/(GRID[j]-GRID[j-1]);
      return{big:[[`step ${b+1}`,ok?'gets the most credit. That is the right one':`gets the most credit. The right one is step ${K+1}`,!ok],[cr[b].toFixed(2),`credit (true value ${(1-p.l).toFixed(2)} at step ${K+1}, 0 elsewhere)`],[p.d?'100%':Math.round(100*c)+'%',p.d?'the right step always wins: the others get no reward':`chance that the right step wins, with ${n} runs`]],
        tex:String.raw`\text{credit}_{${b+1}}=\overline{R}\,(a_{${b+1}}{=}A)-\overline{R}\,(a_{${b+1}}{=}B)=${m(1).toFixed(2)}-${m(0).toFixed(2)}=${(m(1)-m(0)).toFixed(2)}`}},
    plotLabel:'Chance that the right step gets the most credit, against number of runs',
    plot(svg,p){chart(svg,{x:[2,200],y:[0,1],xl:'runs collected',yl:'chance that the right step wins',mark:+p.n,series:[{pts:p.d?[[2,1],[200,1]]:GRID.map((n,i)=>[n,y[i]]),color:'var(--red)',label:p.d?'reward each step':'reward at end'}]})}}}
creditDemo.view={eye:[.25,4.8,4.9],look:[0,.05,.3]};
