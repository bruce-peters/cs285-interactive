// Clip 2: guess and check, then the cross-entropy method, on a path made of T via points.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {surface,ramp,ball} from '../kit.js';
import {START,GOAL,MUGS,cem,shoot,cost,touches,follow} from './l10-cem.sim.js';
const ROUNDS=12,Y=.28,f=v=>v<100?v.toFixed(1):Math.round(v),full=A=>{const P=[START];for(let i=0;i<A.length;i+=2)P.push([A[i],A[i+1]]);P.push(GOAL);return P};
export default function cemDemo(st){
  st.table();const arm=new Arm(st);arm.grip=.004;MUGS.forEach(m=>st.mug(...m));
  const map=surface(st,{x:[-1.9,1.9],z:[-1.2,1.3],n:76});map.castShadow=false;map.set(()=>.004,(x,z)=>ramp(.62*Math.max(0,1-(cost([x,z])-12)/10)**1.5,C.yellow,0xaeb3b1));
  const ring=st.mesh(new THREE.TorusGeometry(.12,.022,12,40),C.yellow,[GOAL[0],.03,GOAL[1]]);ring.rotation.x=-Math.PI/2;
  st.label('goal',[GOAL[0],.06,GOAL[1]+.3]);st.label('start',[START[0],.06,START[1]+.3]);
  const g=st.group();let H=[],R=[],key='',cur={};
  const line=(A,o)=>st.line(full(A).map(q=>[q[0],o.y,q[1]]),{...o,parent:g});
  function draw(p){const h=H[Math.max(0,p.k-1)],T=+p.T,guess=+p.k===0,plan=guess?h.S[0].A:h.mu;g.wipe();map.visible=T===1;
    const show=h.S.slice(0,h.M).concat(h.S.slice(h.M).filter((_,i)=>i%Math.ceil((h.S.length-h.M)/60)===0));
    show.forEach((s,i)=>{const e=guess?i===0:i<h.M;if(T>1)line(s.A,{color:e?C.yellow:C.grey,width:e?1.8:1,opacity:e?.8:.28,y:e?.02:.014});
      if(T===1||e&&T<5){const m=new THREE.Mesh(new THREE.SphereGeometry(T===1?(e?.065:.04):.028,14,10),new THREE.MeshStandardMaterial({color:e?C.yellow:0x55585a}));for(let j=0;j<T;j++){const c=m.clone();c.position.set(s.A[2*j],.045,s.A[2*j+1]);g.add(c)}}});
    if(!guess)for(let j=0;j<T;j++){const pts=[];for(let a=0;a<=40;a++)pts.push([h.mu[2*j]+2*h.sd[2*j]*Math.cos(a*Math.PI/20),.035,h.mu[2*j+1]+2*h.sd[2*j+1]*Math.sin(a*Math.PI/20)]);st.line(pts,{color:C.red,width:T===1?3:1.8,opacity:T===1?1:.7,parent:g})}
    line(plan,{color:C.red,width:4.5,y:.045});
    // the arm drives the red plan and stops where it would touch a mug
    const way=follow(plan).P;
    arm.play(way.map(q=>[Math.max(-1.9,Math.min(1.9,q[0])),Y,Math.max(-1.2,Math.min(1.3,q[1]))]),{once:true})}
  return{
    controls:[{id:'k',label:'CEM round',min:0,max:ROUNDS,step:1,value:0,fmt:v=>+v?v:'0 (only guess)'},{id:'T',label:'Via points in the plan, T',min:1,max:12,step:1,value:1,fmt:v=>`${v} (${2*v} numbers)`},
      {id:'N',label:'Guesses per round, N',min:40,max:200,step:10,value:60},{id:'M',label:'Elites kept, M',min:2,max:30,step:1,value:6}],
    steps:[
      {text:'Get the arm past three mugs. The plan $A$ is one via point, so just 2 numbers. Each dot is a random guess, and the table is painted by its score $J(A)$: yellow is good. Random shooting keeps the best dot (yellow, with its path in red) and stops there.',set:{k:0,T:1,N:100,M:10}},
      {text:'CEM uses the same guesses better. The 10 best (yellow dots) are the elites. Fit a Gaussian to them: their mean gives the red path, and the red ring shows 2 standard deviations. The next round draws its guesses from there. This first mean still clips a mug.',set:{k:1,T:1,N:100,M:10}},
      {text:'Round 3. Each round samples from the last ring, and the ring keeps shrinking onto a good spot. Drag <b>CEM round</b> back and forth. No derivative of $J$ was used, only its value.',set:{k:3,T:1,N:100,M:10}},
      {text:'Now 8 via points, 16 numbers. This is the best of 100 random guesses, and it is a tangle. Drag <b>CEM round</b> up to 12. In the chart, random shooting gets the same number of tries and stays far worse. This is the dimension limit from the slide.',set:{k:0,T:8,N:100,M:10}},
      {text:'Keep only 2 elites. The Gaussian collapses within a few rounds, before it has found a good path. From then on every guess is nearly the same, so more rounds do not help. Raise $M$ and watch the final cost.',set:{k:12,T:8,N:100,M:2}},
      {text:'Your turn: 12 via points, 24 numbers. Find settings that bring the cost of the CEM plan below 25. With no mugs, the best possible cost would be about 12.',set:{k:12,T:12,N:60,M:4}}],
    update(p){cur=p;const s=[p.T,p.N,p.M].join();if(s!==key){key=s;const o={T:+p.T,N:+p.N,M:+p.M,rounds:ROUNDS,rng};H=cem({...o,seed:3});R=shoot({...o,seed:53})}draw(p)},
    frame(dt){arm.drive(dt)},
    live(p){const k=+p.k,h=H[Math.max(0,k-1)],r=R[Math.max(0,k-1)].best,c=k?h.c:h.S[0].c,t=touches(k?h.mu:h.S[0].A);
      return{big:[[f(c),k?'cost of the CEM plan (red)':'cost of the best guess (red)',c>18],[k?f(r):'–',k?`best of ${(p.N*k).toLocaleString()} purely random guesses`:'random shooting is what you see',k>0&&r>18],[k?(18.5*h.sd.reduce((a,v)=>a+v,0)/h.sd.length).toFixed(1)+' cm':'15 cm',k?'average σ after this round':'σ of the first guesses'],[t?'touches a mug':'clear','the red path',t]],
      tex:k?String.raw`\text{via point 1:}\quad \mu\leftarrow\tfrac1{${p.M}}\sum_{j=1}^{${p.M}}A_{i_j}=(${h.mu[0].toFixed(2)},\,${h.mu[1].toFixed(2)}),\qquad \sigma\leftarrow(${h.sd[0].toFixed(2)},\,${h.sd[1].toFixed(2)})`:String.raw`A=\arg\max_{i=1..${p.N}}J(A_i),\qquad J=-${f(c)}`,
      note:p.T==12&&k&&c<25?`Solved with ${(p.N*k).toLocaleString()} guesses in total.`:'Cost = −J: path length and unevenness, plus a penalty for path inside a mug.'}},
    plotLabel:'Cost against round, for CEM and random shooting',
    plot(svg,p){svg=svg.closest('.live').querySelector(':scope>svg');const top=Math.max(R[0].best,H[0].c)*1.05;chart(svg,{x:[1,ROUNDS],y:[0,top],xl:'round',yl:'cost (lower is better)',mark:+p.k,series:[{pts:H.map((h,i)=>[i+1,h.c]),color:'var(--red)',label:'CEM mean'},{pts:R.map((r,i)=>[i+1,r.best]),color:'currentColor',label:'random shooting',dash:1}]})}}}
cemDemo.view={eye:[1.5,7,5.1],look:[0,.75,-.6]};
