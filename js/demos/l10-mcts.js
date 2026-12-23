// Clip 2: Monte Carlo tree search on eight left/right picks, one simulation at a time.
import {THREE,C,rng,chart} from '../stage.js';import {ramp} from '../kit.js';
import {D,parts,endings,search,uct,bits,TOOL} from './l10-mcts.sim.js';
const MAX=150,F=parts(rng,237),E=endings(F),TOP=Math.max(...E),LOW=Math.min(...E);
export default function mcts(st,ui){
  // tree layout: depth runs left to right, the two choices split back (left feeder) and front (right feeder)
  const X=d=>-3.05+d*.69,Z=i=>{const d=31-Math.clz32(i),n=1<<d;return((i-n+.5)/n-.5)*3.5},Y=.02,pos=(i,y=Y)=>[X(31-Math.clz32(i)),y,Z(i)];
  const plate=st.mesh(new THREE.BoxGeometry(6.6,.06,4.1),0xe9e9e4,[.1,-.03,0]);plate.castShadow=false;
  const net=st.group(),nodes=st.group(),now=st.group(),bar=[];
  for(let n=0;n<256;n++){const m=st.mesh(new THREE.BoxGeometry(.34,1,.0115),0xcfcfca,[X(D)+.3,0,Z(256+n)]);bar.push(m)}
  const all=[];for(let i=2;i<512;i++)all.push(pos(i>>1,.004),pos(i,.004));
  {const g=new THREE.BufferGeometry().setFromPoints(all.map(p=>new THREE.Vector3(...p)));st.scene.add(new THREE.LineSegments(g,new THREE.LineBasicMaterial({color:0xc4c4be})))}
  const l0=st.label('',[0,0,0]),l1=st.label('',[0,0,0]);st.label('s₁',[X(0)-.12,.05,.0]);st.label('256 endings',[X(D)+.3,.05,2.02]);const le=st.label('',[0,0,0]);
  let r=null,key='',lastC=null,hits=[],cur=null;const tops=E.filter(e=>e===TOP).length;
  const col=(q,n)=>ramp((q/n-14)/(TOP-16));
  function draw(p){const n=+p.n,c=+p.C;r=search(E,c,n,rng,1);net.wipe();nodes.wipe();now.wipe();const seen=new Map(r.log.map(l=>[l.end,l.R]));
    bar.forEach((m,i)=>{const s=seen.get(256+i),h=s!=null?.05+.95*(s-LOW)/(TOP-LOW):.03;m.scale.y=h;m.position.y=h/2;m.material.color.setHex(s!=null?C.yellow:0xcfcfca)});
    for(let i=1;i<512;i++)if(r.N[i]){const v=r.N[i];if(i>1)st.line([pos(i>>1),pos(i)],{color:C.ink,width:1+4.5*Math.sqrt(v/n),parent:net});
      const m=new THREE.Mesh(new THREE.SphereGeometry(.035+.1*Math.sqrt(v/n),16,12),new THREE.MeshStandardMaterial({roughness:.6}));m.material.color.setRGB(...col(r.Q[i],v));m.position.set(...pos(i,.06));m.castShadow=true;nodes.add(m)}
    const L=r.log.at(-1);if(L){st.line(L.path.map(i=>pos(i,.075)),{color:C.red,width:6,parent:now});const w=[];L.roll.forEach((i,k)=>{if(k){const a=pos(L.roll[k-1],.075),b=pos(i,.075);for(let j=0;j<6;j++)w.push([a[0]+(b[0]-a[0])*j/6,.075,a[2]+(b[2]-a[2])*j/6+(j%2?.03:-.03)])}});if(L.roll.length>1){w.push(pos(L.end,.075));st.line(w,{color:C.red,width:2,parent:now})}
      le.text('simulation '+n+' scored '+L.R);le.pos.set(X(D)+.35,.75,Z(L.end))}
    for(const[l,i]of[[l0,2],[l1,3]]){const q=r.N[i];l.text(q?`${(r.Q[i]/q).toFixed(1)} average, ${q} visit${q>1?'s':''}`:'');l.pos.set(X(1)-(i===2?-.05:.5),.16,Z(i)+(i===2?-.42:.5))}}
  return{
    controls:[{id:'n',label:'Simulations run',min:1,max:MAX,step:1,value:1},{id:'C',label:'Exploration weight, C',min:0,max:20,step:.5,value:2,fmt:v=>(+v).toFixed(1)},{id:'one',type:'button',go:1,label:'Run one more simulation',disabled:()=>cur&&cur.n>=MAX,run:()=>ui.set({n:Math.min(MAX,cur.n+1)})}],
    steps:[
      {text:'The arm makes 8 picks. Each time it takes the next part from the left feeder ($a=0$, back) or the right one ($a=1$, front). Parts give 1 to 9 points and each tool change costs 3. Red shows one simulation: one step into the tree, then coin flips to the end.',set:{n:1,C:2}},
      {text:'Two simulations. Both first actions have now been tried once, and the wavy part of each run was random. The yellow bars on the right are the endings seen so far. Now press <b>Run one more simulation</b> a few times and see where the tree grows.',set:{n:2,C:2}},
      {text:'After 60 of them the tree is lopsided. Most visits went to the front branch, because it kept scoring well. The other branch still got a few visits, just in case. The best ending, 41, was found after trying only a small part of the 256.',set:{n:60,C:2}},
      {text:'Set $C=0$: always follow the best average. The front branch had one unlucky second run (18), so its average fell just below the back branch, and it was never tried again. More simulations do not fix this. The search stays at 25.',set:{n:60,C:0}},
      {text:'With $C=20$ the bonus drowns out the scores, so visits spread almost evenly. Nothing is missed for good, but the good branch gets no extra attention. $C$ has the units of the score: if scores went from 0 to 1, a $C$ of 2 would already be huge.',set:{n:60,C:20}},
      {text:'Your turn. Find a $C$ that finds the 41 in at least 90% of reruns within 60 simulations. The last number tests your setting on 200 fresh searches.',set:{n:60,C:.5}}],
    update(p){cur=p;const k=[p.n,p.C].join();if(k!==key){key=k;draw(p)}
      if(p.C!==lastC){lastC=p.C;hits=Array(MAX+1).fill(0);for(let s=1;s<=200;s++){const f=search(E,+p.C,MAX,rng,s+40).log.findIndex(l=>l.R===TOP);if(f>=0)for(let i=f+1;i<=MAX;i++)hits[i]+=1/200}}},
    frame(){},
    live(p){const s=i=>r.N[i]?uct(r.Q[i],r.N[i],p.n,+p.C):0,t=(i,a)=>r.N[i]?String.raw`a_1{=}${a}:\ \tfrac{${r.Q[i]}}{${r.N[i]}}+2\cdot${+p.C}\cdot\big(\tfrac{2\ln ${p.n}}{${r.N[i]}}\big)^{1/2}=\mathbf{${s(i).toFixed(1)}}`:String.raw`a_1{=}${a}:\ \text{not tried yet, so it goes next}`;
      const seen=new Set(r.log.map(l=>l.end)).size;return{big:[[r.best,`best score found (possible: ${TOP})`,r.best<TOP],[Math.round(seen/2.56)+'%','of the 256 endings tried'],[r.N[3]&&(!r.N[2]||r.Q[3]/r.N[3]>r.Q[2]/r.N[2])?'right feeder':'left feeder','first pick it would make now'],[Math.round(hits[p.n]*100)+'%',`of 200 reruns find ${TOP} in ${p.n}`,hits[p.n]<.9]],
        tex:String.raw`${t(2,0)}\qquad ${t(3,1)}`,
        note:r.N[2]&&r.N[3]?`Next simulation goes into the ${s(2)>=s(3)?'back branch (left feeder)':'front branch (right feeder)'}, the higher score.`:''}},
    plotLabel:'Share of reruns that found the best ending against simulations',
    plot(svg,p){svg=svg.closest('.live').querySelector(':scope>svg');chart(svg,{x:[1,MAX],y:[0,1],xl:'simulations',yl:`share of reruns that found ${TOP}`,mark:+p.n,series:[{pts:hits.slice(1).map((v,i)=>[i+1,v]),color:'var(--red)',label:'tree search'},{pts:hits.slice(1).map((v,i)=>[i+1,1-(1-tops/256)**(i+1)]),color:'currentColor',label:'pure guessing',dash:1}]})}};
}
mcts.view={eye:[-.3,6.6,4.2],look:[0,-.1,.15]};
