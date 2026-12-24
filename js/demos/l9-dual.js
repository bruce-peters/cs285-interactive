// Clip 3: climb the surrogate, but pay a price for every bit of KL above the limit. The price is found by the rule itself.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp,ball} from '../kit.js';
import {SD,OLD,X,Z,J,tries,surrogate,kl,lagrangian,descend} from './l9-dual.sim.js';
const N=60,YL='light-dark(#8a7400,#e0bf2e)',SEEDS=[4,2,7,11,13,5],J0=J(OLD),sg=v=>Math.abs(v)<.005?'0.00':(v<0?'−':'+')+Math.abs(v).toFixed(2);
export default function dual(st,ui){
  const floor=st.mesh(new THREE.BoxGeometry(3.9,.06,2.5),C.table,[0,-.42,0]);floor.castShadow=false;
  const S=surface(st,{x:X,z:Z,n:56}),dots=Array.from({length:24},()=>ball(st,[0,0,0],{r:.035})),path=st.group(),cur=ball(st,[0,0,0],{r:.075}),old=ball(st,[0,0,0],{color:C.ink,r:.06});
  const lo=st.label('old policy',[0,0,0]),ln=st.label('new policy',[0,0,0]);let D,H,k=N,wait=false,h=()=>0,lam=0,made='',seed=0;
  const at=()=>H[Math.min(N,Math.floor(k))],show=p=>p.v==='true'?(x,z)=>.15+1.7*(J([x,z])-J0):(x,z)=>.15+1.7*lagrangian(D,[x,z],lam,+p.e);
  const clampH=v=>Math.max(-.36,Math.min(1.1,v));
  function paint(p,force){const q=at();lam=q.lamUsed;const key=[p.v,p.e,p.l,seed,p.m,p.v==='true'?'':lam.toFixed(4)].join();if(force||key!==made){made=key;const f=show(p);h=(x,z)=>clampH(f(x,z));S.set(h,(x,z,y)=>y>.12?ramp((y-.12)/.6,C.yellow):ramp(Math.min(1,(.12-y)/.48)*(p.v==='true'?.85:.35),0x3c4041));
      D.forEach((d,i)=>{dots[i].position.set(d[0],h(d[0],d[1])+.03,d[1]);dots[i].material.color.setHex(d[2]>0?C.yellow:C.grey)})}
    path.wipe();const r=SD*Math.sqrt(2*+p.e);st.line(Array.from({length:73},(_,i)=>{const a=i/36*Math.PI,x=OLD[0]+r*Math.cos(a),z=OLD[1]+r*Math.sin(a);return[Math.max(X[0],Math.min(X[1],x)),h(x,z)+.02,Math.max(Z[0],Math.min(Z[1],z))]}),{width:4,parent:path});
    const pts=H.slice(0,Math.floor(k)+1).map(q=>[q.m[0],h(...q.m)+.035,q.m[1]]);if(pts.length>1)st.line(pts,{color:C.red,width:4,parent:path});cur.position.set(...pts.at(-1));old.position.set(OLD[0],h(...OLD)+.03,OLD[1]);lo.pos.set(OLD[0]-.1,h(...OLD)+.3,OLD[1]);ln.pos.set(q.m[0]+.1,pts.at(-1)[1]+.28,q.m[1]);ln.on=k>=1}
  return{
    controls:[{id:'v',type:'choice',label:'Height of the surface',value:'est',options:[['est','From the tries'],['true','The truth']]},{id:'e',label:'KL limit ε',min:.02,max:.8,step:.02,value:.1,fmt:v=>(+v).toFixed(2)},{id:'l',label:'Price λ, or its start value',min:0,max:2,step:.05,value:0,fmt:v=>(+v).toFixed(2)},{id:'m',type:'toggle',label:'Let the rule set the price',value:true},{id:'go',type:'button',go:1,label:'Run 60 rounds',run:()=>{k=0;wait=false}},{id:'nw',type:'button',label:'New 24 tries',run:()=>{seed=(seed+1)%SEEDS.length;k=N;wait=false;ui.set({})}}],
    steps:[
      {text:'The arm places a part at a spot on the table. The policy is a Gaussian: it aims at a center and misses a bit. The black dot is the old center. The small balls are its 24 tries, yellow if they went better than average. The black ring holds all centers within a KL of 0.1.',set:{v:'est',m:false,e:.1,l:0},run:()=>{seed=0;k=0;wait=true}},
      {text:'The surface is the surrogate $\\bar A$: what these 24 tries say about any other center, using importance weights. With price $\\lambda=0$ nothing limits the climb. The new policy walks far outside the ring, up to a promised +0.32.',set:{v:'est',m:false,e:.1,l:0},run:()=>{seed=0;k=0;wait=false}},
      {text:'Now the true change, which the robot cannot see. There is a hole just beyond the hill, where parts jam. No try ever landed in it, so the tries said nothing about it. The true change is −0.19.',set:{v:'true',m:false,e:.1,l:0},run:()=>{seed=0;k=N}},
      {text:'Dual gradient descent. Each round: 5 gradient steps on the surface, then change the price, $\\lambda\\leftarrow\\lambda+\\alpha(\\text{KL}-\\varepsilon)$. Outside the ring the price rises and the surface bends down. Inside, it falls. It settles with the policy on the ring.',set:{v:'est',m:true,e:.1,l:0},run:()=>{seed=0;k=0;wait=false}},
      {text:'The same result on the true surface: +0.06. Much less than the +0.32 the free climb promised, but real. You run the new policy, collect new tries around it, and repeat.',set:{v:'true',m:true,e:.1,l:0},run:()=>{seed=0;k=N}},
      {text:'Your turn. Set the price by hand so that the climb ends within 0.01 of the ring, at $\\varepsilon=0.10$. Then press "New 24 tries". Does your price still work?',set:{v:'est',m:false,e:.1,l:1.5},run:()=>{seed=0;k=N}}],
    update(p,ch={}){if(!('v'in ch&&'m'in ch)&&('m'in ch||'e'in ch||'l'in ch)){k=N;wait=false}D=tries(rng(SEEDS[seed]));const raw=descend(D,+p.e,N,+p.l,!p.m);H=raw.map((q,i)=>({...q,lamUsed:i?raw[i-1].lam:raw[0].lam}));paint(p,true)},
    frame(dt){if(wait||k>=N)return;const a=Math.floor(k);k=Math.min(N,k+dt*11);if(Math.floor(k)!==a){paint(ui.p);ui.refresh()}},
    live(p){const q=at(),K=kl(q.m),t=J(q.m)-J0,s=surrogate(D,q.m),e=+p.e;return{big:[[K.toFixed(3),`KL (limit ${e.toFixed(2)})`,K>e+.01],[lam.toFixed(2),'price λ'],[sg(s),'change the tries promise'],[sg(t),'true change in J',t<0]],
      tex:String.raw`\mathcal L=\bar A-\lambda(D_{KL}-\varepsilon)=${s.toFixed(3)}-${lam.toFixed(2)}\,(${K.toFixed(3)}-${e.toFixed(2)})=${(s-lam*(K-e)).toFixed(3)}`,
      note:!p.m&&+p.l>0&&k>=N&&Math.abs(K-e)<=.01?`Solved: λ = ${(+p.l).toFixed(2)} ends at a KL of ${K.toFixed(3)}. Other tries need another price, and that is what the rule is for.`:''}},
    plotLabel:'KL and price over the rounds',
    plot(svg,p){const n=Math.max(1,Math.floor(k)),A=H.slice(0,n+1),e=+p.e,y=Math.max(.4,...H.map(q=>Math.min(2,Math.max(kl(q.m),q.lam))))*1.05;chart(svg,{x:[0,N],y:[0,y],xl:'rounds',yl:'KL and price',series:[{pts:[[0,e],[N,e]],color:YL,label:'limit ε',dash:1},{pts:A.map((q,i)=>[i,q.lam]),color:'currentColor',label:'price λ'},{pts:A.map((q,i)=>[i,kl(q.m)]),color:'var(--red)',label:'KL'}]})}}}
dual.view={eye:[-.1,3,3.05],look:[0,-.02,.05]};
