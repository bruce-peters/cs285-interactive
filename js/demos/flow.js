// 2026 extra: flow matching from noise to a two-route action distribution.
// v(x,tau) is the exact minimizer of the flow matching loss, E[a1 - a0 | a_tau = x].
import {THREE,C,rng} from '../stage.js';import {MU,SD,MUG,pdf} from './modes.js';
export function vel(x,t){let W=0,V=0;for(const m of[-MU,MU]){const S=t*t*SD*SD+(1-t)**2,w=pdf(x,t*m,Math.sqrt(S)),k=(x-t*m)/S;W+=w;V+=w*(m+t*SD*SD*k-(1-t)*k)}return W>1e-300?V/W:0}
export function sample(x,n){const p=[x];for(let i=0;i<n;i++){x+=vel(x,i/n)/n;p.push(x)}return p}
export default function flow(st){
  const X=t=>-2.6+5.2*t,Z=1;const fl=st.mesh(new THREE.BoxGeometry(5.8,.1,4.6),C.table,[0,-.05,0]);fl.castShadow=false;
  const zone=new THREE.Mesh(new THREE.BoxGeometry(.5,.02,2*MUG),new THREE.MeshBasicMaterial({color:C.ink}));zone.position.set(X(1)+.12,.005,0);st.scene.add(zone);
  st.label('noise, τ = 0',[X(0),1.15,0]);st.label('actions, τ = 1',[X(1),1.25,MU]);st.label('mug',[X(1)+.2,.12,0]);
  const slab=(d,x,color,op,K=.55)=>{const s=new THREE.Shape();s.moveTo(-2.2,0);for(let i=0;i<=160;i++){const z=-2.2+4.4*i/160;s.lineTo(z,K*d(z))}s.lineTo(2.2,0);const m=new THREE.Mesh(new THREE.ShapeGeometry(s),new THREE.MeshBasicMaterial({color,transparent:op<1,opacity:op,side:THREE.DoubleSide,depthWrite:false}));m.rotation.y=-Math.PI/2;m.position.x=x;return m};
  for(const t of[0,.25,.5,.75,1])st.scene.add(slab(z=>.5*(pdf(z,-t*MU,Math.sqrt(t*t*SD*SD+(1-t)**2))+pdf(z,t*MU,Math.sqrt(t*t*SD*SD+(1-t)**2))),X(t),C.ink,.16));
  const lines=st.group(),hist=st.group(),field=st.group(),balls=[];for(let i=0;i<30;i++)balls.push(st.mesh(new THREE.SphereGeometry(.045,12,8),C.red));
  let P=[],prog=0,crash=0,pairsOn=false;
  return{
    controls:[{id:'show',type:'choice',label:'What to draw',value:'run',options:[['train','Training: straight lines'],['run','Sampling: follow the learned velocity']]},{id:'n',label:'Integration steps, n',min:1,max:50,step:1,value:20},{id:'field',type:'toggle',label:'Show the velocity field',value:false}],
    steps:[
      {text:'Same mug as clip 3. We want a policy that turns random noise (left) into a good sideways action (right): two bumps, one on each side of the mug.',set:{show:'run',n:20,field:false}},
      {text:'Training is simple. Pick a noise value, pick a demo action, draw a straight line. The network learns the slope of that line, $a_{demo}-a_{noise}$, at a random point $\\tau$ along it.',set:{show:'train',field:false}},
      {text:'Those lines cross, so at each spot the network can only learn the <i>average</i> slope. Those averages are the velocity field. Follow it and samples split cleanly into two groups.',set:{show:'run',n:20,field:true}},
      {text:'Now take a single step. Every sample lands at 0, right on the mug, because the first step points at the average action. One-step flow matching here is MSE again.',set:{show:'run',n:1,field:true}},
      {text:'Raise n and watch the crash rate fall. More steps give better actions but make each plan slower. Here 4 steps still crash about 9% of the time and 10 steps about 1%. Going to 50 barely helps. Real systems often use 10 to 16.',set:{show:'run',n:4,field:false}}],
    update(p){const u=rng(21),n=+p.n;pairsOn=p.show==='train';lines.wipe();hist.wipe();field.wipe();P=[];
      for(let i=0;i<30;i++){const x=Math.max(-2.1,Math.min(2.1,u.normal()));if(pairsOn){const a=(u()<.5?-MU:MU)+SD*u.normal();P.push([x,a])}else P.push(sample(x,n))}
      for(const q of P)st.line(q.map((z,i)=>[X(i/(q.length-1)),.04,z*Z]),{color:pairsOn?C.ink:C.red,width:pairsOn?1.6:2.6,opacity:pairsOn?.6:1,parent:lines});
      const H=new Array(44).fill(0),v=rng(77);let c=0;for(let i=0;i<3000;i++){const z=sample(v.normal(),n).at(-1);if(Math.abs(z)<MUG)c++;H[Math.max(0,Math.min(43,Math.floor((z+2.2)/.1)))]++}crash=c/3000;
      if(!pairsOn)H.forEach((k,i)=>{if(!k)return;const h=Math.min(2.2,.55*k/3000/.1),m=new THREE.Mesh(new THREE.BoxGeometry(.06,h,.09),new THREE.MeshStandardMaterial({color:C.red}));m.position.set(X(1)-.02,h/2,-2.15+i*.1);hist.add(m)});
      if(p.field)for(let i=0;i<16;i++)for(let j=0;j<17;j++){const t=i/16,z=-2+j*.25,w=vel(z,t),dx=5.2*.045,dz=w*.045;st.line([[X(t),.025,z],[X(t)+dx,.025,z+dz]],{color:C.grey,width:2,parent:field})}
      prog=0},
    frame(dt){prog+=dt*.32;if(prog>1.5)prog=0;const f=Math.min(1,prog);balls.forEach((b,i)=>{const q=P[i],k=f*(q.length-1),a=Math.min(q.length-2,Math.floor(k)),z=q[a]+(q[a+1]-q[a])*(k-a);b.position.set(X(f),.07,z)})},
    live:p=>pairsOn?{big:[['demo − noise','the slope the network has to predict'],['τ ~ U(0,1)','where on the line we ask']],tex:String.raw`a_\tau=\tau\,a_{demo}+(1-\tau)\,a_{noise},\qquad \mathcal L=\lVert v_\theta(o,a_\tau,\tau)-(a_{demo}-a_{noise})\rVert^2`}:
      {big:[[p.n,'network calls per action'],[Math.round(crash*100)+'%','of sampled actions hit the mug',crash>.05]],tex:String.raw`a_{\tau+\frac1{${p.n}}}=a_\tau+\tfrac{1}{${p.n}}\,v_\theta(o,a_\tau,\tau)\quad\text{repeated }${p.n}\text{ time${p.n>1?'s':''}}`}}}
flow.view={eye:[-3.4,4.9,6],look:[.1,.25,.1]};
