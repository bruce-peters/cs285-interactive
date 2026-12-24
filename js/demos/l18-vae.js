// Lecture 18 clip 4: a small VAE learns where people set a cup down. The arm uses it by drawing z from the prior and decoding.
import {THREE,C,rng,Arm} from '../stage.js';
import {data,vae,judge,S} from './l18-vae.sim.js';
export const BETAS=[0,.1,.3,1,3,10,30,100],STEPS=3000,X=data(300,rng(4)),TRAIN=(n,i)=>n.step(48,i<2000?.01:.003);
const ZX=z=>z*.6,ZF=1.72;
export default function vaeDemo(st,ui){
  st.table(4.4,2.6);const shelf=st.mesh(new THREE.BoxGeometry(4.4,.06,.5),0xc6caca,[0,-.03,ZF]);shelf.castShadow=false;
  const plate=st.mesh(new THREE.CylinderGeometry(.36,.28,.05,48),0xf4f4f1,[0,.025,.05]);plate.receiveShadow=true;const rim=st.mesh(new THREE.TorusGeometry(.35,.014,8,48),0xc9cdcd,[0,.05,.05]);rim.rotation.x=Math.PI/2;
  const dg=new THREE.SphereGeometry(.022,8,6),D=new THREE.InstancedMesh(dg,new THREE.MeshStandardMaterial({color:C.ink}),X.length),M=new THREE.Matrix4();X.forEach(([x,z],i)=>D.setMatrixAt(i,M.makeTranslation(x,.02,z)));st.scene.add(D);
  const arm=new Arm(st);arm.grip=.02;const HOME=[0,1.25,-1.2];arm.tip(...HOME);
  st.label('demos',[-1.3,.1,-.85]);st.label('plate',[0,.05,-.45]);const lz=st.label('z',[0,0,0]),lp=st.label('black: prior p(z)',[-1.05,.02,ZF+.72]);st.label('red: encoded demos',[1.35,.02,ZF+.72]);
  const g=st.group(),strip=st.group(),rings=st.group(),mark=st.group();
  const zs=Array.from({length:121},(_,i)=>-3+6*i/120),bell=zs.map(z=>.4*Math.exp(-z*z/2));st.line(zs.map((z,i)=>[ZX(z),.01+bell[i],ZF]),{width:3});
  for(let z=-3;z<=3;z++)st.line([[ZX(z),.005,ZF],[ZX(z),.005,ZF+.12]],{width:2});
  let net=null,left=0,beta=null,seed=1,J=null,zu=rng(12),draws=[],going=null,p={},tick=0;
  const curt=pts=>{const s=new THREE.Shape();s.moveTo(pts[0][0],0);pts.forEach(q=>s.lineTo(...q));s.lineTo(pts.at(-1)[0],0);return new THREE.Mesh(new THREE.ShapeGeometry(s),new THREE.MeshBasicMaterial({color:C.red,transparent:true,opacity:.35,side:THREE.DoubleSide,depthWrite:false}))};
  function paint(){g.wipe();strip.wipe();st.line(zs.map(z=>{const[x,y]=net.dec(z).x;return[x,.035,y]}),{color:C.red,width:4,parent:g});J=judge(net,X,rng(9));
    J.Y.slice(0,120).forEach(([x,y])=>{const b=new THREE.Mesh(new THREE.SphereGeometry(.034,10,8),new THREE.MeshStandardMaterial({color:C.red}));b.position.set(x,.045,y);g.add(b)});
    const q=new Float64Array(zs.length);for(const x of X){const{mu,ls}=net.enc(x),s=Math.max(.03,Math.exp(ls));zs.forEach((z,i)=>q[i]+=Math.exp(-((z-mu)**2)/(2*s*s))/s/X.length)}
    const pts=zs.map((z,i)=>[ZX(z),.01+Math.min(.62,.4*q[i])]),m=curt(pts);m.position.z=ZF+.02;strip.add(m);st.line(pts.map(([x,y])=>[x,y,ZF+.02]),{color:C.red,width:3,parent:strip});place()}
  function place(){mark.wipe();if(!net)return;const z=+p.z,[x,y]=net.dec(z).x;const b=new THREE.Mesh(new THREE.SphereGeometry(.075,20,14),new THREE.MeshStandardMaterial({color:C.yellow}));b.position.set(x,.075,y);b.castShadow=true;mark.add(b);
    const k=new THREE.Mesh(new THREE.SphereGeometry(.06,16,12),new THREE.MeshStandardMaterial({color:C.yellow}));k.position.set(ZX(z),.06,ZF+.14);mark.add(k);lz.pos.set(ZX(z),.02,ZF+.38);lz.text(`z = ${z.toFixed(2)}`)}
  const fresh=()=>{net=vae(X,BETAS[+p.beta],rng(seed));left=STEPS;beta=+p.beta;rings.wipe();draws=[];going=null;arm.job=null};
  const ok=([x,y])=>X.some(q=>Math.hypot(x-q[0],y-q[1])<.16);
  return{
    controls:[{id:'beta',label:'Weight of the KL term, β',min:0,max:BETAS.length-1,step:1,value:3,fmt:v=>BETAS[v]},{id:'z',label:'Hidden number z',min:-3,max:3,step:.05,value:0,fmt:v=>(+v).toFixed(2)},
      {id:'draw',type:'button',go:1,label:'Draw z from the prior',disabled:()=>!!going||left>0,run(){if(going||left>0)return;const z=Math.max(-3,Math.min(3,zu.normal()));ui.set({z:Math.round(z*20)/20});const t=net.dec(z).x;going={t};arm.play([HOME,[t[0],.7,t[1]],[t[0],.09,t[1]],[t[0],.7,t[1]],HOME],{once:true,pause:0})}},
      {id:'again',type:'button',label:'Train again, new start',run(){seed++;fresh()}}],
    steps:[
      {text:'Black dots: 300 places where people set a cup down, left or right of a plate. A small VAE learns to copy them with one hidden number $z$. Watch the red curve bend while it trains. It shows the place the decoder picks for each $z$, and the red balls are 120 draws from the prior.',set:{beta:3,z:0},run(){seed=1;p.beta=3;fresh()}},
      {text:'Drag $z$ from −2 to 2. The yellow ball runs along one side, crosses quickly over the plate, and runs along the other side. Nobody told the model there are two sides. Then press <b>Draw z from the prior</b> a few times: that is how you use a VAE to act.',set:{beta:3,z:-2}},
      {text:'No KL term. The decoder copies every demo well, but look at the front strip: the encoder no longer keeps to the bell. So the prior now draws $z$ values the decoder rarely trained on, and more cups end up in odd places.',set:{beta:0,z:0}},
      {text:'Far too much KL. The encoder gives up and sends every demo to the same bell, so $z$ carries no information. The best the decoder can do then is the average of all demos. That is the middle of the plate.',set:{beta:7,z:0}},
      {text:'Your turn. Find a weight where at least 90% of the draws land near a demo <b>and</b> at least 90% of the demos have a draw nearby. Then press <b>Train again</b> to see if that was luck.',set:{beta:5,z:0}}],
    update(q,ch){p=q;if(beta!==+q.beta||!net)fresh();else place()},
    frame(dt){if(left>0){for(let i=0;i<60&&left>0;i++,left--)TRAIN(net,STEPS-left);if(left<=0||(tick=(tick+1)%4)===0){paint();ui.refresh()}}
      if(arm.job){arm.drive(dt);if(going&&!going.done&&arm.job.i>=arm.job.way.length-2){going.done=1;const k=ok(going.t);draws.push(k);const r=new THREE.Mesh(new THREE.TorusGeometry(.11,.016,10,32),new THREE.MeshStandardMaterial({color:k?C.yellow:0x55595c}));r.rotation.x=Math.PI/2;r.position.set(going.t[0],.05,going.t[1]);rings.add(r)}
        if(arm.job.done){arm.job=null;going=null;ui.refresh()}}},
    live(){const n=draws.length,b=BETAS[+p.beta];return{big:[[J?Math.round(J.good*100)+'%':'...','of draws land near a demo',J&&J.good<.9],[J?Math.round(J.cover*100)+'%':'...','of demos have a draw nearby',J&&J.cover<.9],[net.kl.toFixed(2),'KL to the prior',net.kl<.1],[left>0?STEPS-left:n?`${draws.filter(Boolean).length} of ${n}`:'ready',left>0?'training steps so far':n?'cups you drew that landed well':'draw a cup']],
      tex:String.raw`\text{loss}=\underbrace{\mathbb E_q\!\left[\tfrac{\|x-\hat x\|^2}{2\,\sigma_{\text{dec}}^2}\right]}_{${net.rec.toFixed(2)}}+\underbrace{\beta}_{${b}}\cdot\underbrace{D_{\mathrm{KL}}(q_\phi(z|x)\,\|\,p(z))}_{${net.kl.toFixed(2)}}=${(net.rec+b*net.kl).toFixed(2)}`,
      note:`The decoder noise is fixed at ${(S*18.5).toFixed(1)} cm. With β = 1 this loss is minus the bound, up to a constant.`}}}}
vaeDemo.view={eye:[0,4.35,5.2],look:[0,.05,.42]};
