// Lecture 4, clip 1: the reward jumps, the average reward does not.
import {THREE,C,rng} from '../stage.js';import {ball} from '../kit.js';import * as S from './l4-cliff.sim.js';
const ZB=-.55,Y=v=>.95+.55*v,N=40,ZS=.55;
export default function cliff(st,ui){
  const mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.75}),fl=st.mesh(new THREE.BoxGeometry(4.4,.06,2.6),0xe6e9e5,[0,-.03,.25]);fl.castShadow=false;
  st.mesh(new THREE.BoxGeometry(.7,.42,.62),0xb98d5e,[0,.21,ZS]);const back=st.mesh(new THREE.BoxGeometry(4.4,1.75,.04),0xf6f7f4,[0,.87,ZB-.04]);back.castShadow=false;
  st.line([[-2.1,Y(0),ZB],[2.1,Y(0),ZB]],{color:C.grey,width:1.5,opacity:.6});
  st.line([[-2.1,Y(-1),ZB+.005],[S.LO,Y(-1),ZB+.005],[S.LO,Y(1),ZB+.005],[S.HI,Y(1),ZB+.005],[S.HI,Y(-1),ZB+.005],[2.1,Y(-1),ZB+.005]],{color:C.ink,width:3});
  st.label('reward: +1 on the shelf',[.98,Y(1)+.02,ZB]);st.label('−1 off it',[1.75,Y(-1)-.16,ZB]);const lj=st.label('J, the average reward',[0,0,ZB]);
  const curve=st.group(),tan=st.group(),dots=[],b=ball(st,[0,0,ZB+.05],{color:C.red,r:.065}),aim=st.group();for(let i=0;i<N;i++){const m=new THREE.Mesh(new THREE.SphereGeometry(.05,14,10),mat(C.yellow));m.castShadow=true;st.scene.add(m);dots.push(m)}
  const la=st.label('aim μ',[0,.02,1.28]);let D=[],est=0,t0=0,seed=3;
  const draw=(m,s)=>{D=S.drops(m,s,N,rng(seed));est=S.slope(D,m,s);t0=0};
  return{
    controls:[{id:'m',label:'Aim, μ',min:-1.6,max:1.6,step:.01,value:-.8,fmt:v=>(+v).toFixed(2)},{id:'s',label:'Spread of the policy, σ',min:.05,max:.8,step:.05,value:.3,fmt:v=>(+v).toFixed(2)},{id:'go',type:'button',label:'One gradient step',go:1,run:()=>{const p=ui.p,d=S.stepSize(+p.s)*est;seed++;ui.set({m:Math.max(-1.6,Math.min(1.6,+p.m+d))})}}],
    steps:[
      {text:'Drop a part on a narrow shelf. The reward (black) is +1 on the shelf and −1 off it. It is flat with two jumps, so its slope is 0 almost everywhere. You cannot climb it.',set:{m:-.8,s:.05}},
      {text:'Now let the policy be a bit random: aim at μ, with spread σ. The average reward J (red) is a smooth curve in μ. The world did not change. Averaging over the policy made it smooth.',set:{m:-.8,s:.3}},
      {text:'Press <b>One gradient step</b> several times. It drops 40 parts, estimates the slope of J from the 40 rewards, and moves μ. Nobody took the slope of the reward itself.',set:{m:-.8,s:.3}},
      {text:'Too little spread: all 40 parts miss, all rewards are −1, and the estimated slope is 0. The gradient step does nothing. You need some hits to learn from.',set:{m:-1.2,s:.15}},
      {text:'Your turn. Move μ only with the button. Get J above 0.85. You will need to change σ on the way: which way first, and why?',set:{m:-1.4,s:.2}}],
    update(p,ch){const m=+p.m,s=+p.s;draw(m,s);curve.wipe();st.line(Array.from({length:141},(_,i)=>{const x=-2.1+.03*i;return[x,Y(S.J(x,s)),ZB+.012]}),{color:C.red,width:4,parent:curve});
      const j=S.J(m,s),g=S.dJ(m,s)*.55,L=.42/Math.hypot(1,g);tan.wipe();st.line([[m-L,Y(j)-g*L,ZB+.03],[m+L,Y(j)+g*L,ZB+.03]],{color:C.ink,width:2.5,parent:tan});b.position.set(m,Y(j),ZB+.05);lj.pos.set(m<0?1.5:-1.5,Y(S.J(m<0?1.5:-1.5,s))+.2,ZB+.02);
      aim.wipe();st.line([[m,.012,ZS-.42],[m,.012,1.12]],{color:C.red,width:3,parent:aim});st.line([[m-s,.012,1.0],[m+s,.012,1.0]],{color:C.red,width:6,parent:aim});la.pos.set(m,.02,1.3);
      dots.forEach((d,i)=>{d.userData.z=ZS+((i*7%13)/13-.5)*.44})},
    frame(dt){t0+=dt;dots.forEach((d,i)=>{const[a,r]=D[i],q=Math.min(1,Math.max(0,(t0-i*.018)/.45)),rest=r>0?.47:.05;d.position.set(Math.max(-2.1,Math.min(2.1,a)),q<1?rest+(1.5-rest)*(1-q*q):rest,d.userData.z);d.visible=t0>i*.018;d.material.color.setHex(q<1?0x9b9f9c:r>0?C.yellow:0x55595a)})},
    live(p){const m=+p.m,s=+p.s,h=S.hit(m,s),k=D.filter(d=>d[1]>0).length,f=v=>v.toFixed(2);return{big:[[`${k} of ${N}`,'parts on the shelf'],[f(S.J(m,s)),'J, the average reward',S.J(m,s)<0],['0','slope of the reward itself'],[f(est),'slope of J, estimated from the 40 rewards',Math.abs(est)<.01]],
      tex:String.raw`J(\mu)=\underset{\text{on}}{${f(h)}}\cdot 1+\underset{\text{off}}{${f(1-h)}}\cdot(-1)=${f(S.J(m,s))}\qquad\mu\leftarrow\mu+\alpha\,\frac{dJ}{d\mu},\quad \frac{dJ}{d\mu}=${f(S.dJ(m,s))}`}}}}
cliff.view={eye:[.5,2.9,5.1],look:[0,.62,.1]};
