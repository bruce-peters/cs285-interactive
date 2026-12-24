// Lecture 4, clip 6: a Q-function scores actions. Finding the best one is a search. List them all (Atari) or CEM (QT-Opt).
import {THREE,C,rng,Arm} from '../stage.js';import {surface,ramp} from '../kit.js';import * as S from './l4-argmax.sim.js';
const SPOTS=[[.62,.45],[-1.1,-.5],[-.35,.75],[1.2,-.7]],big=n=>n<1e6?Math.round(n).toLocaleString('en'):n<1e9?(n/1e6).toFixed(1)+' million':(n/1e9).toFixed(1)+' billion';
export default function argmax(st,ui){
  st.table(4.2,2.7);const map=surface(st,{x:[-S.BOX[0],S.BOX[0]],z:[-S.BOX[1],S.BOX[1]],n:70});map.set((x,z)=>.006,(x,z)=>ramp(S.Q([x,z])*1.05,C.yellow,0x8f9593));
  SPOTS.forEach(([x,z],i)=>st.mesh([new THREE.BoxGeometry(.15,.14,.2),new THREE.CylinderGeometry(.085,.085,.16,24),new THREE.BoxGeometry(.2,.1,.14),new THREE.SphereGeometry(.09,24,16)][i],[0x3f6f8f,0x7a5a8a,0x4b7d5b,0x9a6a3f][i],[x,.08,z]));
  const arm=new Arm(st),dots=st.group(),lq=st.label('',[0,0,0]),lr=st.label('yellow: high Q',[-1.35,.02,1.45]);let a=[0,0],sets=[],seed=2,t0=0,fail=0,cache={};
  const mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.5}),mk=(q,c,r)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(r,14,10),mat(c));m.position.set(q[0],.03,q[1]);dots.add(m);return m};
  const go=()=>{const h=.62,[x,z]=a;arm.play([[arm.pos.x,h+.25,Math.min(arm.pos.z,.9)],[x,h,z],[x,.3,z]],{once:true})};
  return{
    controls:[{id:'how',type:'choice',label:'How to find the best action',value:'list',options:[['list','Score every bin'],['cem','CEM: sample, keep the best, repeat']]},{id:'b',label:'Bins per number',min:2,max:16,step:1,value:3},{id:'n',label:'CEM samples per round',min:8,max:128,step:8,value:64},{id:'k',label:'CEM rounds',min:1,max:4,step:1,value:2},{id:'go',type:'button',label:'New samples',go:1,run:()=>{seed++;ui.set({how:'cem'})}}],
    steps:[
      {text:'A trained Q-function scores each grasp point: yellow is a likely success. It only tells you how good one action is. To act, you must search for $\\arg\\max_a Q(s,a)$. Here 4 points were tried (black).',set:{how:'list',b:2,n:64,k:2}},
      {text:'In Atari there are at most 18 actions, so you can score them all. An arm position is two continuous numbers. Cut each into 3 bins and score all 9. That is even worse: every bin misses the best object.',set:{how:'list',b:3,n:64,k:2}},
      {text:'8 bins per number: 64 calls to the network, and a good grasp. Fine for 2 numbers. An arm action has about 7, and then the same bins need 2.1 million calls for <b>one</b> action.',set:{how:'list',b:8,n:64,k:2}},
      {text:'The cross-entropy method (CEM), used in QT-Opt: score 64 random points (grey), keep the best few, sample 64 more around them (red). 128 calls. Press <b>New samples</b>.',set:{how:'cem',b:8,n:64,k:2},run:()=>{seed=17}},
      {text:'With 8 samples per round it ends at the wrong object more than half of the time, as here. Press <b>New samples</b> a few times. The argmax is now only a guess.',set:{how:'cem',b:8,n:8,k:2},run:()=>{seed=9}},
      {text:'Your turn. Get the wrong-object rate to 5% or less with as few calls as you can. Is it better to spend them on samples or on rounds?',set:{how:'cem',b:8,n:16,k:1},run:()=>{seed=14}}],
    update(p,ch){if(!('how'in ch)){const h='b'in ch?'list':'n'in ch||'k'in ch?'cem':p.how;if(h!==p.how)return ui.set({how:h})} // a slider belongs to one method
      dots.wipe();sets=[];if(p.how==='list'){const L=S.grid(+p.b);sets=[L.map(q=>mk(q,C.ink,.03))];a=S.bestOf(L)}else{const c=S.cem(+p.n,S.keep(+p.n),+p.k,rng(seed));sets=c.all.map((L,i)=>L.map(q=>mk(q,i===c.all.length-1&&i?C.red:0x55595a,.026)));a=c.a;fail=cache[p.n+'|'+p.k]??=S.wrong(+p.n,+p.k,rng(5))}
      const r=mk(a,C.red,.055);r.position.y=.04;t0=0;lq.pos.set(a[0]+.1,.02,a[1]+.32);lq.text('Q = '+S.Q(a).toFixed(2));go()},
    frame(dt,t,p){t0+=dt;sets.forEach((L,i)=>L.forEach(m=>m.visible=t0>i*.7));arm.drive(dt)},
    live(p){const L=p.how==='list',calls=L?p.b**2:p.n*p.k,q=S.Q(a);return{big:[[q.toFixed(2),`Q of the action it found. Best: ${S.TOP}`,q<.62],[calls,'network calls for this action'],L?[big(p.b**7),'calls if the action had 7 numbers']:[Math.round(fail*100)+'%','of 300 searches end at a wrong object',fail>.05]],
      tex:L?String.raw`a^*=\arg\max_{a\in\text{bins}}Q(s,a),\qquad \text{calls}=${p.b}^{\,2}=${p.b**2}\quad(${p.b}^{\,7}=\text{${big(p.b**7)}})`:String.raw`a^i\sim\mathcal N(\mu,\sigma^2),\quad (\mu,\sigma)\leftarrow\text{fit to the best }${S.keep(+p.n)}\text{ of }${p.n},\qquad\text{calls}=${p.n}\cdot${p.k}=${calls}`}}}}
argmax.view={eye:[1.0,5.0,5.0],look:[0,.42,-.25]};
