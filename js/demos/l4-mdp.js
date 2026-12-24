// Lecture 4, clip 1: a small MDP. One run and its probability, then all runs together.
import {THREE,C,rng} from '../stage.js';import * as M from './l4-mdp.sim.js';
const X=t=>-1.62+t*1.08,Z=s=>-.95+s*.95,W=.44;
export default function mdp(st,ui){
  const mat=(c,o={})=>new THREE.MeshStandardMaterial({color:c,roughness:.75,...o}),edges=st.group(),path=st.group(),cols=[],lab=[];
  const floor=st.mesh(new THREE.BoxGeometry(4.6,.06,3.2),0xeceeea,[0,-.03,.1]);floor.castShadow=false;
  for(let t=0;t<M.T;t++){st.label(`t = ${t+1}`,[X(t),.02,1.72]);for(let s=0;s<3;s++){const b=st.mesh(new THREE.BoxGeometry(W,.03,W),0xc6cac7,[X(t),.015,Z(s)]);b.castShadow=false;const m=new THREE.Mesh(new THREE.BoxGeometry(W*.8,1,W*.8),mat(C.red));m.castShadow=true;st.scene.add(m);cols.push(m);lab.push(st.label('',[X(t),.3,Z(s)]))}}
  M.S.forEach((n,s)=>st.label(n,[-2.35,.02,Z(s)]));
  const dot=st.mesh(new THREE.SphereGeometry(.1,24,16),C.ink,[0,0,0]),la=st.label('',[0,0,0]);let run=[],mu=[],q=0,ph=0,seed=5;const top=(t,s)=>.05+.9*(mu[t][s][0]+mu[t][s][1]);
  const strip=(a,b,w,c,y)=>{const L=Math.hypot(b[0]-a[0],b[1]-a[1]),m=new THREE.Mesh(new THREE.BoxGeometry(L,.012,w),mat(c));m.position.set((a[0]+b[0])/2,y,(a[1]+b[1])/2);m.rotation.y=-Math.atan2(b[1]-a[1],b[0]-a[0]);m.receiveShadow=true;edges.add(m)};
  const draw=p=>{path.wipe();st.line(run.map(([s],t)=>[X(t),top(t,s)+.09,Z(s)]),{color:C.ink,width:4,parent:path});ph=0};
  const P=p=>[+p.p0,+p.p1],again=p=>{run=M.sample(P(p),+p.w,rng(++seed));draw(p)};
  return{
    controls:[{id:'p0',label:'π(fast | steady)',min:0,max:1,step:.05,value:.5,fmt:v=>(+v).toFixed(2)},{id:'p1',label:'π(fast | wobbling)',min:0,max:1,step:.05,value:.5,fmt:v=>(+v).toFixed(2)},{id:'w',label:'p(wobbling | steady, fast)',min:.1,max:.9,step:.1,value:.5,fmt:v=>(+v).toFixed(1)},{id:'c',label:'Reward per step once spilled',min:-6,max:1,step:.5,value:-3},{id:'go',type:'button',label:'New run',go:1,run:()=>again(ui.p)}],
    steps:[
      {text:'Carry a full mug for 4 steps: slow (reward 1) or fast (reward 2). Fast can make it wobble, and fast while wobbling spills it half the time. The black line is one run. Press <b>New run</b> a few times.',set:{p0:.5,p1:.5,w:.5,c:-3}},
      {text:'The chance of a run is a product. The numbers over π are your policy\'s choices. The numbers over p are the world\'s answers. Drag <b>π(fast | steady)</b>: only the π numbers change.',set:{p0:.8,p1:.5,w:.5,c:-3}},
      {text:'The red columns put all possible runs together: how likely each state is at each t. Each t adds up to 100%, and it only depends on the t before it. That is the Markov chain.',set:{p0:.8,p1:.8,w:.5,c:-3}},
      {text:'J is the average total reward over all runs. Always fast earns 2 at first, then the mug spills and costs 3 per step. J is 4.25, hardly more than always slow (4.00).',set:{p0:1,p1:1,w:.5,c:-3}},
      {text:'Your turn. Find the policy with the highest J. Then raise the spill reward until spilling on purpose pays. That is a mistake in the reward, and RL will use it.',set:{p0:0,p1:0,w:.5,c:-3}}],
    update(p,ch){mu=M.marginals(P(p),+p.w);let i=0;for(let t=0;t<M.T;t++)for(let s=0;s<3;s++,i++){const v=mu[t][s][0]+mu[t][s][1],h=Math.max(.002,.9*v);cols[i].scale.y=h;cols[i].position.set(X(t),.03+h/2,Z(s));cols[i].visible=v>.001;lab[i].on=v>.001;lab[i].text(Math.round(v*100)+'%');lab[i].pos.set(X(t)+.02,.04,Z(s)+.36)}
      edges.wipe();for(let t=0;t<M.T-1;t++)for(let s=0;s<3;s++)for(let n=0;n<3;n++){let f=0;for(const a of[0,1])for(const[k,x]of M.next(s,a,+p.w))if(k===n)f+=mu[t][s][a]*x;if(f>.004)strip([X(t),Z(s)],[X(t+1),Z(n)],.03+.3*f,0xdc9b95,.02+.001*(s*3+n))}
      if(!run.length||M.prob(run,P(p),+p.w).p===0)run=M.sample(P(p),+p.w,rng(seed));draw(p)},
    frame(dt){ph+=dt*.9;const L=run.length,k=Math.min(L-1,Math.floor(ph)),f=Math.min(1,Math.max(0,(ph-k-.45)/.55)),s=run[k][0],n=run[Math.min(L-1,k+1)][0],e=k<L-1?f*f*(3-2*f):0,x=X(k)+(X(Math.min(L-1,k+1))-X(k))*e,y=(top(k,s)*(1-e)+top(Math.min(L-1,k+1),n)*e)+.13+.18*Math.sin(Math.PI*e);dot.position.set(x,y,Z(s)+(Z(n)-Z(s))*e);la.pos.set(x+.05,y+.28,dot.position.z);la.text(run[k][0]===2?'spilled':M.A[run[k][1]]);if(ph>L+1.2)ph=0},
    live(p){const r=M.prob(run,P(p),+p.w),R=run.map(([s,a])=>M.reward(s,a,+p.c)),all=M.runs(P(p),+p.w,+p.c),J=M.J(P(p),+p.w,+p.c),sp=mu[3][2][0]+mu[3][2][1];const f=r.f.map((v,i)=>String.raw`\underset{${i%2?'p':String.raw`\pi`}}{${+v.toFixed(2)}}`).join(String.raw`\cdot`);
      return{big:[[(100*r.p).toFixed(1)+'%','p(τ), chance of this run'],[R.reduce((a,b)=>a+b,0),'its total reward'],[J.toFixed(2),all.length>1?`J, average over all ${all.length} possible runs`:"J. Only one run is possible"],[Math.round(sp*100)+'%','spilled at t = 4',sp>.3]],
        tex:String.raw`p(\tau)=${f}=${r.p<.0005?'0':r.p.toFixed(3)}\qquad R(\tau)=${R.map((v,i)=>i&&v>=0?'+'+v:v).join('')}`}}}}
mdp.view={eye:[.6,4.4,4.5],look:[-.1,0,.25]};
