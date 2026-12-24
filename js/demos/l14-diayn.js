// Lecture 14, clip 4: DIAYN. K skills and a discriminator that guesses the skill from the state. Both are updated every round.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ramp,ball,every} from '../kit.js';import {NX,NZ,N,START,T as LEN,diayn} from './l14-diayn.sim.js';
const S=.4,COL=[0xd7261e,0x1f6fb5,0xe69a00,0x2c8a4b,0x7a4bb0,0x00959c,0xd9569a,0x6b4a2b,0x7d8a00,0x3f4a52],SHOW=5,MAX=30;
export default function diaynDemo(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(NX*S+.16,.05,NZ*S+.16),0x5d6263,[0,-.03,0]);fl.castShadow=false;const Ti=tiles(st,{nx:NX,nz:NZ,size:S,gap:.03}),at=s=>Ti.all[s],lines=st.group(),lab=st.label('start',[at(START).x,.05,at(START).z+.3]);
  const B=COL.map(c=>ball(st,[0,-9,0],{color:c,r:.105})),L=COL.map((_,i)=>{const l=st.label(String(i+1),[0,.1,0]);l.on=false;return l});let A=null,p={},todo=0,hist=[],ph=0,key='';
  const reset=()=>{A=diayn(+p.K,rng(1));hist=[[0,A.mi]];todo=0;ph=0;draw()};
  const one=()=>{A.round(+p.alpha,p.sees);hist.push([A.k,A.mi]);ph=0;draw()};
  function draw(){lines.wipe();A.runs.forEach((R,z)=>R.slice(0,SHOW).forEach((P,i)=>{const o=(z-(A.K-1)/2)*.018,q=(i-SHOW/2)*.02;st.line(P.map((s,t)=>[at(s).x+o+q,.09+.004*z+.0008*t,at(s).z+o-q]),{color:COL[z],width:2.4,opacity:.75,parent:lines})}));
    B.forEach((b,z)=>{b.visible=z<A.K});L.forEach((l,z)=>{l.on=z<A.K});paint()}
  function paint(){for(let s=0;s<N;s++){let b=0,n=0;for(let z=0;z<A.K;z++){n+=A.count[z][A.sees==='pos'?s:s%NX];if(A.q(z,s)>A.q(b,s))b=z}const f=(A.q(b,s)-1/A.K)/(1-1/A.K);at(s).set({color:n<.3?ramp(0,C.red):ramp(.72*Math.max(0,f)**1.3,COL[b]),h:.05})}}
  const tick=every(.3,()=>{if(todo>0){todo--;one();ui.refresh()}});
  const go=(n,done=false)=>()=>{key='';want=n;jump=done};let want=0,jump=false;
  return{
    controls:[{id:'K',label:'Number of skills K',min:2,max:10,step:1,value:6},{id:'alpha',label:'How random the skills are',min:.1,max:4,step:.1,value:.2,fmt:v=>(+v).toFixed(1)},{id:'sees',type:'choice',label:'What the discriminator sees',value:'pos',options:[['pos','Sees the whole position'],['side','Sees only left to right']]},
      {id:'r1',type:'button',label:'1 round',run(){todo++}},{id:'r10',type:'button',go:1,label:'10 rounds',run(){todo+=10}},{id:'new',type:'button',label:'Start over',run(){key='';want=0;ui.set({})}}],
    steps:[
      {text:'Six skills, one colour each, start in the middle and make 9 moves per run. They have no goal and no reward from a task. Before any training they all wander the same way. A tile gets the colour of the skill that the <b>discriminator</b> would guess there. Pale means: no idea.',set:{K:6,alpha:.2,sees:'pos'},run:go(0)},
      {text:'Each round has two parts. The discriminator $q(z|s)$ is fitted to who was where. Then every skill is trained on $r=\\log q(z|s)-\\log p(z)$, so it goes where it is easy to recognise. Watch 10 rounds: the colours pull apart.',set:{K:6,alpha:.2,sees:'pos'},run:go(10)},
      {text:'The mean reward is now about 2.5 bits. That is close to $\\log_2 6=2.58$, the most you can get with six skills. But most skills end only 3 or 4 cells from the start, and 9 moves could take them much further. They only have to be <b>different</b>. Nothing asks them to go far or be useful.',set:{K:6,alpha:.2,sees:'pos'},run:go(20,true)},
      {text:'Now the discriminator only sees left to right. Skills that differ front to back earn nothing for it, so they sort themselves into columns, and fewer fit. What you show the discriminator decides what counts as a different skill.',set:{K:6,alpha:.2,sees:'side'},run:go(20)},
      {text:'Very random skills, 4 instead of 0.2. DIAYN asks for some randomness, because it makes a skill robust. With too much, the skills blur into each other and separate slowly.',set:{K:6,alpha:4,sees:'pos'},run:go(20)},
      {text:'Your turn. Make at least 7.5 skills that can be told apart (the last number on the right). Then try to do it with the discriminator that sees only left to right. How many can you get there, and why?',set:{K:4,alpha:1,sees:'pos'},run:go(0)}],
    update(q){p=q;const k=String(p.K);if(k!==key){const n=key===''?want:Math.min(10,A.k);key=k;reset();if(jump)for(let i=0;i<n;i++)one();else todo=n;jump=false}},
    frame(dt){tick(dt);ph+=dt*4.2;if(ph>LEN+5)ph=0;const i=Math.min(LEN,Math.floor(ph)),f=i<LEN?ph-i:0;for(let z=0;z<A.K;z++){const P=A.runs[z][0],a=at(P[i]),b=at(P[Math.min(LEN,i+1)]),o=(z-(A.K-1)/2)*.03,x=a.x+(b.x-a.x)*f+o,w=a.z+(b.z-a.z)*f+o*.5;B[z].position.set(x,.17,w);L[z].pos.set(x,.32,w)}},
    live(){const z=0,s=A.runs[0][0].at(-1),q=A.q(z,s),r=Math.log2(q)+Math.log2(A.K),f=v=>v.toFixed(2);return{big:[[A.k,'rounds'],[f(A.mi)+' bits',`mean reward on fresh runs (at most ${f(Math.log2(A.K))})`,A.k>8&&A.mi<.6*Math.log2(A.K)],[Math.round(A.acc*100)+'%',`right guesses of the skill (chance: ${Math.round(100/A.K)}%)`],[(2**Math.max(0,A.mi)).toFixed(1),'skills you can tell apart, 2 to the reward']],
      tex:String.raw`\text{skill 1, last step: }\ r=\log_2 q(z\mid s)-\log_2 p(z)=\log_2 ${f(q)}-\log_2\tfrac{1}{${A.K}}=${f(r)}`,note:''}},
    plotLabel:'Mean reward in bits against rounds, with the largest possible value',
    plot(svg){const x0=Math.max(0,A.k-MAX),m=Math.log2(A.K);chart(svg,{x:[x0,x0+MAX],y:[-.3,3.4],xl:'rounds',yl:'mean reward in bits. It is a lower limit for I(S;Z)',series:[{pts:[[x0,m],[x0+MAX,m]],color:'currentColor',label:'log K',dash:1},{pts:hist.filter(h=>h[0]>=x0),color:'var(--red)',label:'this run'}]})}}}
diaynDemo.view={eye:[.9,4.9,4.4],look:[0,.05,.12]};
