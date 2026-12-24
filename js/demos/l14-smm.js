// Lecture 14, clip 3: state marginal matching as a game between a policy and a density model. Exact dynamic programming on a three-room table.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ramp,ball,every} from '../kit.js';import {NX,NZ,N,T as LEN,START,WALLS,FREE,F,target,game,KL} from './l14-smm.sim.js';
const S=.45,MAX=60;
export default function smm(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(NX*S+.16,.05,NZ*S+.16),0x5d6263,[0,-.03,0]);fl.castShadow=false;const T=tiles(st,{nx:NX,nz:NZ,size:S,gap:.03}),lines=st.group(),me=ball(st,[0,0,0],{color:C.ink,r:.1}),at=s=>T.all[s];
  for(const s of WALLS)at(s).set({color:ramp(1,0x5b6266,0x5b6266),h:.42});const rm=st.label('right room',[4*S,.05,3.95*S]),s0=st.label('start',[0,0,0]);
  let G=null,p={},pt=target(1),todo=0,hist=[],ph=0,sig='',other=new Map(),Hs=new Float64Array(N);
  const reset=()=>{G=game(rng(3));pt=target(+(p.more??1));hist=[];todo=0;ph=0};
  const one=()=>{G.round(p.all,pt);hist.push([G.k,KL(G.mix,pt),KL(G.last,pt)]);ph=0};
  const paint=()=>{const r=FREE.map(s=>G.r[s]),lo=Math.min(...r),hi=Math.max(...r);lines.wipe();
    for(const s of FREE){let h=.05,c=ramp(0,C.red),t='';if(p.view==='r'){const f=G.k?(G.r[s]-lo)/(hi-lo||1):.5;h=.05+.2*f;c=ramp(f,C.yellow)}else{const d=p.view==='new'?G.last:G.mix,v=G.k?d[s]*F:0;h=.05+Math.min(.22,.05*v);c=ramp(Math.min(1,v/3.2),C.red);t=G.k&&p.view==='mix'?Math.round(100*d[s]/pt[s])+'%':'';if(t.length>4)t='>999'}at(s).set({color:c,h,text:t,ink:'#111'});Hs[s]=h}
    if(G.k)st.line(G.path.map((s,i)=>[at(s).x,Hs[s]+.05+.0015*i,at(s).z]),{color:C.red,width:3.5,parent:lines});s0.pos.set(at(START).x-.02,Hs[START]+.03,at(START).z+.33)};
  const tick=every(.11,()=>{if(todo>0){todo--;one();paint();ui.refresh()}});
  const cmp=()=>{const k=[p.all,p.more].join();if(!other.has(k)){const g=game(rng(3)),t=target(+p.more),o=[];for(let i=1;i<=MAX;i++){g.round(!p.all,t);o.push([i,KL(g.mix,t)])}other.set(k,o)}return other.get(k)};
  const go=(n,done=false)=>()=>{sig='';todo=n;want=n;jump=done};let want=0,jump=false;
  return{
    controls:[{id:'view',type:'choice',label:'What to show',value:'mix',options:[['r','Reward'],['new','Newest policy'],['mix','All policies']]},
      {id:'more',label:'Right room wanted',min:1,max:8,step:1,value:1,fmt:v=>v+' × as much'},{id:'all',type:'toggle',label:'Model remembers all states',value:false},{id:'r1',type:'button',label:'1 round',run(){todo++}},{id:'r10',type:'button',go:1,label:'10 rounds',run(){todo+=10}},{id:'new',type:'button',label:'Start over',run(){sig='';want=0;ui.set({})}}],
    steps:[
      {text:'A gripper starts in the middle room and makes 20 moves per run. Wanted: every cell equally often. Yellow is the reward $\\log p^\\star(s)-\\log p_\\pi(s)$: high where the density model says it was too rarely. The red line is the best path for it. Press <b>1 round</b> a few times.',set:{all:false,view:'r',more:1},run:go(2)},
      {text:'Here the model only sees the newest policy. So each policy runs to where the last one was not, and then back again. Percent: time spent there over time wanted, for all rounds together. After 60 rounds the right room is nearly empty, and the KL is stuck near 1 bit.',set:{all:false,view:'mix',more:1},run:go(60)},
      {text:'One change: fit the model to <b>all states so far</b>. Now old places stay on record and nothing is worth going back to too often. After 60 rounds the KL is 0.06 bits, and every cell has at least 40% of its share.',set:{all:true,view:'mix',more:1},run:go(60)},
      {text:'The same run, but only its newest policy. It is still a single path, with a bad KL of its own. What matches the target is the <b>mixture</b>: before each run, pick one of the 60 policies at random. That is $\\pi^\\star=\\sum_k\\pi^k$ on the slide.',set:{all:true,view:'new',more:1},run:go(60,true)},
      {text:'The target is yours to choose. Say the parts are in the right room, so you want 5 times as much time there. The same loop heads for that. It needs more rounds, because every run also has to cross the middle.',set:{all:true,view:'mix',more:5},run:go(60)},
      {text:'Your turn. Can the wrong loop (newest policy only) ever get the KL of all policies below 0.5 bits? Try other targets and many rounds. Then find out how many rounds the right loop needs for 0.1 with the uniform target.',set:{all:false,view:'mix',more:3},run:go(0)}],
    update(q){p=q;const s=[p.all,p.more].join();if(s!==sig){const n=sig===''?want:Math.min(MAX,G?.k||0);sig=s;reset();if(jump)for(let i=0;i<n;i++)one();else todo=n;jump=false}paint()},
    frame(dt){tick(dt);if(!G.k)return void me.position.set(at(START).x,Hs[START]+.1,at(START).z);ph+=dt*5;const L=G.path.length-1;if(ph>L+4)ph=0;const i=Math.min(L,Math.floor(ph)),f=Math.min(1,ph-i),a=G.path[i],b=G.path[Math.min(L,i+1)];me.position.set(at(a).x+(at(b).x-at(a).x)*(i<L?f:0),Math.max(Hs[a],Hs[b])+.1,at(a).z+(at(b).z-at(a).z)*(i<L?f:0))},
    live(){const m=G.k?KL(G.mix,pt):0,n=G.k?KL(G.last,pt):0,R=FREE.filter(s=>s%NX>7),sh=R.reduce((t,s)=>t+G.mix[s],0),w=R.reduce((t,s)=>t+pt[s],0),c=2*NX+9,f=v=>v.toFixed(2);
      return{big:[[G.k,'rounds = policies so far'],[G.k?f(m):'–','bits, KL of all policies to the target',G.k>30&&m>.5],[G.k?f(n):'–','bits, KL of the newest policy alone'],[Math.round(sh*100)+'%',`of the time in the right room (wanted ${Math.round(w*100)}%)`,G.k>30&&sh<w/2]],
        tex:G.k?String.raw`\tilde r=\log p^\star-\log p_\pi=\log ${pt[c].toFixed(3)}-\log ${invModel(c)}=${f(G.r[c])}\quad\text{centre of the right room}`:String.raw`\tilde r(s)=\log p^\star(s)-\log p_\pi(s)`,note:''}},
    plotLabel:'KL divergence between the mixture of policies and the target, against rounds',
    plot(svg){const x0=Math.max(0,G.k-MAX);chart(svg,{x:[x0,x0+MAX],y:[0,3.5],xl:'rounds',yl:'KL of all policies to the target, in bits',mark:G.k||null,series:[...(x0?[]:[{pts:cmp(),color:'currentColor',label:!p.all?'all states':'newest only',dash:1}]),...(hist.length>1?[{pts:hist.filter(h=>h[0]>=x0).map(h=>[h[0],h[1]]),color:'var(--red)',label:'this run'}]:[])]})}};
  function invModel(c){return(pt[c]/Math.exp(G.r[c])).toFixed(3)}}
smm.view={eye:[.9,4.7,4.5],look:[0,.05,.1]};
