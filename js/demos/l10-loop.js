// Clip 1: one plan sent blind (open loop) against a policy that keeps looking (closed loop), with noise and with a wrong model.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {ball} from '../kit.js';
import {T,START,GOAL,MUGS,LOOKS,CM,WIN,rollout,rates} from './l10-loop.sim.js';
const Y=.28,N=30,cm=v=>(v*CM).toFixed(1),pc=v=>Math.round(v*100)+'%';
export default function loop(st){
  st.table();const arm=new Arm(st);arm.grip=.004;MUGS.forEach(m=>st.mug(...m));
  const ring=st.mesh(new THREE.TorusGeometry(WIN,.022,12,40),C.yellow,[GOAL[0],.03,GOAL[1]]);ring.rotation.x=-Math.PI/2;
  st.label('goal',[GOAL[0],.06,GOAL[1]+.34]);st.label('start',[START[0],.06,START[1]+.3]);const end=st.label('',[0,1,0]);end.on=false;
  const runs=st.group(),marks=st.group();let seed=2,res={ok:0,hit:0,rms:0},curve=[],main=null,cur=null;
  function build(p){const L=LOOKS[p.looks],u=rng(seed*31+5);runs.wipe();marks.wipe();const all=[];for(let i=0;i<N;i++)all.push(rollout(L,+p.sigma,+p.bend,u));
    all.forEach((r,i)=>st.line(r.P.map(q=>[q[0],.02,q[1]]),{color:C.red,width:i?1.3:4.5,opacity:i?.45:1,parent:runs}));main=all[0];
    st.line([[START[0],.012,START[1]],[GOAL[0],.012,GOAL[1]]],{color:C.ink,width:2.5,parent:runs});
    for(const t of main.seen){const q=main.P[t];if(q){const b=new THREE.Mesh(new THREE.SphereGeometry(.045,16,12),new THREE.MeshStandardMaterial({color:C.yellow}));b.position.set(q[0],.045,q[1]);marks.add(b)}}
    end.on=false;arm.play(main.P.map(q=>[q[0],Y,q[1]]),{once:true})}
  const D={
    controls:[{id:'looks',label:'Times it looks at the state',min:0,max:8,step:1,value:0,fmt:v=>LOOKS[v]===1?'1 (open loop)':LOOKS[v]===T?'36 (every step)':LOOKS[v]},
      {id:'sigma',label:'Random error per move, σ',min:0,max:.05,step:.005,value:0,fmt:v=>(v*CM).toFixed(2)+' cm'},
      {id:'bend',label:'Model error: moves turned by',min:0,max:6,step:.5,value:0,fmt:v=>(+v).toFixed(1)+'°'},
      {id:'again',type:'button',go:1,label:'New random errors',run:()=>{seed++;build(cur)}}],
    steps:[
      {text:'The gripper must pass between two mugs and stop in the yellow ring. It looks once, plans all 36 moves (black line), then sends them without looking again. The world does exactly what the model says, so one look is enough.',set:{looks:0,sigma:0,bend:0}},
      {text:'Now each move lands about half a centimeter off, at random. The thin red lines are 30 runs of the same plan. No better plan exists at $t=1$, and still most runs miss the ring. The errors add up, and nobody is watching.',set:{looks:0,sigma:.03,bend:0}},
      {text:'Close the loop: look after every move and aim again from where the arm really is. Yellow dots are looks. Same noise, same arm, and nearly every run arrives. Only the errors since the last look are left.',set:{looks:8,sigma:.03,bend:0}},
      {text:'Look 6 times instead. The arm runs 6 moves blind, then corrects. The chart shows every option between open loop and full feedback. Drag <b>Times it looks</b> and compare.',set:{looks:4,sigma:.03,bend:0}},
      {text:'No noise now, but the model is wrong: every real move is turned by 4 degrees, like a badly calibrated camera. Open loop misses by the same amount every time. Add one or two looks and watch it recover, still using the wrong model.',set:{looks:0,sigma:0,bend:4}},
      {text:'Your turn. The noise is worse here and each look costs time. What is the smallest number of looks that gets at least 90% of the runs into the ring?',set:{looks:0,sigma:.04,bend:0}}],
    update(p,ch){cur=p;if(!ch||'sigma'in ch||'bend'in ch){curve=LOOKS.map(L=>[L,rates(L,+p.sigma,+p.bend,rng,500).ok])}res=rates(LOOKS[p.looks],+p.sigma,+p.bend,rng,2000);build(p)},
    frame(dt){arm.drive(dt);if(arm.job?.done&&!end.on){end.on=true;end.text(main.hit?'stopped: touched a mug':main.ok?'in the ring':`missed by ${cm(main.miss)} cm`);end.pos.set(arm.pos.x,.95,arm.pos.z+.1)}},
    live(p){const L=LOOKS[p.looks],k=T/L,s=(p.sigma*CM).toFixed(2),d=(p.sigma*CM*Math.sqrt(k)).toFixed(1);
      return{big:[[pc(res.ok),'of 2,000 runs end in the ring',res.ok<.9],[pc(res.hit),'touch a mug',res.hit>.02],[(res.rms*CM).toFixed(1)+' cm','typical distance from the goal at the end',res.rms>WIN],[k,'moves made blind between looks']],
        tex:(L===1?String.raw`\mathbb E[\textstyle\sum_t r(s_t,a_t)\mid a_1,\dots,a_T]=${res.ok.toFixed(2)}`:String.raw`\mathbb E_{\tau\sim p(\tau)}[\textstyle\sum_t r(s_t,a_t)]=${res.ok.toFixed(2)}`)+String.raw`\qquad \text{blind drift}=\sigma\cdot${k}^{1/2}=${s}\cdot${Math.sqrt(k).toFixed(1)}=${d}\text{ cm}`,
        note:p.sigma==.04&&p.bend==0&&res.ok>=.9?`${L} looks reach ${pc(res.ok)}. ${LOOKS[p.looks-1]&&curve[p.looks-1][1]<.9?'One setting fewer drops below 90%.':'Try fewer.'}`:'Reward: 1 if the run ends within 2.4 cm of the goal without touching a mug, otherwise 0.'}},
    plotLabel:'Share of runs that succeed against the number of looks',
    plot(svg,p){chart(svg.closest('.live').querySelector(':scope>svg'),{x:[1,36],y:[0,1],xl:'times it looks at the state',yl:'share of runs that end in the ring',mark:LOOKS[p.looks],series:[{pts:curve,color:'var(--red)',label:'success',dots:1}]})}};return D}
loop.view={eye:[1.5,7,5.1],look:[0,.75,-.6]};
