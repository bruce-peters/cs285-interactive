// Clip 2: two policies that almost agree. How far apart are the places they end up in, and what does the bound promise?
import {THREE,C,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';
import {L,T,forward,tv,exactBound} from './l9-drift.sim.js';
const NC=21,DT=T/(NC-1),SZ=.215,HT=.95,WORLD={none:[0,0],noise:[0,.3],steer:[.7,0]},pc=v=>(+v).toFixed(3).replace(/0$/,'');
export default function drift(st,ui){
  st.mesh(new THREE.BoxGeometry(4.75,.06,2.15),C.table,[0,-.04,0]).castShadow=false;
  const G=tiles(st,{nx:NC,nz:L,size:SZ,gap:.02}),top=[],base=[.945,.945,.93],mark=st.line([[0,0,0],[0,0,1]],{width:3});
  for(let j=0;j<L;j++)for(let i=0;i<NC;i++){const m=new THREE.Mesh(new THREE.BoxGeometry(SZ-.02,1,SZ-.02),new THREE.MeshStandardMaterial({color:C.red,roughness:.6}));m.castShadow=true;G.group.add(m);top.push(m)}
  const z0=-L*SZ/2,z1=-z0,x=i=>(i-(NC-1)/2)*SZ;st.label('time step 0',[x(0)-.05,.02,z1+.2]);st.label('40',[x(NC-1),.02,z1+.2]);st.label('middle lane',[x(0)-.42,.05,0]);st.label('right edge',[x(0)-.42,.05,z1-SZ/2]);const lt=st.label('',[0,0,0]);
  let A,B,D;
  return{
    controls:[{id:'w',type:'choice',label:'After a slip',value:'none',options:[['none','Nothing brings it back'],['steer','The policy steers back'],['noise','Random side steps too']]},{id:'e',label:'Share of steps where they differ, ε',min:0,max:.2,step:.005,value:.05,fmt:pc},{id:'t',label:'Time step t',min:0,max:T,step:2,value:10}],
    steps:[
      {text:'A gripper slides a cable along a strip with 9 lanes. Time runs left to right. The height of a tile is the chance to be in that lane at that time. The old policy always goes straight, so all its chance sits in the middle lane.',set:{w:'none',e:0,t:10}},
      {text:'The new policy is the same, except that in every state it slips one lane to the right with chance $\\varepsilon=0.05$. <b>Red</b> is where the new policy is and the old one is not. <b>Black</b> is where only the old one is. At step 10 the red part of the column adds up to 0.40.',set:{w:'none',e:.05,t:10}},
      {text:'Why 0.40? To still agree at step 10, the new policy must not have slipped in any of 10 steps: $0.95^{10}=0.60$. The rest is $1-0.95^{10}$. The simpler bound $\\varepsilon t$ says 0.50. At step 40 it says 2, which tells you nothing, because a chance cannot differ by more than 1.',set:{w:'none',e:.05,t:40}},
      {text:'Same $\\varepsilon$, but now the policy steers back to the middle. The difference stops growing at about 0.07. The bound has not changed: it only knows $\\varepsilon$ and $t$. It holds for the worst task, and most tasks are kinder.',set:{w:'steer',e:.05,t:40}},
      {text:'With a smaller $\\varepsilon$, the two policies visit nearly the same places for longer, even in the worst task. That is the reason for small policy changes: the states you already have stay good stand-ins for the states you will get.',set:{w:'none',e:.01,t:20}},
      {text:'Your turn. Nothing brings the cable back. Find the largest $\\varepsilon$ that keeps the difference at step 20 below 0.1. Guess it first with the simple bound $\\varepsilon t$.',set:{w:'none',e:.05,t:20}}],
    update(p){const[s,n]=WORLD[p.w];A=forward(0,s,n);B=forward(+p.e,s,n);D=A.map((a,t)=>tv(a,B[t]));
      for(let j=0;j<L;j++)for(let i=0;i<NC;i++){const a=A[i*DT][j],b=B[i*DT][j],lo=Math.min(a,b),d=b-a,m=top[j*NC+i],h=Math.abs(d)*HT;G.tile(i,j).set({h:.02+lo*HT,color:ramp(Math.min(1,.06),C.grey)});m.visible=h>.004;if(m.visible){m.scale.y=h;m.position.set(x(i),.02+lo*HT+h/2,(j-(L-1)/2)*SZ);m.material.color.setHex(d>0?C.red:C.ink)}}
      const i=+p.t/DT;mark.geometry.setPositions([x(i)-SZ/2,.03,z1+.03,x(i)+SZ/2,.03,z1+.03]);lt.text(`t = ${+p.t}`);lt.pos.set(x(i),.02,z1+.2);lt.on=+p.t>4&&+p.t<36},
    live(p){const t=+p.t,e=+p.e,m=D[t],b=exactBound(e,t);return{big:[[m.toFixed(3),'difference measured at step t'],[b.toFixed(3),'bound 1 − (1 − ε)ᵗ'],[(e*t).toFixed(3),'simple bound εt',e*t>=1],[m>1e-9?(e*t/m).toFixed(1)+' ×':'…','simple bound compared with measured']],
      tex:String.raw`\tfrac12\sum_s|p_{\theta'}(s_{${t}})-p_\theta(s_{${t}})|=${m.toFixed(3)}\;\le\;1-(1-${pc(e)})^{${t}}=${b.toFixed(3)}\;\le\;${pc(e)}\cdot${t}=${(e*t).toFixed(2)}`,
      note:p.w==='none'&&t===20&&e>0&&m<.1?e===.005?'Solved: 0.1 / 20 = 0.005. In the worst case the simple bound is a good guide as long as εt is small.':'It is below 0.1. A slightly larger ε would do too.':''}},
    plotLabel:'Difference between the two state distributions against time, and the two bounds',
    plot(svg,p){const e=+p.e,ts=Array.from({length:T+1},(_,t)=>t);chart(svg,{x:[0,T],y:[0,1],xl:'time step t',yl:'difference',mark:+p.t,series:[{pts:ts.map(t=>[t,Math.min(1,e*t)]),color:'light-dark(#8a7400,#e0bf2e)',label:'εt',dash:1},{pts:ts.map(t=>[t,exactBound(e,t)]),color:'currentColor',label:'1−(1−ε)ᵗ',dash:1},{pts:D.map((d,t)=>[t,d]),color:'var(--red)',label:'measured'}]})}}}
drift.view={eye:[-.35,3.3,3.7],look:[-.05,.12,.08]};
