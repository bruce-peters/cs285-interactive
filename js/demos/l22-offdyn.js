// Clip 1, second demo: the simulator is missing a clamp. A reward correction from two classifiers makes the policy avoid moves that only work in simulation.
import {THREE,C,rng,Arm} from '../stage.js';import {tiles,ramp} from '../kit.js';import {fly} from './l22-fly.js';import * as O from './l22-offdyn.sim.js';
const S=.42,H=.5;
export default function offdyn(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.02;const T=tiles(st,{nx:O.NX,nz:O.NZ,size:S,gap:.03}),pos=(i,j)=>T.at(i,j),lines=st.group();
  const part=new THREE.Mesh(new THREE.BoxGeometry(.2,.2,.2),new THREE.MeshStandardMaterial({color:C.yellow,roughness:.6}));part.castShadow=true;st.scene.add(part);
  const mk=op=>{const m=st.mesh(new THREE.BoxGeometry(S-.06,.62,S*3-.06),0x5b6266,[pos(4,2)[0],.35,pos(4,2)[1]],{metalness:.4,...(op<1?{transparent:true,opacity:op}:{})});return m},solid=mk(1),ghost=mk(.28);
  const g=pos(...O.GOAL),s=pos(...O.START),ring=st.mesh(new THREE.TorusGeometry(.15,.03,12,32),C.yellow,[g[0],.09,g[1]]);ring.rotation.x=-Math.PI/2;
  st.label('start',[s[0],.1,s[1]+.33]);st.label('goal',[g[0],.1,g[1]+.33]);const lc=st.label('',[pos(4,2)[0],.95,pos(4,1)[1]]),end=st.label('',[0,1.1,0]);end.on=false;
  const memo=new Map();let p={},D=null,A=null,B=null,sig='',path=[];
  const data=q=>{const k=[q.world,q.n,q.un].join();if(!memo.has(k))memo.set(k,O.collect(q.world,+q.n,rng(5),q.un));return memo.get(k)};
  // the settings in the words of the simulation
  const view=q=>({...q,world:q.open?'open':'clamp',mode:+q.lam===0?'none':q.two?'both':'sas'});
  const probe=()=>D[O.id(3,3)][0],into=O.id(4,3);
  const draw=(P,y,o)=>st.line(P.map(([i,j])=>{const[a,b]=pos(i,j);return[a,y,b]}),{parent:lines,...o});
  return{
    controls:[{id:'lam',label:'Weight on the correction',min:0,max:2,step:.1,value:0,fmt:v=>(+v).toFixed(1)},{id:'n',label:'Real tries of each move',min:10,max:200,step:10,value:100},{id:'two',type:'toggle',label:'Use the second classifier',value:true},
      {id:'un',type:'toggle',label:'Little real data in front',value:false},{id:'open',type:'toggle',label:'Clamp only in simulator',value:false}],
    steps:[
      {text:'The arm carries a part from start to goal, one tile at a time, and each move costs 1. The route is planned in a simulator that does not know about the clamp. In the simulator the straight route takes 8 moves. The real arm stops at the clamp.',set:{open:false,two:true,n:100,lam:0,un:false}},
      {text:'Now the correction counts. Try each move 100 times in both worlds and ask a classifier: real or simulated? Moves that never happen in the real cell get a big minus. Tiles show the worst correction for a move from there. The policy still trains in the simulator, but it now goes around.',set:{open:false,two:true,n:100,lam:1,un:false}},
      {text:'Why two classifiers? Here the real arm has hardly been in the front row. The first classifier alone calls that whole row fake, just because real data is rare there. So the policy takes the long way at the back: 14 moves.',set:{open:false,two:false,n:100,lam:1,un:true}},
      {text:'The second classifier only sees where the arm was and which move it chose. Subtracting it removes the "rarely visited" part. What is left is the difference in <i>dynamics</i>. The short way in front is open again: 10 moves.',set:{open:false,two:true,n:100,lam:1,un:true}},
      {text:'When does this not work? Now the simulator has a clamp that the real cell does not have. The correction can only forbid. The policy never sees the straight route succeed in the simulator, so it keeps taking 10 moves where 8 would do.',set:{open:true,two:true,n:100,lam:1,un:false}},
      {text:'Your turn. Back to the real clamp. Lower the weight until the arm gets stuck again. Then add real tries: the correction grows, and a smaller weight is enough. Going around costs 2 extra moves, so the weighted correction must be worth more than that.',set:{open:false,two:true,n:20,lam:1,un:false}}],
    update(q){p=q=view(q);const k=JSON.stringify(q);if(k===sig)return;sig=k;D=data(q);const pl=O.plan(q.world,q.mode==='none'?null:D,q.mode,+q.lam);A=O.walk(q.world,pl.pi,false);B=O.walk(q.world,pl.pi,true);
      solid.visible=q.world==='clamp';ghost.visible=q.world==='open';lc.text(q.world==='clamp'?'clamp: the simulator does not have it':'only in the simulator');
      const W=O.wall(q.world,false);for(let j=0;j<O.NZ;j++)for(let i=0;i<O.NX;i++){const sid=O.id(i,j);let m=0;if(q.mode!=='none')for(let a=0;a<4;a++){const[t,pr]=[...O.next(i,j,a,W)].sort((x,y)=>y[1]-x[1])[0];if(pr>.5&&t!==sid)m=Math.min(m,O.delta(D[sid][a],t,q.mode))}
        T.tile(i,j).set({color:ramp(Math.min(1,-m*.13)),h:.05,text:m<-.95?m.toFixed(1).replace('-','−'):''})}
      lines.wipe();draw(A.P,.1,{color:C.grey,width:4});draw(B.P,.13,{color:C.red,width:6});end.on=false;path=[...B.P,...(B.stuck?[[B.stuck[0]+.12,B.stuck[1]]]:[])].map(([i,j])=>{const[a,b]=pos(Math.floor(i),j);return[a+(i%1)*S,.3,b]});fly(arm,path,{once:true})},
    frame(dt){arm.drive(dt);part.position.set(arm.pos.x,arm.pos.y-.08,arm.pos.z);const d=arm.job?.done;if(d&&!end.on){end.on=true;end.text(B.ok?'at the goal':'stopped by the clamp');end.pos.set(arm.pos.x,1.15,arm.pos.z)}if(d&&arm.job.wait>2&&!st.paused){end.on=false;fly(arm,path,{once:true})}},
    live(q){q=view(q);const m=O.terms(probe(),into),f=v=>(Math.abs(v)<.05?0:v).toFixed(1).replace('-','{-}'),d=O.delta(probe(),into,'both'),h=q.mode==='sas';
      const L=q.world==='clamp';return{big:[[B.ok?B.steps+' moves':'stuck','on the real arm (red)',!B.ok],[A.steps+' moves','what the simulator promised'],[(q.mode==='none'?0:O.delta(probe(),into,q.mode)).toFixed(1).replace('-','−'),L?'correction for the move into the clamp':'correction for the same move, blocked in the simulator']],
        tex:String.raw`\begin{aligned}\Delta r&=\log p(\text{real}\mid s,a,s')-\log p(\text{sim}\mid s,a,s')\;${h?String.raw`\color{grey}`:''}{-\log p(\text{real}\mid s,a)+\log p(\text{sim}\mid s,a)}\\&=(${f(m.sas)})-(${f(m.sasS)})\;${h?String.raw`\color{grey}`:''}{-(${f(m.sa)})+(${f(m.saS)})}\;\color{inherit}=${f(h?m.sas-m.sasS:d)}\end{aligned}`,
        note:q.mode==='none'?'The weight is 0, so the correction is not used yet. The numbers are for the straight move into the clamp.':q.lam*-O.delta(probe(),into,q.mode)*.92<2&&L?'The weighted correction is worth less than the 2 extra moves, so the policy prefers the route that only works in simulation.':''}}}}
offdyn.view={eye:[0,5.2,4.4],look:[0,.32,-.2]};
