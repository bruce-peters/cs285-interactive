// Clip 1: policy iteration and value iteration on a small known world, one sweep at a time.
import {THREE,C} from '../stage.js';import {tiles,ramp} from '../kit.js';import {pick,head,wide} from './l6-pick.js';
import {NX,NZ,S,PRIZE,MOVES,isEnd,outcomes,qs,zeros,RANDOM,evalSweep,viSweep,improve,evaluate} from './l7-dp.sim.js';
const f=v=>(v<-.005?'−':'')+Math.abs(v).toFixed(2),t=v=>(v<-.005?'-':'')+Math.abs(v).toFixed(2),TOL=1e-3,TXT={6:'tray 1',21:'bin .3',10:'gap',17:'gap'};
export default function dp(st,ui){
  wide(st);
  const T=tiles(st,{nx:NX,nz:NZ,size:.62}),H=T.all.map(()=>[0,1,2,3].map(()=>head(st,T.group,C.red,.06))),ring=st.mesh(new THREE.BoxGeometry(.66,.02,.66),C.ink,[0,0,0]);
  let V=zeros(),pi=RANDOM(),sweeps=0,rounds=0,d=null,changed=null,mode='pi';const reset=()=>{V=zeros();pi=RANDOM();sweeps=rounds=0;d=changed=null};
  const g=()=>+ui.p.g,sl=()=>+ui.p.slip;
  const sweep=()=>{const r=ui.p.m==='pi'?evalSweep(V,pi,g(),sl()):viSweep(V,g(),sl());V=r.V;d=r.d;sweeps++;if(ui.p.m==='vi')pi=improve(V,RANDOM(),g(),sl())};
  const better=()=>{const n=improve(V,pi,g(),sl());changed=n.filter((a,s)=>a!==pi[s]).length;pi=n;rounds++};
  const all=()=>{if(ui.p.m==='vi'){do sweep();while(d>TOL&&sweeps<3000);return}do{do sweep();while(d>TOL&&sweeps<3000);better()}while(changed&&rounds<60)};
  const draw=p=>{T.all.forEach((c,s)=>{const e=PRIZE[s];H[s].forEach(h=>h.visible=false);if(e!=null)return void c.set({color:e>0?ramp(e*.7+.3):ramp(1,C.ink),h:e>0?.1:.01,text:TXT[s],ink:e>0?'#111':'#fff'});
      c.set({color:V[s]>=0?ramp(V[s]*.9):ramp(-V[s]*.8,C.red),h:.06,text:f(V[s]).replace('0.','.')+'\u200b'});(pi[s]<0?[0,1,2,3]:[pi[s]]).forEach(a=>{const h=H[s][a];h.visible=true;h.scale.setScalar(pi[s]<0?.55:1);h.scale.z=.35;h.put(c.x,.08,c.z,MOVES[a],.262)})});
    const c=T.all[+p.s];ring.position.set(c.x,.03,c.z);ring.visible=!isEnd(+p.s)};
  let todo=null;pick(st,T.all.map(x=>x.m),s=>{if(!isEnd(s))ui.set({s})});
  return{
    controls:[{id:'m',type:'choice',label:'Method',value:'pi',options:[['pi','Policy iteration'],['vi','Value iteration']]},{id:'sw',type:'button',label:'One sweep of the table',run(){sweep();draw(ui.p)}},{id:'im',type:'button',label:'Improve the policy',disabled:()=>ui.p.m==='vi',run(){better();draw(ui.p)}},{id:'all',type:'button',go:true,label:'Run until nothing changes',run(){all();draw(ui.p)}},
      {id:'g',label:'Discount γ',min:.5,max:.98,step:.01,value:.9,fmt:v=>(+v).toFixed(2)},{id:'slip',label:'Chance to slip sideways',min:0,max:.4,step:.1,value:.2,fmt:v=>Math.round(v*100)+'%'},{id:'s',label:'Tile in the equation',min:0,max:S-1,step:1,value:3,fmt:v=>+v+1}],
    steps:[
      {text:'Here the robot knows the rules: the chance of each outcome for every tile and move. It starts by picking moves at random (four small heads per tile). The numbers are $V^\\pi$ of that random policy, found by sweeping over the table until they stop changing.',run:()=>todo=()=>{reset();const r=evaluate(V,pi,g(),sl(),TOL);V=r.V;sweeps=r.n;d=0},set:{m:'pi',g:.9,slip:.2,s:3}},
      {text:'Improve: every tile switches to the move with the highest $Q^\\pi(s,a)$. No policy network and no gradient, just an argmax. The heads near the bin now point at it, because the random policy rarely gets as far as the tray.',run:()=>todo=()=>{reset();const r=evaluate(V,pi,g(),sl(),TOL);V=r.V;sweeps=r.n;d=0;better()},set:{m:'pi',g:.9,slip:.2,s:14}},
      {text:'Evaluate the new policy, improve again, and repeat. In round 6 no tile wants to change any more, so this policy is optimal. Nearly every tile now goes for the tray and keeps away from the gap.',run:()=>todo=()=>{reset();all()},set:{m:'pi',g:.9,slip:.2,s:14}},
      {text:'Value iteration drops the policy. One sweep sets every tile to $\\max_a Q(s,a)$. After 3 sweeps the prizes have spread 3 tiles. Press One sweep and watch the value move.',run:()=>todo=()=>{reset();for(let i=0;i<3;i++)sweep()},set:{m:'vi',g:.9,slip:.2,s:3}},
      {text:'After 18 sweeps the values have settled. The heads were already final after 9: the best move only depends on which $Q$ is largest, so it is right before the numbers are.',run:()=>todo=()=>{reset();all()},set:{m:'vi',g:.9,slip:.2,s:14}},
      {text:'Your turn. No slipping now. The tray is 8 moves from the marked tile, the bin only 1. Lower $\\gamma$ and run again until the robot takes the bin. Can you predict the switch from $\\gamma^7=0.3$?',run:()=>todo=()=>{reset();all()},set:{m:'vi',g:.9,slip:0,s:14}}],
    update(p,v){if(p.m!==mode&&!todo)reset();mode=p.m;if(todo){const f=todo;todo=null;f()}draw(p)},
    live(p){const s=+p.s;if(isEnd(s))return{big:[['end','the run stops on this tile']],note:'Pick another tile.'};const x=qs(V,s,g(),sl()),m=Math.max(...x),b=x.indexOf(m),a=p.m==='pi'?(pi[s]<0?0:pi[s]):b,o=outcomes(s,a,sl());
      return{note:p.m==='pi'?'An outcome that ends the run counts only its reward. Any other outcome counts γ times the value of the tile it leads to.':'',big:[[String(sweeps),'sweeps over the table'],p.m==='pi'?[String(rounds),'policy improvements']:[d==null?'none':d<TOL?'under 0.001':d.toFixed(3),'largest change in the last sweep'],[p.m==='pi'?changed==null?'none':String(changed):f(V[s]),p.m==='pi'?'tiles changed their move last time':'value of the marked tile'],[MOVES[b][2],'best move for the marked tile']],
        tex:p.m==='pi'?String.raw`Q^\pi(s,\text{${MOVES[a][2]}})=${o.map(({n,p,r})=>`${p.toFixed(1)}\\cdot ${isEnd(n)?(r<0?`(${t(r)})`:t(r)):g().toFixed(2)+'\\cdot '+(V[n]<-.005?`(${t(V[n])})`:t(V[n]))}`).join('+')}=${t(x[a])}`:String.raw`V(s)\leftarrow\max_a Q(s,a)=\max(${x.map(t).join(',\\;')})=${t(m)}\quad\text{${MOVES.map(m=>m[2]).join(', ')}}`}}}}
dp.view={eye:[0,3.8,3.25],look:[0,0,.08]};
