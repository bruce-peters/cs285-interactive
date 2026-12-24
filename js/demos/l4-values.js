// Lecture 4, clip 3: Q and V in a small grid that the reader can edit.
import {C,rng} from '../stage.js';import {ball} from '../kit.js';import * as G from './l4-grid.sim.js';import {gridView} from './l4-gridview.js';
const TM=30;
export default function values(st,ui){
  let M=G.MAP.slice(),pi=()=>G.random(),E=null,n=0,sel=14,gain=0,key='',path=[],ph=0,seed=1,did='',tool='';
  const click=s=>{const t=ui.p.tool;did='';if(t==='look'){if(M[s]==='.')sel=s}else if(s===G.START)did='The start cell has to stay free.';else{const old=M.slice(),c={pit:'P',wall:'#',goal:'G'}[t];if(t==='goal'){M=M.map(x=>x==='G'?'.':x);M[s]='G'}else M[s]=M[s]===c?'.':M[s]==='G'?'G':c;if(M.filter(x=>x==='P').length>3){M=old;did='Three pits is the most this grid takes.'}else if(t!=='goal'&&old[s]==='G')did='That is the goal. Choose Goal and click another cell to move it.';if(M[sel]!=='.')sel=G.START}ui.set({})};
  const V=gridView(st,{click}),me=ball(st,[0,0,0],{color:C.red,r:.075}),ls=st.label('start',[0,0,0]);
  const at=(t,p)=>TM-p.T+t,V0=p=>E.V[TM-p.T];
  const roll=p=>{const u=rng(++seed);let s=G.START;path=[s];for(let t=0;t<+p.T&&!G.ends(M[s]);t++){const w=pi(at(t,p),s);let r=u(),a=0;while(a<3&&(r-=w[a])>=0)a++;s=G.step(M,s,a,+p.slip,u);path.push(s)}ph=0};
  const evalNow=p=>{E=G.evaluate(M,+p.slip,TM,pi)};
  const reset=()=>{pi=()=>G.random();n=0;gain=0;did=''};
  return{
    controls:[{id:'tool',type:'choice',label:'What a click on the grid does',value:'look',options:[['look','Look at a cell'],['wall','Wall'],['pit','Pit'],['goal','Goal']]},{id:'slip',label:'Chance to slip sideways',min:0,max:.6,step:.1,value:.1,fmt:v=>Math.round(v*100)+'%'},{id:'T',label:'Steps left, T',min:3,max:30,step:1,value:30},
      {id:'go',type:'button',label:'Improve: take argmax Q',go:1,run:()=>{const p=ui.p,b=V0(p)[G.START];did='';pi=G.greedy(E.Q);n++;evalNow(p);gain=V0(p)[G.START]-b;ui.set({})}},{id:'re',type:'button',label:'Back to random moves',run:()=>{reset();ui.set({})}}],
    steps:[
      {text:'The policy (red arrows) moves at random. The height of a tile is $V^\\pi$: the total reward it gets on average from there. Each step costs 0.04. Most tiles are low, because random moves end in a pit.',set:{tool:'look',slip:.1,T:30},run:()=>{M=G.MAP.slice();reset();sel=G.START}},
      {text:'Look at the marked cell. $Q^\\pi$ is the value of one move, if you go on at random after it. $V^\\pi$ is the average of the four. Right, into the goal, scores best here. Click other cells and compare.',set:{tool:'look',slip:.1,T:30},run:()=>{M=G.MAP.slice();reset();sel=4}},
      {text:'Idea 1: in every cell, take the move with the highest Q. Press <b>Improve</b>. The value of the start jumps from −1.32 to 0.63, although the Q-values came from a policy that moves at random.',set:{tool:'look',slip:.1,T:30},run:()=>{M=G.MAP.slice();reset();sel=G.START}},
      {text:'Now a slippery floor (40%), from random moves again. One improvement gives 0.21, and that is not the best yet. Press <b>Improve</b> until the value stops. It never goes down, whatever policy you start from.',set:{tool:'look',slip:.4,T:30},run:()=>{M=G.MAP.slice();reset();sel=G.START}},
      {text:'Your turn. Choose <b>Wall</b> and put one wall where it hurts the start most, even after improving again. Then remove it and set T = 5. Now the start is worth −0.20 at best. Why?',set:{tool:'wall',slip:.1,T:30},run:()=>{M=G.MAP.slice();reset();sel=G.START;pi=null}}],
    update(p){if(p.tool!==tool){tool=p.tool;did=''}if(!pi){pi=()=>G.random();for(let k=0;k<3;k++)pi=G.greedy(G.evaluate(M,.1,TM,pi).Q);n=3;gain=0}evalNow(p);const v=V0(p),t0=at(0,p);V.set({M,V:v,pi:s=>pi(t0,s),chosen:sel});roll(p);const q=V.xyz(G.START);ls.pos.set(q[0]-.5,q[1],q[2]+.1)},
    frame(dt,t,p){ph+=dt*2.6;const L=path.length;if(ph>L+2)roll(p);const k=Math.min(L-1,Math.floor(ph)),f=Math.min(1,ph-Math.floor(ph)),a=V.xyz(path[k]),b=V.xyz(path[Math.min(L-1,k+1)]),e=k<L-1?f*f*(3-2*f):0;me.position.set(a[0]+(b[0]-a[0])*e,Math.max(a[1],a[1]+(b[1]-a[1])*e)+.09+.1*Math.sin(Math.PI*e),a[2]+(b[2]-a[2])*e)},
    live(p){const v=V0(p),q=E.Q[TM-p.T].subarray(sel*4,sel*4+4),w=pi(at(0,p),sel),f=x=>x.toFixed(2).replace(/^-0\.00$/,'0.00'),b=[0,1,2,3].reduce((m,a)=>q[a]>q[m]?a:m,0);
      return{big:[[f(v[G.START]),'V of the start = the RL objective',v[G.START]<0],[Math.round(100*G.success(M,+p.slip,+p.T,(t,s)=>pi(at(t,p),s)))+'%','reach the goal'],[n,n===1?'improvement so far':'improvements so far'],[(gain>=0?'+':'')+f(Math.abs(gain)<.005?0:gain),'gained by the last one']],
        tex:String.raw`V^\pi=\sum_a\pi(a|s)\,Q^\pi(s,a)=${+Math.max(...w).toFixed(2)}\,\big(${[0,1,2,3].filter(a=>w[a]>.001).map((a,i)=>String.raw`${i&&q[a]>=-.004?'+':''}\underset{${G.TEX[a]}}{${f(q[a])}}`).join('\\;')}\big)=${f(v[sel])}`,
        note:did||`Marked cell: ${G.NAMES.map((m,a)=>`${m} ${f(q[a])}`).join(', ')}. Best move: ${G.NAMES[b]}.`}}}}
values.view={eye:[.6,4.4,3.7],look:[0,.12,.1]};
