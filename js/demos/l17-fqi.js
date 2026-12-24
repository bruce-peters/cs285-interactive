// Clip 2: Q-iteration with a coarse table and few samples. Each round makes a new error, and the discount decides how long it lives.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';
import {M,S,A,BOX,P,model,star,iterate} from './l17-grid.sim.js';
const K=60,SZ=.42,HS=.105,SAMP={inf:Infinity,300:300,10:10},f2=v=>v.toFixed(v<.0095?3:2);
export default function fqi(st,ui){
  st.table(3.4,3);const T=tiles(st,{nx:M,nz:M,size:SZ,gap:.025}),posts=st.group(),frames=st.group(),ring=st.mesh(new THREE.TorusGeometry(.14,.025,10,36),C.yellow,[0,0,0]);ring.rotation.x=Math.PI/2;st.label('black frame: the right value',[-.95,.62,-1.6]);st.label('yellow ring: the box, pays 1',[.95,.62,-1.6]);
  let R=[],Q,seed=0,memo={};const top=(q,s)=>Math.max(...q[s]);
  const samples=(n,s)=>n==='inf'?P:memo[n+'/'+s]??=model(rng(11+s),SAMP[n]);
  return{
    controls:[{id:'b',type:'choice',label:'One number per',value:'1',options:[['1','Cell'],['2','2 × 2 cells'],['3','3 × 3 cells']]},{id:'n',type:'choice',label:'Samples per cell and move',value:'inf',options:[['inf','Endless samples'],['300','300 samples'],['10','10 samples']]},{id:'k',label:'Rounds k',min:0,max:K,step:1,value:0},{id:'g',label:'Discount γ',min:.5,max:.95,step:.01,value:.9,fmt:v=>(+v).toFixed(2)},{id:'nw',type:'button',label:'New samples',run:()=>{seed=(seed+1)%6;ui.set({})}}],
    steps:[
      {text:'Fitted Q-iteration on the 6 by 6 tray with the box. Tiles: the learned value of the best move, $\\max_a\\hat Q_k$. Black frames: the right values. Start with a full table and endless samples. After 5 rounds the cells near the box are filled in. Redder tiles are further off.',set:{b:'1',n:'inf',k:5,g:.9},run:()=>seed=0},
      {text:'After 40 rounds the largest error is down to about 0.02, and it goes on to 0. Each round multiplies the largest error by at most $\\gamma=0.9$, and nothing adds a new one.',set:{b:'1',n:'inf',k:40,g:.9},run:()=>seed=0},
      {text:'Now each target is an average over 10 samples. That adds a new error of about 0.17 in every round. Old errors fade and new ones arrive, so the total settles at 0.47 and does not go to 0. The bound adds up the worst case and says 1.7.',set:{b:'1',n:'10',k:60,g:.9},run:()=>seed=0},
      {text:'Endless samples again, but a coarse Q-function: one number for each 2 by 2 block. The cell with the box has to share its number with cells that pay nothing. No amount of data fixes that.',set:{b:'2',n:'inf',k:60,g:.9},run:()=>seed=0},
      {text:'With $\\gamma=0.95$, the factor $1/(1-\\gamma)$ goes from 10 to 20. The bound nearly doubles. So does the measured error here, and it stays far below the bound.',set:{b:'2',n:'inf',k:60,g:.95},run:()=>seed=0},
      {text:'Your turn. At $\\gamma=0.9$ and 60 rounds, get the largest error below 0.1 with a <b>finite</b> number of samples. First change only the samples. Then see what else has to change.',set:{b:'2',n:'10',k:60,g:.9},run:()=>seed=0}],
    update(p){const g=+p.g,b=+p.b,Tm=samples(p.n,seed),key=[g,b,p.n,seed].join();Q=memo['q'+g]??=star(g);R=memo['r'+key]??=iterate(Tm,b,g,K,Q);const q=R[+p.k].Q;posts.wipe();frames.wipe();
      const hs=HS*Math.min(1,8.2/top(Q,BOX));T.all.forEach((t,s)=>{const v=top(q,s),w=top(Q,s),h=.03+v*hs*2.2,y=.03+w*hs*2.2,r=SZ/2-.003;t.set({h,color:ramp(Math.min(1,Math.abs(v-w)/1.2),C.red),text:v.toFixed(1)});st.line([[t.x-r,y,t.z-r],[t.x+r,y,t.z-r],[t.x+r,y,t.z+r],[t.x-r,y,t.z+r],[t.x-r,y,t.z-r]],{width:1.8,parent:posts})});
      if(b>1){const L=M*SZ/2;for(let i=0;i<=M/b;i++){const x=-L+i*b*SZ;st.line([[x,.012,-L],[x,.012,L]],{width:4,color:C.yellow,parent:frames});st.line([[-L,.012,x],[L,.012,x]],{width:4,color:C.yellow,parent:frames})}}
      const c=T.all[BOX];ring.position.set(c.x,Math.max(c.h,.03+top(Q,BOX)*hs*2.2)+.05,c.z)},
    live(p){const k=+p.k,g=+p.g,r=R[k],E=Math.max(0,...R.slice(1,k+1).map(x=>x.eps)),lim=E/(1-g);return{big:[[f2(r.err),'largest error of Q now'],[k?f2(r.eps):'…','new error added in this round'],[f2(r.bound),'bound on the error now'],[k?f2(lim):'…','bound for k → ∞: max ε / (1 − γ)']],
      tex:k?String.raw`\|\hat Q_{${k}}-Q^*\|_\infty=${f2(r.err)}\;\le\;\underbrace{${f2(r.eps)}}_{\varepsilon_{${k-1}}}+${g.toFixed(2)}\cdot\underbrace{${f2(R[k-1].bound)}}_{\text{bound before}}=${f2(r.bound)}`:String.raw`\|\hat Q_0-Q^*\|_\infty=${f2(r.err)}`,
      note:g===.9&&k===K&&p.n!=='inf'&&r.err<.1?`Solved: ${r.err.toFixed(2)}. It takes the full table and enough samples. With blocks, more data stops helping at about 0.6.`:p.b!=='1'&&k===K&&p.n==='300'&&g===.9?`More samples help only a bit: the blocks alone cost about ${f2(iterate(P,+p.b,g,K,Q)[K].err)}.`:''}},
    plotLabel:'Largest error of Q against rounds, and the bound',
    plot(svg,p){const y=Math.max(1,...R.map(r=>Math.max(r.err,r.bound)))*1.04;chart(svg,{x:[0,K],y:[0,y],xl:'rounds k',yl:'largest error',mark:+p.k,series:[{pts:R.map((r,i)=>[i,r.bound]),color:'currentColor',label:'bound',dash:1},{pts:R.map((r,i)=>[i,r.err]),color:'var(--red)',label:'measured'}]})}}}
fqi.view={eye:[.35,3.1,3.3],look:[0,.18,.08]};
