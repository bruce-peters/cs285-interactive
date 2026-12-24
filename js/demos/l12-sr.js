// Lecture 12, clip 4, first half. The successor representation: which tiles will this policy visit from here, and how much does each count?
import {THREE,C,Arm,chart,rng} from '../stage.js';import {tiles,ramp} from '../kit.js';import {pick,cloud} from './l6-pick.js';import {follow} from './l11-view.js';
import {NX,NZ,NS,TRAY,successor,stop} from './l12-sr.sim.js';
const SZ=.43;
export default function sr(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;const T=tiles(st,{nx:NX,nz:NZ,size:SZ}),dots=cloud(st,3000,{r:.017,color:0x161616});
  const frame=(c,w)=>{const g=st.group();for(const[x,z,a,b]of[[0,-1,1,0],[0,1,1,0],[-1,0,0,1],[1,0,0,1]]){const m=new THREE.Mesh(new THREE.BoxGeometry(a?SZ:w,.02,b?SZ:w),new THREE.MeshStandardMaterial({color:c,roughness:.6}));m.position.set(x*(SZ-w)/2,0,z*(SZ-w)/2);g.add(m)}return g},from=frame(C.ink,.045),prize=frame(C.yellow,.075);
  const here=st.label('from here',[0,0,0]),pays=st.label('reward 1 here',[0,0,0]);
  let cur=null,M=null,mu=null,key='',hits=null,N=0,trace=[],u=rng(1),walk=[],goal=[0,.8,0],i=0,hold=0,top=.3;
  const clear=()=>{hits=Array(NS).fill(0);N=0;trace=[];dots.put([])};
  const cols=new Map(),get=(p,g)=>{const k=p+g;if(!cols.has(k))cols.set(k,successor(p,g));return cols.get(k)};
  function place(){const P=[];hits.forEach((n,s)=>{const t=T.all[s],q=rng(s+1);for(let k=0;k<n;k++)P.push([t.x+(q()-.5)*SZ*.78,t.h+.015,t.z+(q()-.5)*SZ*.78])});dots.put(P)}
  function draw(){const k=[cur.pol,cur.g,cur.s].join();if(k!==key){key=k;M=get(cur.pol,cur.g);mu=M[cur.s];clear();walk=[]}
    top=.05+1.5*Math.max(...mu);T.all.forEach((t,s)=>t.set({color:ramp(Math.min(1,mu[s]*3.2),C.red),h:.04+1.5*mu[s],text:mu[s]>=.005?Math.round(mu[s]*100)+'%':'\u200b'}));
    const a=T.all[cur.s],b=T.all[cur.r];from.position.set(a.x,a.h+.012,a.z);prize.position.set(b.x,b.h+.014,b.z);here.pos.set(a.x+(cur.s%NX<4?-.1:.1),a.h+.02,a.z+.38);pays.pos.set(b.x,b.h+.02,b.z-.36);place()}
  const shoot=n=>{for(let k=0;k<n&&N<3000;k++){hits[stop(cur.pol,cur.s,cur.g,u)]++;N++;if(N%20===0)trace.push([N,hits[cur.r]/N])}place()};
  pick(st,T.all.map(t=>t.m),s=>ui.set({s}));
  return{
    controls:[{id:'pol',type:'choice',label:'Policy',value:'tray',options:[['tray','Go to the tray'],['patrol','Patrol'],['random','Random moves']]},{id:'g',label:'Discount γ',min:.5,max:.98,step:.01,value:.9,fmt:v=>(+v).toFixed(2)},{id:'s',label:'Start tile (or click one)',min:0,max:NS-1,step:1,value:32,fmt:v=>v+1},{id:'r',label:'Tile with the reward',min:0,max:NS-1,step:1,value:TRAY,fmt:v=>v+1},
      {id:'go',type:'button',go:1,label:'Run 200 times',disabled:()=>N>=3000,run:()=>shoot(200)}],
    steps:[
      {text:'The arm starts on the framed tile and follows a fixed policy to the yellow tile, one tile per step. The red columns answer one question: <b>where will it be in the future?</b> A column is the discounted share of the future on that tile. All columns together make 100%.',set:{pol:'tray',g:.9,s:32,r:TRAY},run:()=>key=''},
      {text:'Another way to read them: on every tile, the first one included, the arm quits with chance $1-\\gamma$, here 10%. A column is the chance that it quits on that tile. Press <b>Run 200 times</b>. Every black dot is one stop, and the measured share in the chart approaches the column.',set:{pol:'tray',g:.9,s:32,r:TRAY},run:()=>key=''},
      {text:'Now add a reward of 1 per step on one tile. The value of the start tile is the column there, divided by $1-\\gamma$. Move the reward with the slider. $V$ changes at once. No new run and no learning is needed, because the columns do not depend on the reward.',set:{pol:'tray',g:.9,s:32,r:35},run:()=>key=''},
      {text:'They do depend on the policy. A patrol visits other tiles, so all columns change and must be learned again. A reward on the right side is now visited again and again, once per round.',set:{pol:'patrol',g:.9,s:32,r:22},run:()=>key=''},
      {text:'The discount sets how far ahead the columns reach. With $\\gamma=0.5$ the arm quits after two tiles on average, so nearly everything stands next to the start. Try 0.97 to see the whole patrol.',set:{pol:'patrol',g:.5,s:32,r:22},run:()=>key=''},
      {text:'Your turn. Policy "Go to the tray", $\\gamma=0.9$, reward on the tray. Click tiles and find all that have a value of at least 6.6. How many steps away may they be? Compare with $\\gamma^d/(1-\\gamma)$.',set:{pol:'tray',g:.9,s:32,r:TRAY},run:()=>key=''}],
    update(p,ch){const r=cur?.r;cur={...p};if(r!==p.r&&key)trace=[];draw()},
    frame(dt){hold-=dt;if(!walk.length&&hold<=0){walk=[];stop(cur.pol,cur.s,Math.max(cur.g,.9),u,walk);walk=walk.slice(0,24);i=0}if(i<walk.length){const t=T.all[walk[i]];goal=[t.x,top+.14,t.z];if(follow(arm,goal,dt,i?1.7:4)<.02)i++}else if(walk.length){walk=[];hold=.7}},
    live(p){const v=mu[p.r]/(1-p.g),f=x=>(100*x).toFixed(x<.095?1:0);return{big:[[f(mu[p.r])+'%','of the future on the reward tile'],[v.toFixed(2),'value V of the start tile'],[(1/(1-p.g)).toFixed(p.g>.9?0:1),'tiles visited until it quits, on average'],[N?f(hits[p.r]/N)+'%':'–',N?`of ${N.toLocaleString('en-US')} real runs quit there`:'real runs: none yet']],
      tex:String.raw`V^\pi(s)=\frac{1}{1-\gamma}\sum_i\mu^\pi_i(s)\,r(i)=\frac{1}{${(1-p.g).toFixed(2)}}\cdot ${mu[p.r].toFixed(3)}\cdot 1=${v.toFixed(2)}`}},
    plotLabel:'Measured share of stops on the reward tile against the number of runs, and the computed value',
    plot(svg,p){const m=mu[p.r],hi=Math.max(10,Math.ceil(Math.max(m,...trace.map(t=>t[1]))*13)*10),X=Math.max(200,N);chart(svg,{x:[0,X],y:[0,hi],xl:'runs',yl:'% of runs that quit on the reward tile',series:[{pts:[[0,100*m],[X,100*m]],color:'currentColor',label:'column',dash:1},...(trace.length?[{pts:trace.map(([n,v])=>[n,100*v]),color:'var(--red)',label:'measured'}]:[])]})}}}
sr.view={eye:[0,4.6,4.1],look:[0,.15,-.12]};
