// Clip 1: test a gripper n times and write down the success rate. How far off can that number be, and what does Hoeffding promise?
import {THREE,C,rng,chart} from '../stage.js';import {bars,ball} from '../kit.js';
import {pmf,miss,hoeffding,needed,measure} from './l17-luck.sim.js';
const NB=40,X=v=>-2+4*v,pc=v=>(v*100).toFixed(v<.0995&&v>0?1:0)+'%',f2=v=>(+v).toFixed(2);
export default function luck(st,ui){
  st.mesh(new THREE.BoxGeometry(4.4,.06,1.8),C.table,[0,-.03,.3]).castShadow=false;const B=bars(st,{n:NB,x:[-2,2],z:-.15,width:.86,depth:.3,height:1.55,color:C.ink}),g=st.group(),balls=st.group();
  for(let i=0;i<=10;i++)st.line([[X(i/10),.003,.08],[X(i/10),.003,.16]],{width:2});st.label('0%',[X(0),0,.3]);st.label('100%',[X(1),0,.3]);st.label('measured success rate',[-1.05,0,.3]);const lt=st.label('true rate',[0,0,0]),lb=st.label('',[0,0,0]);
  let u=rng(5),seen=[],H=[],key='';
  return{
    controls:[{id:'n',label:'Tries per test, n',min:10,max:1000,step:10,value:20},{id:'e',label:'Allowed error ε',min:.02,max:.2,step:.01,value:.1,fmt:f2},{id:'p',label:'True success rate',min:.05,max:.95,step:.05,value:.7,fmt:pc},{id:'go',type:'button',go:1,label:'Run 20 tests',run:()=>{for(let i=0;i<20;i++)seen.push(measure(u,+ui.p.n,+ui.p.p));seen=seen.slice(-60);draw()}}],
    steps:[
      {text:'A gripper picks well 70% of the time (yellow). You do not know that. You test it with 20 picks and write down the success rate. The bars show how often each result comes out, over all the tests you could have run. Press "Run 20 tests" to get a few.',set:{n:20,e:.1,p:.7},run:()=>{u=rng(5);seen=[]}},
      {text:'You want to be less than $\\varepsilon=0.1$ away from the truth. The red bars are the tests that miss. That is 47% of all tests: with 20 picks, it is almost a coin flip whether your number is any good.',set:{n:20,e:.1,p:.7},run:()=>{u=rng(5);seen=Array.from({length:40},()=>measure(u,20,.7))}},
      {text:'With 100 picks the bars pull together, and only 4% of the tests miss. Hoeffding\'s inequality says "at most 27%". It is true, and seven times too careful. It also has to hold for other kinds of numbers between 0 and 1.',set:{n:100,e:.1,p:.7},run:()=>{u=rng(5);seen=Array.from({length:40},()=>measure(u,100,.7))}},
      {text:'Half the error, $\\varepsilon=0.05$, with the same 100 picks: 33% miss, and the bound says 121%, which is no information. You need four times as many picks for half the error.',set:{n:100,e:.05,p:.7},run:()=>seen=[]},
      {text:'A gripper with a true rate of 95% has less luck in it, and misses almost never. The bound stays at 27%, because it does not know the rate. The worst case is 50%.',set:{n:100,e:.1,p:.95},run:()=>seen=[]},
      {text:'Your turn. The true rate is 50% and you want $\\varepsilon=0.05$. Find the smallest $n$ for which at most 5% of the tests miss. How many picks would the bound have asked for?',set:{n:100,e:.05,p:.5},run:()=>seen=[]}],
    update(p,ch={}){if(!('p'in ch&&'n'in ch)&&('n'in ch||'p'in ch))seen=[];const n=+p.n,e=+p.e,q=+p.p;H=Array(NB).fill(0);const out=Array(NB).fill(0);for(let k=0;k<=n;k++){const w=pmf(n,k,q),i=Math.min(NB-1,Math.floor(k/n*NB+1e-9));H[i]+=w;if(Math.abs(k/n-q)>=e-1e-12)out[i]+=w}const m=Math.max(...H);B.set(H.map(h=>h/m),H.map((h,i)=>(h>1e-9?out[i]>h/2:Math.abs((i+.5)/NB-q)>=e)?C.red:C.ink));
      g.wipe();const t=(x,c,w,z=.94)=>st.line([[X(x),.01,-.4],[X(x),.01,z]],{color:c,width:w,parent:g});t(q,C.yellow,7,.98);for(const s of[-1,1])if(q+s*e>=0&&q+s*e<=1)t(q+s*e,C.red,3);lt.pos.set(X(q),.02,1.08);lb.text(`± ${f2(e)}`);lb.pos.set(X(Math.min(1,q+e))+.16,.02,.92);draw()},
    live(p){const n=+p.n,e=+p.e,q=+p.p,m=miss(n,e,q),h=hoeffding(n,e),N=needed(e,.05),bad=seen.filter(x=>Math.abs(x-q)>=e-1e-12).length;return{big:[[m<.0005?'< 0.1%':pc(m),'of all tests are off by ε or more',m>.05],[h<.0005?'< 0.1%':pc(h),'at most, says the bound',h>=1],[N,'picks the bound asks for, for a 5% risk'],[seen.length?`${bad} of ${seen.length}`:'…','of your tests missed']],
      tex:String.raw`P\big(|\bar X-\mu|\ge\varepsilon\big)\le2e^{-2n\varepsilon^2}=2e^{-2\cdot${n}\cdot${f2(e)}^2}=${h.toFixed(3)}`,
      note:q===.5&&e===.05&&m<=.05&&n<=460?`Solved: ${n} picks are enough here. The bound asks for ${N}, almost twice as many.`:''}},
    plotLabel:'Share of tests that miss, against the number of tries, and the bound',
    plot(svg,p){const e=+p.e,q=+p.p,k=e+'/'+q;if(key!==k){key=k;this.c=Array.from({length:51},(_,i)=>{const n=Math.max(10,i*20);return[n,miss(n,e,q)]})}chart(svg,{x:[0,1000],y:[0,1],xl:'tries per test, n',yl:'share that misses',mark:+p.n,series:[{pts:this.c.map(([n])=>[n,Math.min(1,hoeffding(n,e))]),color:'currentColor',label:'bound',dash:1},{pts:this.c,color:'var(--red)',label:'real share'}]})}};
  function draw(){balls.wipe();const c={};const p=ui.p;seen.forEach(x=>{const k=Math.round(x*50),i=c[k]=(c[k]??-1)+1,m=new THREE.Mesh(new THREE.SphereGeometry(.036,14,10),new THREE.MeshStandardMaterial({color:Math.abs(x-p.p)>=p.e-1e-12?C.red:C.grey,roughness:.6}));m.position.set(X(x),.036+(i%4)*.07,.5+Math.floor(i/4)*.08);balls.add(m)})}}
luck.view={eye:[.2,2.2,4.1],look:[0,.5,.1]};
