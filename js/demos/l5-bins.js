// Clip 5: train a softmax policy over five bins with the pseudo-loss. Twelve training runs at once, one of them on the arm.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {ball} from '../kit.js';
import {WORKS,BEST,ITERS,train,settled} from './l5-bins.sim.js';
const RUNS=12,X=i=>-1.5+.75*i,BZ=-.42,FZ=.02,LEN=.68,rate=v=>10**+v,say=v=>rate(v)<10?rate(v).toPrecision(2):rate(v).toFixed(0);
export default function bins(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.016;
  const wall=(w,h,d,x,y,z)=>st.mesh(new THREE.BoxGeometry(w,h,d),0x8d9396,[x,y,z]),item=(c,x,y,z)=>st.mesh(new THREE.BoxGeometry(.13,.13,.13),c,[x,y,z]);
  WORKS.forEach((_,i)=>{const x=X(i);wall(.62,.16,.03,x,.08,BZ-.27);wall(.62,.16,.03,x,.08,BZ+.27);wall(.03,.16,.54,x-.3,.08,BZ);wall(.03,.16,.54,x+.3,.08,BZ);item(0x4f6472,x-.17,.066,BZ+.12);item(0x6d8290,x+.16,.066,BZ-.13)});
  const held=item(0x4f6472,0,.066,0),bar=(c,dx)=>WORKS.map((_,i)=>{const m=st.mesh(new THREE.BoxGeometry(.2,.05,1),c,[X(i)+dx,.026,0]);m.set=v=>{const L=Math.max(.01,v*LEN);m.scale.z=L;m.position.z=FZ+L/2};return m});
  const red=bar(C.red,-.12),yel=bar(C.yellow,.12);WORKS.forEach((w,i)=>{yel[i].set(w);st.label((i?'':'works ')+Math.round(w*100)+'%',[X(i)+.12,.05,FZ+w*LEN+.1])});
  const lp=st.label('',[0,0,0]),balls=Array.from({length:RUNS},()=>ball(st,[0,.06,1.3],{r:.055}));
  let R=[],it=ITERS,show=0,pick=null,u=rng(7),n=0;
  const at=()=>Math.min(ITERS,Math.floor(it));
  function choose(){const p=R[show][at()].p;let r=u(),a=0;while(a<4&&(r-=p[a])>0)a++;pick={a,ok:u()<WORKS[a],down:false};const x=X(a);return[[x,.75,BZ],[x,.09,BZ],[x,.75,BZ],[x,.75,BZ],[x,.09,BZ],[x,.75,BZ]]}
  let hold=false;const start=(iter,stay=false)=>{it=iter;hold=stay};
  return{
    controls:[{id:'q',type:'choice',label:'What multiplies log π in the loss',value:'raw',options:[['raw','Weights: raw reward'],['norm','Weights: normalised']]},{id:'N',label:'Picks per batch, N',min:4,max:60,step:1,value:30},{id:'lr',label:'Learning rate',min:-1,max:1.3,step:.05,value:.3,fmt:say},
      {id:'go',type:'button',go:1,label:'Train again from zero',run:()=>start(0)}],
    steps:[
      {text:'Five bins. Yellow is how often a pick from that bin works, which the arm does not know. Red is how often the policy picks there: 20% each at the start. It makes 30 picks and builds the loss below from them. Autodiff then turns that one number into a policy gradient.',set:{q:'raw',N:30,lr:.3},run:()=>start(0,true)},
      {text:'Now 80 rounds of: 30 fresh picks, build the loss, one gradient step. The arm shows one training run. The 12 balls are 12 separate runs with different luck. Each stands at the bin it picks most. All 12 end at the 85% bin.',set:{q:'raw',N:30,lr:.3},run:()=>start(0)},
      {text:'Only 4 picks per batch and a learning rate of 10. Some runs lock onto a worse bin, and stop trying the others. Look at the black loss curve of the run on the arm. It goes to zero just as nicely as before. A low pseudo-loss does <b>not</b> mean a good policy.',set:{q:'raw',N:4,lr:1},run:()=>start(0)},
      {text:'Be careful instead: 30 picks and a rate of 0.32. Nothing goes wrong, but after 80 rounds no run has made up its mind. The noisy loss curve gives you no hint that the rate is too small.',set:{q:'raw',N:30,lr:-.5},run:()=>start(0)},
      {text:'Same 30 picks, same rate. The weights are now the reward minus the batch average, divided by the batch spread. The updates have a sensible size and less noise, and all 12 runs settle on the best bin.',set:{q:'norm',N:30,lr:-.5},run:()=>start(0)},
      {text:'Your turn. You can only afford 4 picks per batch. Find weights and a learning rate that bring all 12 runs to the 85% bin.',set:{q:'raw',N:4,lr:1},run:()=>start(ITERS)}],
    update(p,ch){if(ch&&!('q'in ch&&'N'in ch))hold=false;R=Array.from({length:RUNS},(_,s)=>train(+p.N,rate(p.lr),p.q==='norm',rng(1+s*31)));const bad=R.findIndex(r=>{const k=settled(r);return k>=0&&k!==BEST});show=Math.max(0,bad);n++;arm.play(choose(),{pause:.25,next:choose})},
    frame(dt,t,p){if(!hold&&it<ITERS){const b=at();it=Math.min(ITERS,it+dt*18);if(at()!==b)ui.refresh()}
      const q=R[show][at()].p;q.forEach((v,i)=>red[i].set(v));const m=q.indexOf(Math.max(...q));lp.text(`picks here ${Math.round(100*q[m])}%`);lp.pos.set(X(m)-.05,.05,FZ+Math.max(q[m],WORKS[m])*LEN+(q[m]<WORKS[m]+.3?.31:.1)); // in front of the yellow bar's own label
      const c=[0,0,0,0,0];R.forEach((r,i)=>{const w=r[at()].p,k=at()?w.indexOf(Math.max(...w)):-1,j=k<0?i:c[k]++,g=k<0?[-.77+.14*i,1.34]:[X(k)-.29+.115*(j%6),1.2+.125*Math.floor(j/6)],s=1-Math.exp(-dt*8);balls[i].position.x+=(g[0]-balls[i].position.x)*s;balls[i].position.z+=(g[1]-balls[i].position.z)*s});
      const y0=arm.pos.y;arm.drive(dt);const j=arm.job,k=j?j.i-(j.way.length-j.pts.length):0;held.visible=true;const x=X(pick.a);if(pick.ok&&k>=2&&k<=4)held.position.set(arm.pos.x,arm.pos.y-.02,arm.pos.z);else held.position.set(x,.066,BZ)},
    live(p){const i=at(),r=R[show][i],k=R.map(settled),good=k.filter(v=>v===BEST).length,wrong=k.filter(v=>v>=0&&v!==BEST).length,done=i>=ITERS,f=v=>(v<-.0005?'−':'')+Math.abs(v).toFixed(2),j=Math.max(0,r.B.findIndex(v=>v[1])),b=r.B[j];
      return{big:[[Math.round(100*r.J)+'%','success rate of the run on the arm',done&&r.J<.8],[f(r.L),'its pseudo-loss on this batch'],[i,'rounds of training'],done?[`${good} of 12`,`runs settled on the best bin${wrong?`, ${wrong} on a worse one`:''}`,good<12]:['…','runs settled on the best bin']],
        tex:String.raw`\begin{aligned}&\text{loss}=-\tfrac1{${p.N}}\textstyle\sum_{i}q_i\,\log\pi_\theta(a_i)\qquad\text{one pick: bin }${b[0]+1},\;r=${b[1]}\\&\text{its term: }-q\,\log\pi_\theta(a)=-(${r.q[j].toFixed(2)})\cdot(${Math.log(Math.max(1e-12,r.p[b[0]])).toFixed(2)})=${(-r.q[j]*Math.log(Math.max(1e-12,r.p[b[0]]))+0).toFixed(2)}\end{aligned}`,
        note:done&&good===12&&+p.N===4?`Solved with a learning rate of ${say(p.lr)}. Four picks are enough when the steps are not too greedy and the weights are normalised.`:''}},
    plotLabel:'Success rate of 12 training runs, and the pseudo-loss of the run on the arm',
    plot(svg,p){const L=R[show].map((r,i)=>[i,r.L]),lo=Math.min(0,...L.map(v=>v[1])),hi=Math.max(1,...L.map(v=>v[1]));chart(svg,{x:[0,ITERS],y:[Math.floor(lo*2)/2,Math.ceil(hi*2)/2],xl:'rounds of training',yl:'success rate, and loss',mark:at(),series:[{pts:[...R.flatMap((r,i)=>{const a=r.map((v,j)=>[j,v.J]);return i===show?[]:[...a,...a.slice().reverse()]}),...R[show].map((v,j)=>[j,v.J])],color:'var(--red)',label:'success'},{pts:L,color:'currentColor',label:'loss',dash:1}]})}}}
bins.view={eye:[.2,4.5,4.35],look:[0,.1,0]};
