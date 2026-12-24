// Clip 4: bias against variance, measured. Each dot is one gradient estimate from a batch of runs.
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';import {cloud,wide} from './l6-pick.js';
import {NS,LS,H as LEN,exact,rollouts,stats,dots} from './l6-gae.sim.js';
const X=i=>(i-4)*.46,SC=1.5,Y=v=>.95+SC*Math.max(-.62,Math.min(.75,v)),K=70;
export default function gae(st,ui){
  wide(st);
  const D=cloud(st,9*K,{r:.022}),R=rollouts(6000,rng(12)),plate=st.mesh(new THREE.BoxGeometry(.44,2.1,.01),0xffffff,[0,.98,-.12],{transparent:true,opacity:.6});plate.castShadow=plate.receiveShadow=false;
  st.line([[X(0)-.35,Y(exact.grad),.05],[X(8)+.35,Y(exact.grad),.05]],{width:4,color:C.yellow});st.line([[X(0)-.35,Y(0),0],[X(8)+.35,Y(0),0]],{width:1.5,color:C.ink,opacity:.5});
  st.label('true gradient',[X(8)+.72,Y(exact.grad),.05]);st.label('0',[X(0)-.45,Y(0),0]);
  const M=X=>st.mesh(new THREE.BoxGeometry(.34,.022,.05),C.red,[X,1,.06]),means=NS.map((_,i)=>M(X(i))),lab=NS.map((_,i)=>st.label('',[X(i),-.12,.05]));
  let S=[],best=0;
  return{
    controls:[{id:'m',type:'choice',label:'How to mix real rewards and the critic',value:'n',options:[['n','n-step returns'],['l','GAE, mix with λ']]},{id:'i',label:'Column to look at',min:0,max:8,step:1,value:0,fmt:v=>ui.p.m==='l'?'λ = '+LS[v]:+v===8?'all '+LEN+' steps':'n = '+NS[v]},{id:'c',label:'Critic error',min:0,max:100,step:10,value:0,fmt:v=>+v===0?'perfect':+v===100?'untrained':v+'%'},{id:'b',label:'Runs per batch',min:2,max:128,step:2,value:32}],
    steps:[
      {text:'Each yellow dot is one policy gradient estimate from a batch of 32 runs. The yellow line is the true gradient, the red dash the average of the dots. The columns differ in $n$, the number of real rewards used before the critic takes over. With a perfect critic $n=1$ wins.',set:{m:'n',i:0,c:0,b:32}},
      {text:'Real critics are half trained. Now the dots of $n=1$ are still tight, but around the wrong value. That is bias, and more runs will not remove it.',set:{m:'n',i:0,c:50,b:32}},
      {text:'The other end uses all real rewards. The average is right for any critic, but 100 steps of noise are added up, so a single batch can be far off. That is variance.',set:{m:'n',i:8,c:50,b:32}},
      {text:'In between is best. After 8 real rewards most of the effect of the choice has been seen, and a critic error at step 8 is discounted and washed out. The chart shows the total error with its lowest point in the middle.',set:{m:'n',i:4,c:50,b:32}},
      {text:'GAE does not pick one $n$. It averages all of them with weights that shrink by $\\lambda$. Moving $\\lambda$ from 0 to 1 gives the same trade, and $\\lambda\\approx0.9$ matches the best $n$ here.',set:{m:'l',i:5,c:50,b:32}},
      {text:'Your turn. You get a robot and can only afford 4 runs per batch. Which column has the lowest total error now? Then try 128 runs, and then a better critic.',set:{m:'n',i:4,c:50,b:4}}],
    update(p){const c=p.c/100,B=+p.b,A=p.m==='n'?R.n:R.l,P=[],col=[],u=rng(3);S=A.map(a=>stats(a,c,B));best=S.reduce((b,s,i)=>s.rms<S[b].rms?i:b,0);
      A.forEach((a,i)=>{dots(a,c,B,K).forEach(v=>{P.push([X(i)+(u()-.5)*.3,Y(v),.03]);col.push(i===+p.i?0xf2c500:0xcfc58a)});means[i].position.y=Y(S[i].mean);lab[i].text(p.m==='l'?(''+LS[i]).replace('0.','.'):i===8?'all':''+NS[i])});D.put(P,col);plate.position.x=X(+p.i)},
    live(p){const s=S[+p.i],l=p.m==='l',n=NS[+p.i],f=v=>v.toFixed(3);return{big:[[f(Math.abs(s.bias)),'bias: how far the average is off',Math.abs(s.bias)>.05],[f(s.sd),'spread between batches',s.sd>.1],[f(s.rms),'total error (both together)'],[l?'λ = '+LS[best]:best===8?'all':'n = '+NS[best],'lowest total error']],
      tex:l?String.raw`\hat A^{\text{GAE}}_t=\sum_{t'\ge t}(\gamma\lambda)^{t'-t}\,\delta_{t'}\qquad\gamma\lambda=0.95\cdot${LS[+p.i]}=${(.95*LS[+p.i]).toFixed(2)}\qquad${Math.abs(s.bias).toFixed(3)}^2+${f(s.sd)}^2=${f(s.rms)}^2`
        :String.raw`\hat A_n=\sum_{t'=t}^{t+n-1}\gamma^{t'-t}r_{t'}+${(.95**n).toFixed(2)}\,\hat V(s_{t+n})-\hat V(s_t)\qquad${Math.abs(s.bias).toFixed(3)}^2+${f(s.sd)}^2=${f(s.rms)}^2`}},
    plotLabel:'Bias, spread and total error for each column',
    plot(svg,p){const q=k=>S.map((s,i)=>[i+1,Math.abs(s[k])]);chart(svg,{x:[1,9],y:[0,Math.max(.2,...S.map(s=>s.rms))*1.05],xl:p.m==='n'?'columns: more real rewards to the right':'columns: larger λ to the right',yl:'error of one gradient estimate',mark:+p.i+1,series:[{pts:q('rms'),color:'currentColor',label:'total',dots:1},{pts:q('bias'),color:'var(--red)',label:'bias'},{pts:q('sd'),color:'light-dark(#8a7400,#e0bf2e)',label:'spread'}]})}}}
gae.view={eye:[0,1.25,4.3],look:[.12,.93,0]};
