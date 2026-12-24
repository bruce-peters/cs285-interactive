// Clip 1, second demo: fit a critic by Monte Carlo or by bootstrapping, from the same runs.
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';import {cloud} from './l6-pick.js';
import {N,PAY,truth,batch,mcTargets,tdTargets,mc,td,rms,spread} from './l6-eval.sim.js';
const H=.155,X=s=>(s-(N-1)/2)*.29,fx=(v,d=2)=>v.toFixed(d);
export default function evaluate(st,ui){
  const B=bars(st,{n:N,x:[X(0)-.145,X(N-1)+.145],depth:.22,width:.72,height:H,color:C.red}),D=cloud(st,700,{r:.026});
  st.line(Array.from(truth,(v,s)=>[X(s),v*H,.16]),{width:4,color:C.ink});st.mesh(new THREE.BoxGeometry(N*.29+.2,.03,.62),0xe6e6e2,[0,-.016,.1]);
  st.mesh(new THREE.BoxGeometry(.22,.12,.5),C.yellow,[X(N),.04,0]);st.mesh(new THREE.BoxGeometry(.22,.04,.5),C.ink,[X(-1),0,0]);
  st.label('pays 10',[X(N)+.05,-.12,.5]);st.label('pays 0',[X(-1)-.05,-.12,.5]);st.label('true V',[X(N-1)-.1,truth[N-1]*H+.24,.16]);
  let seed=2,sig='',R=[],Vm=[],Vt=[],T=[],V=[],err=[];
  return{
    controls:[{id:'m',type:'choice',label:'How to make targets',value:'mc',options:[['mc','Monte Carlo'],['td','Bootstrapped']]},{id:'again',type:'button',label:'New runs',run(){seed++;ui.set({})}},
      {id:'n',label:'Runs collected N',min:5,max:200,step:5,value:20},{id:'k',label:'Rounds of refitting K',min:0,max:200,step:1,value:1}],
    steps:[
      {text:'A part slides on a rail, one position per step, right a little more often than left. Falling off the right end pays 10, the left end 0. The black line is the true value of each position. We have to guess it from 20 runs.',run(){seed=2},set:{m:'mc',n:20,k:1}},
      {text:'Monte Carlo: every position a run visited gets what that run earned, 0 or 10 (yellow dots). The red bar is the average of its dots. Nothing in between ever shows up as a target, so the average is noisy.',set:{m:'mc',n:20,k:1}},
      {text:'Bootstrapped: the target is one real reward plus the critic’s own guess for the next position. In round 1 the critic still says 0 everywhere, so only the last position learns anything.',set:{m:'td',n:20,k:1}},
      {text:'After 30 rounds the value has crept in from the right, about one position per round at best. The dots of one position now sit close together.',set:{m:'td',n:20,k:30}},
      {text:'200 rounds. Same 20 runs, and the error is well below Monte Carlo. The runs share information: two runs that pass the same position now help each other.',set:{m:'td',n:20,k:200}},
      {text:'Your turn. How many rounds does bootstrapping need before it beats Monte Carlo on these runs? Then press New runs a few times. Does it always win?',set:{m:'td',n:20,k:40}}],
    update(p){const s=seed+':'+p.n;if(s!==sig){sig=s;R=batch(+p.n,rng(seed));Vm=mc(R);err=[];for(let k=0;k<=200;k+=4)err.push([k,rms(td(R,k))])}
      const K=+p.k;Vt=td(R,K);V=p.m==='mc'?Vm:Vt;T=p.m==='mc'?mcTargets(R):K?tdTargets(R,td(R,K-1)):[];B.set(V);
      const u=rng(9),step=Math.max(1,Math.ceil(T.length/650)),P=[];for(let i=0;i<T.length;i+=step)P.push([X(T[i][0])+(u()-.5)*.19,T[i][1]*H+.02+(p.m==='mc'?(T[i][1]?-1:1)*.07*u():0),.2+u()*.16]);D.put(P)},
    live(p){const a=rms(Vm),b=rms(Vt),s=9,mine=T.filter(t=>t[0]===s),n=mine.length,k=+p.k;
      return{big:[[fx(p.m==='mc'?a:b),'average error of the red bars',p.m==='td'&&b>a],[fx(a),'Monte Carlo error on these runs'],[T.length?fx(spread(T,V),1):'none','spread of the targets around the fit']],
        tex:p.m==='mc'?String.raw`y_t=\sum_{t'\ge t}r_{t'}\in\{0,10\}\qquad \hat V(s_{${s+1}})=\text{mean of ${n} targets}=${fx(V[s],1)}\quad(\text{true: }${fx(truth[s],1)})`
          :k?String.raw`y_t=r_t+\hat V(s_{t+1})\qquad \hat V(s_{${s+1}})=\text{mean of ${n} targets}=${fx(V[s],1)}\quad(\text{true: }${fx(truth[s],1)})`:String.raw`\hat V(s)=0\text{ everywhere before the first round}`}},
    plotLabel:'Critic error against rounds of bootstrapped refitting, with the Monte Carlo error as a flat line',
    plot(svg,p){chart(svg,{x:[0,200],y:[0,7],xl:'rounds K',yl:'error of the critic',mark:p.m==='td'?+p.k:undefined,series:[{pts:err,color:'var(--red)',label:'bootstrapped'},{pts:[[0,rms(Vm)],[200,rms(Vm)]],color:'currentColor',label:'Monte Carlo',dash:1}]})}}}
evaluate.view={eye:[0,2,4.35],look:[0,.72,0]};
