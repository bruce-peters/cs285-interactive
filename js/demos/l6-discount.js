// Clip 2, second demo: the two places to put the discount in the policy gradient.
import {THREE,C,rng} from '../stage.js';import {bars,ball} from '../kit.js';
import {T,weight,train,alive} from './l6-discount.sim.js';
export default function discount(st,ui){
  const W=[-2,2],Y=bars(st,{n:T,x:W,z:-.95,depth:.3,width:.72,height:1.15,color:C.yellow}),R=bars(st,{n:T,x:W,z:.75,depth:.3,width:.72,height:.6,color:C.red}),g=st.group(),pin=ball(st,[0,0,0],{color:C.ink,r:.055});
  st.label('how much each later reward counts',[0,1.5,-.95]);st.label('chance of the right grip at each step, after training',[0,0,1.12]);const la=st.label('robots still running',[1.4,1,-.76]);
  st.line([[-2,.3,.91],[2,.3,.91]],{color:C.ink,width:1.5,opacity:.6});st.label('50%',[2.17,.3,.91]);
  let A=[],S=[],sig='';
  return{
    controls:[{id:'o',type:'choice',label:'Where to put the discount',value:'one',options:[['one','Option 1: count from now'],['two','Option 2: count from step 1']]},{id:'t',label:'Decision at step t',min:1,max:T,step:1,value:1},{id:'g',label:'Discount γ',min:.85,max:1,step:.01,value:.95,fmt:v=>(+v).toFixed(2)},{id:'n',label:'Training updates',min:0,max:400,step:20,value:100}],
    steps:[
      {text:'A job of 60 steps, with a choice between two grips at each. The yellow bars show how much the reward at each later step counts for the choice made at step 1 (black ball). With $\\gamma=0.95$ the reward 20 steps later counts for 36%.',set:{o:'one',t:1,g:.95,n:100}},
      {text:'Where does $\\gamma$ come from? Say the robot breaks with a 5% chance at every step. The black line counts how many of 500 simulated robots still run at each step. It lands on the yellow bars: discounting is planning for a world where you may be gone.',set:{o:'two',t:1,g:.95,n:100}},
      {text:'Take that story literally and a decision at step 40 only matters for the few robots that got there. Option 2 shrinks its whole gradient by $\\gamma^{39}\\approx0.14$, and the red bars show the result: late steps barely learn.',set:{o:'two',t:40,g:.95,n:100}},
      {text:'Option 1 starts the count again at every step. The decision at step 40 looks ahead in the same way as the one at step 1, and all steps learn equally fast. This is the version people use.',set:{o:'one',t:40,g:.95,n:100}},
      {text:'We rarely believe the robot will die. We want a policy that is good at every step, and $\\gamma$ is there to keep $\\hat V$ finite and the gradient less noisy. Option 1 fits that wish.',set:{o:'one',t:60,g:.99,n:100}},
      {text:'Your turn. Go to option 2 and get the right grip at step 60 above 80%. There are two ways. What does each one cost you?',set:{o:'two',t:60,g:.95,n:100}}],
    update(p){const G=+p.g,t=+p.t,two=p.o==='two',s=''+G;if(s!==sig){sig=s;A=alive(G,500,rng(5));g.wipe();st.line(Array.from(A,(a,i)=>[Y.x(i),a*1.15+.01,-.78]),{color:C.ink,width:3.5,parent:g});la.pos.set(Y.x(47),A[47]*1.15+.2,-.78)}
      const c=[];Y.set(Array.from({length:T},(_,i)=>{const on=i+1>=t;c.push(on?C.yellow:0xd8d8d2);return on?G**(i+1-t)*(two?G**(t-1):1):.004}),c);S=train(G,p.o,+p.n);R.set(S,S.map((_,i)=>i+1===t?0x8f1410:C.red));pin.position.set(Y.x(t-1),(two?G**(t-1):1)*1.15+.07,-.95)},
    live(p){const G=+p.g,t=+p.t,w=weight(t,G,p.o);return{big:[[Math.round(w*100)+'%',`weight on the whole gradient of step ${t}`,w<.3],[Math.round(S[0]*100)+'%','right grip at step 1'],[Math.round(S[t-1]*100)+'%',`right grip at step ${t}`,S[t-1]<S[0]-.1]],
      tex:p.o==='one'?String.raw`\nabla_\theta\log\pi_\theta(a_{${t}}|s_{${t}})\Big(\sum_{t'\ge ${t}}${G.toFixed(2)}^{\,t'-${t}}\,r_{t'}\Big)`:String.raw`\overset{=\,${w.toFixed(3)}}{${G.toFixed(2)}^{\,${t-1}}}\;\nabla_\theta\log\pi_\theta(a_{${t}}|s_{${t}})\Big(\sum_{t'\ge ${t}}${G.toFixed(2)}^{\,t'-${t}}\,r_{t'}\Big)`,
      note:p.o==='two'&&t===60&&S[59]>.8?(G>=.99?'Solved with γ close to 1. The cost: values grow with the length of the job, and so does the noise.':'Solved with more updates. The cost is more data, and early steps were done long ago.'):''}}}}
discount.view={eye:[0,3.1,4.2],look:[0,.32,0]};
