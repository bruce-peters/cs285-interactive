// Lecture 19, 2026 recording: imitation as a game. Both kinds of discriminator copy the person. Only one leaves a reward you can use again.
import {THREE,C} from '../stage.js';import {bars} from '../kit.js';import {N,DEMO,D,start,startG,round,kl,reuse,WANT,signal,good,BLOCK} from './l19-game.sim.js';
const X=[-2.45,1.6],MAX=80;
export default function game(st){
  const fl=st.mesh(new THREE.BoxGeometry(5.2,.06,3.5),0xc4c9c7,[0,-.03,0]);fl.castShadow=false;
  const row=(z,c)=>bars(st,{n:N,x:X,z,width:.78,depth:.3,height:1,color:c}),dm=row(-1.05,C.ink),sg=row(0,C.yellow),po=row(1.05,C.red);
  st.label('the person',[2.1,.05,-1.05]);st.label('the pay',[2.1,.05,0]);const lp=st.label('the policy',[2.1,.05,1.05]);
  const w=(BLOCK/N)*(X[1]-X[0]),wall=st.mesh(new THREE.BoxGeometry(w,.3,.75),C.grey,[X[0]+w/2,.15,1.05],{transparent:true,opacity:.72}),lw=st.label('blocked now',[X[0]+w/2,.42,1.05]);
  const hist={},get=k=>hist[k]||(hist[k]=(()=>{let s=k==='irl'?start():startG();const H=[s];for(let i=0;i<MAX;i++)H.push(s=round(k,s));return H})());let s,pi,cur=Array(N).fill(1/N),pay=Array(N).fill(1),cp=[...pay];
  return{
    controls:[{id:'k',type:'choice',label:'Kind of discriminator',value:'irl',options:[['irl','Learns a reward (IRL)'],['gail','Any classifier (GAIL)']]},{id:'n',label:'Rounds of the game',min:0,max:MAX,step:1,value:0},{id:'b',type:'toggle',label:'Block the left side and train again',value:false}],
    steps:[
      {text:'Black: where a person puts a part along a table edge. Mostly on the left, sometimes on the right. Red: our policy, which starts with no idea. Yellow: what a place pays. A discriminator sets the pay by telling the person’s choices from the policy’s. No round has been played yet.',set:{k:'irl',n:0,b:false}},
      {text:'Four rounds in. The discriminator says "person" where the policy goes too rarely, so those places pay more. The policy moves there. Drag <b>rounds</b> on and watch the red bars take the shape of the black ones.',set:{k:'irl',n:4,b:false}},
      {text:'The policy now copies the person, and the discriminator is stuck at 50%. But this one had to work through a reward $r$, so the reward stays: yellow still shows which places are good.',set:{k:'irl',n:80,b:false}},
      {text:'Same game with any classifier you like, as in GAIL. It copies just as well and is easier to build. At the end, though, the classifier says 50% everywhere, and the yellow bars are flat. All knowledge sits in the policy.',set:{k:'gail',n:80,b:false}},
      {text:'Now the left side is blocked, and we train a new policy on the frozen yellow bars. With GAIL there is nothing left to learn from, so it puts parts anywhere. Switch to IRL and compare.',set:{k:'gail',n:80,b:true}},
      {text:'Your turn. Stop the GAIL game at the round where its yellow bars are the most use for the blocked table. How good can it get, and would you know when to stop on a real robot?',set:{k:'gail',n:40,b:true}}],
    update(p){s=get(p.k)[+p.n];pi=p.b?reuse(p.k,s):s.pi;const g=signal(p.k,s).map(Math.exp),m=Math.max(...g);pay=g.map(v=>v/m);wall.visible=lw.on=p.b;lp.text(p.b?'policy, again':'the policy')},
    frame(dt){const k=Math.min(1,dt*10);cur=cur.map((c,i)=>c+(pi[i]-c)*k);cp=cp.map((c,i)=>c+(pay[i]-c)*k);dm.set(DEMO.map(v=>v*4.6));po.set(cur.map(v=>v*4.6));sg.set(cp.map(v=>v*.6))},
    live(p){const d=D(p.k,s.x,s.pi),F=v=>v.toFixed(2),r=s.x[18];return{big:[[Math.round(good(pi)*100)+'%','of the policy’s parts land on a good place',good(pi)<.7],[Math.round(d[18]*100)+'%','“that was the person”, for the good place on the right'],[F(Math.max(0,kl(p.b?WANT:DEMO,pi))),p.b?'KL from what the person would do now':'KL from the person']],
      tex:p.k==='irl'?String.raw`D(a)=\frac{\tfrac1Z e^{r(a)}}{\pi(a)+\tfrac1Z e^{r(a)}}\qquad a=\text{right spot}:\;\frac{${Math.exp(r).toFixed(3)}}{${s.pi[18].toFixed(3)}+${Math.exp(r).toFixed(3)}}=${F(d[18])}`:String.raw`a=\text{right spot}:\;D(a)=${F(d[18])}\qquad\text{pay}=\log\tfrac{D}{1-D}=${F(r).replace('-0.00','0.00')}`}}}}
game.view={eye:[.1,4.9,4.7],look:[0,.1,.05]};
