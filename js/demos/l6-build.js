// Clip 5: put the pieces together. Pick an advantage estimator and a batch size, train, and watch the arm run the result.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {head} from './l6-pick.js';
import {NX,NZ,START,TRAY,MOVES,isMug,Agent} from './l6-build.sim.js';
const TEX={rtg:String.raw`\hat A_t=\sum_{t'\ge t}\gamma^{t'-t}r_{t'}\qquad\text{no critic at all}`,base:String.raw`\hat A_t=\sum_{t'\ge t}\gamma^{t'-t}r_{t'}-\hat V(s_t)\qquad\text{critic only as baseline}`,ac:String.raw`\hat A_t=r_t+\gamma\hat V(s_{t+1})-\hat V(s_t)\qquad\text{one real reward, then the critic}`,gae:String.raw`\hat A_t=\sum_{t'\ge t}(\gamma\lambda)^{t'-t}\delta_{t'},\quad\delta_t=r_t+\gamma\hat V(s_{t+1})-\hat V(s_t)`};
const RUNS=600,SEEDS=8,xy=(T,s)=>{const[x,z]=T.at(s%NX,s/NX|0);return[x,.16,z]};
export default function build(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;const T=tiles(st,{nx:NX,nz:NZ,size:.4,gap:.02,y:0}),heads=T.all.map(()=>head(st,T.group,C.red,.065));
  st.mug(...[(3.5-(NX-1)/2)*.4,0]);const tray=T.tile(...TRAY),ro=st.group();st.label('start',[T.at(...START)[0],.12,T.at(...START)[1]+.32]);st.label('tray',[tray.x+.02,.12,tray.z+.32]);
  let A=[],pts=[],old=null,done=0,todo=0,last=[],k=0,sig='',mode='none';
  const fresh=p=>{A=Array.from({length:SEEDS},(_,i)=>new Agent(rng(100+i)));pts=[];done=0;last=[]};
  const paint=()=>{const a=A[0];T.all.forEach((c,s)=>{const i=s%NX,j=s/NX|0,h=heads[s];if(isMug(i,j)){h.visible=false;return void c.set({color:ramp(.25,C.ink),h:.008})}if(c===tray){h.visible=false;return void c.set({color:ramp(1),h:.012})}
      const v=a.V[s],p=a.pi(s),m=Math.max(...p);c.set({color:v>=0?ramp(v/11):ramp(-v/35,C.red),h:.01});h.visible=m>.3;h.scale.setScalar(.5+m*.6);h.scale.z=.25;h.put(c.x,.022,c.z,MOVES[p.indexOf(m)])})};
  const show=()=>{const r=A[0].run(done>0),P=r.P.map(s=>xy(T,s));ro.wipe();st.line(P.map(q=>[q[0],.045,q[2]]),{color:C.red,width:4,parent:ro});arm.play(P,{once:true})};
  return{
    controls:[{id:'e',type:'choice',label:'Advantage estimator',value:'rtg',options:[['rtg','Reward to go'],['base','Minus V'],['ac','One-step'],['gae','GAE']]},{id:'b',type:'choice',label:'Parallel workers',value:'4',options:[['1','1 worker'],['4','4 workers'],['16','16 workers']]},{id:'go',type:'button',go:true,label:'Train again from zero',run(){keep();fresh(ui.p);todo=RUNS}}],
    steps:[
      {text:'The arm must carry a part around the mug to the tray. A move costs 1, touching the mug 5 more, and the tray pays 10. Nothing is trained yet, so the arm wanders. We will train the same loop with different advantage estimates.',set:{e:'rtg',b:'4'},run(){old=null;mode='none'}},
      {text:'First plain policy gradient with reward to go, 600 runs. No critic, so no colors on the table. Nearly every reward is negative, so the update keeps saying "do less of that". It learns to stay off the mug and stops at −60: 60 moves without reaching the tray.',set:{e:'rtg',b:'4'},run(){mode='train'}},
      {text:'Subtract $\\hat V(s_t)$. Same loop, same number of runs, one extra table for the critic. Its values are the colors: yellow is good, red is bad. Now an action is only pushed down if it did worse than usual here.',set:{e:'base',b:'4'},run(){mode='train'}},
      {text:'GAE with $\\lambda=0.9$ lets the critic also replace part of the noisy future rewards. It gets going faster than the baseline alone. The grey line is the previous try.',set:{e:'gae',b:'4'},run(){mode='train'}},
      {text:'More workers give a steadier gradient, but 600 runs then only pay for 38 updates. One-step advantages with 16 workers are too slow here, because value moves back only a little per update.',set:{e:'ac',b:'16'},run(){mode='train'}},
      {text:'Your turn. Find the pair of settings that gets above −10 with the fewest runs. Every line is an average over 8 separate trainings, so small differences can still be luck.',set:{e:'gae',b:'16'},run(){mode='train'}}],
    update(p){const s=p.e+p.b;if(mode==='none'){fresh(p);todo=0;paint();show();mode='';sig=s;return}if(mode==='train'||s!==sig){keep();fresh(p);todo=RUNS;mode='';sig=s;ro.wipe();paint()}},
    frame(dt,t,p){if(todo>0){const b=+p.b,t0=performance.now();for(let i=0;i<Math.max(1,Math.round(8/b))&&todo>0;i++){let r=0;for(const a of A)r+=a.iterate(Math.min(b,todo),{est:p.e,lam:.9,ap:.35})/SEEDS;todo-=b;done+=b;last.push(r);pts.push([Math.min(done,RUNS),avg()]);if(performance.now()-t0>14)break}
        if(++k%5===0||todo<=0){paint();ui.refresh()}if(todo<=0){todo=0;show()}}else arm.drive(dt)},
    live(p){const v=last.length?avg():null;return{big:[[v==null?'untrained':v.toFixed(1).replace('-','−'),'reward per run now, average of 8 trainings',v!=null&&v<-20],[String(Math.min(done,RUNS)),'runs used'],[String(Math.ceil(done/+p.b)),'updates made'],['−1','best possible']],tex:TEX[p.e]}},
    plotLabel:'Reward per run against runs used, for this setting and the previous one',
    plot(svg){const S=[];if(old?.length)S.push({pts:old,color:'light-dark(#8b8b86,#a8a8a2)',label:'previous try'});S.push({pts:pts.length?pts:[[0,-90]],color:'var(--red)',label:pts.length?'this try':''});chart(svg,{x:[0,RUNS],y:[-90,5],xl:'runs used',yl:'reward per run',series:S})}};
  function avg(){const n=Math.max(1,Math.min(last.length,Math.ceil(40/+ui.p.b)));return last.slice(-n).reduce((a,b)=>a+b,0)/n}
  function keep(){if(pts.length>3){old=pts}}
}
build.view={eye:[1.6,5.6,5.6],look:[0,.55,-.55]};
