// Lecture 19 clip 1: a probability for every path. Good paths are likely, bad ones are rare, and where a mistake happens decides how much it costs.
import {THREE,C,rng,Arm} from '../stage.js';import {T,Z,CM,ret,messages,sample,spread,mine} from './l19-paths.sim.js';
const U=1/18.5,X=t=>-1.5+3*t/T,P=z=>z.map((v,t)=>[X(t),v*CM*U]),Y=.13;
export default function paths(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.022;const part=st.mesh(new THREE.BoxGeometry(.2,.16,.2),0x4f6472,[0,.08,0]);
  const pin=st.mesh(new THREE.TorusGeometry(.13,.035,12,32),C.yellow,[1.5,.03,0]);pin.rotation.x=-Math.PI/2;st.label('goal',[1.86,.05,0]);st.label('start',[-1.86,.05,0]);const lm=st.label('your path',[0,.1,0]);
  const runs=st.group(),own=st.group(),w=st.group();let b=[],sd=[],R=[],seed=1,k=0,sig='';
  const next=()=>{k=(k+1)%R.length;return P(R[k]).map(q=>[q[0],Y,q[1]])};
  const draw=s=>{const u=rng(seed*7+1);R=Array.from({length:40},()=>sample(b,s,u));runs.wipe();for(const z of R)st.line(P(z).map(q=>[q[0],.02,q[1]]),{width:1.8,opacity:.42,parent:runs});k=0;arm.play(P(R[0]).map(q=>[q[0],Y,q[1]]),{next,pause:.5})};
  return{
    controls:[{id:'mid',label:'Your path: detour halfway',min:-14,max:14,step:.5,value:0,fmt:v=>Math.abs(v)+' cm'},{id:'end',label:'Your path: miss at the goal',min:0,max:14,step:.5,value:0,fmt:v=>v+' cm'},{id:'w',label:'Reward scale',min:0,max:5,step:.1,value:1,fmt:v=>(+v).toFixed(1)},{id:'go',type:'button',label:'40 new runs',run:()=>{seed++;draw(+ui.p.w)}}],
    steps:[
      {text:'A person drives the arm from start to goal, 40 times. No two runs (thin black) are alike, yet most are good. The model behind them gives each path a chance proportional to $\\exp(\\text{sum of rewards})$. The straight red path earns the most, so it is the single most likely one.',set:{mid:0,end:0,w:1}},
      {text:'Bend the red path by 8 cm halfway. Sideways moves cost a little reward, so it is less likely than the straight one. But it is still more than half as likely. People do this all the time.',set:{mid:8,end:0,w:1}},
      {text:'Now the same 8 cm, but at the goal. This path is thousands of times less likely than the best. Some mistakes matter more than others, and the reward says which. See how all the black runs pinch together at the goal.',set:{mid:0,end:8,w:1}},
      {text:'Multiply all rewards by 5. The runs get closer to the straight line. With very big rewards only the best path is left, and you are back at ordinary optimal control.',set:{mid:8,end:0,w:5}},
      {text:'Set the scale to 0. Now every reward is 0, every $\\exp(0)=1$, and no path is preferred. What remains is $p(\\tau)$: random moves that are physically possible.',set:{mid:0,end:0,w:0}},
      {text:'Your turn. A logged run went 12 cm wide halfway and missed the goal by 4 cm. Find a reward scale that makes such a run at least 10% as likely as the best one. What do all the other runs look like then?',set:{mid:12,end:4,w:1}}],
    update(p,ch){const s=+p.w;if(String(s)!==sig){sig=String(s);b=messages(s);sd=spread(b,s);draw(s)}
      const m=P(mine(+p.mid,+p.end));own.wipe();st.line(m.map(q=>[q[0],.045,q[1]]),{color:C.red,width:5,parent:own});const i=T/2;lm.pos.set(m[i][0],.05,m[i][1]+(+p.mid<0?-.3:.34))},
    frame(dt){arm.drive(dt);const a=arm.pos;part.position.set(a.x,a.y-.05,a.z)},
    live(p){const s=+p.w,r=ret(mine(+p.mid,+p.end),s),q=Math.exp(r),f=q>.0095?Math.round(q*100)+'%':1/q>=1e6?'under 1 in a million':'1 in '+(+(1/q).toPrecision(2)).toLocaleString('en-US');
      return{big:[[(r?r.toFixed(2):'0').replace('-','−'),'sum of rewards of your path'],[f,'as likely as the best path',q<.01],[sd[T/2].toFixed(1)+' cm','spread of the runs halfway'],[sd[T].toFixed(1)+' cm','spread of the runs at the goal']],
        tex:String.raw`\frac{p(\text{your path}\mid\mathcal O_{1:T})}{p(\text{best path}\mid\mathcal O_{1:T})}=\frac{p(\tau)\,\exp(${r.toFixed(2)})}{p(\tau^*)\,\exp(0)}=\exp(${r.toFixed(2)})=${q>.0095?q.toFixed(2):String.raw`${(q/10**Math.floor(Math.log10(q))).toFixed(1)}\times10^{${Math.floor(Math.log10(q))}}`}`,note:'Both paths are possible moves of the arm, so $p(\\tau)$ is the same for both and cancels.'.replace(/\$[^$]*\$/,'p(τ)')}}}}
paths.view={eye:[1.7,5.1,5.9],look:[0,.93,-.7]};
