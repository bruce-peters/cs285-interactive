// Clip 1, second demo: you are the bandit algorithm. Four grasps with hidden success rates, and the regret formula live.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {start,feed,draw,pick,commit} from './l13-bandit.sim.js';
export const RATES=[.8,.65,.55,.3],T=100;
export const deal=seed=>{const u=rng(seed*91+3),a=[...RATES];for(let i=3;i>0;i--){const j=Math.floor(u()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
// One automatic run. rule 'greedy' or 'commit' (m tries each, then the best average for good).
export function auto(rule,m,P,u,b=start(4)){return{b,next(){if(rule==='greedy')return pick('greedy',b,0,u).a;if(b.t<4*m)return b.t%4;if(b.stay==null)b.stay=pick('greedy',b,0,u).a;return b.stay}}}
const XS=[-1.35,-.45,.45,1.35],ZB=-.2,NAME=['A','B','C','D'];
export default function regret(st,ui){
  st.table();const arm=new Arm(st),mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.6}),box=(w,h,d,c,p)=>st.mesh(new THREE.BoxGeometry(w,h,d),c,p);
  const parts=XS.map(x=>{for(const[w,d,a,b]of[[.62,.03,0,.31],[.62,.03,0,-.31],[.03,.62,.31,0],[.03,.62,-.31,0]])box(w,.1,d,0x5b6266,[x+a,.05,ZB+b]);return box(.2,.2,.2,0x4f6472,[x,.1,ZB])});
  const cols=XS.map(x=>box(.3,1,.12,C.red,[x,0,.86])),base=XS.map(x=>box(.5,.02,.24,0xe9e9e4,[x,.01,.86])),truth=XS.map(x=>box(.5,.025,.16,C.ink,[x,0,.86])),lb=XS.map((x,i)=>st.label(NAME[i],[x,.1,1.2]));
  let P=deal(1),b=start(4),sum=0,seed=1,run=null,acc=0,u=rng(5),way=[],now={k:-1,ok:0},grip=.04,sig='',table=null,avg=null;
  const H=.75;
  function act(k,ok){now={k,ok};const x=XS[k],y=.1;way=[{x,y:.6,z:ZB,g:.04},{x,y,z:ZB,g:.04},{x,y,z:ZB,g:.019},{x,y:.62,z:ZB,g:ok?.019:.004},{x,y:.62,z:ZB,g:ok?.019:.004,wait:.25},{x,y,z:ZB,g:ok?.019:.04},{x,y,z:ZB,g:.04,free:1},{x,y:.6,z:ZB,g:.04}]}
  function tryIt(k){const r=draw(P[k],u);feed(b,k,r);sum+=r;if(!way.length||p0.who==='you'){parts.forEach((m,i)=>i!==now.k||(m.position.y=.1));act(k,r)}return r}
  function reset(){P=deal(seed);b=start(4);sum=0;u=rng(seed*17+(p0.who==='greedy'?p0.gs??0:9));run=p0.who==='you'?null:auto(p0.who,+p0.m,P,u,b);acc=0;way=[];now={k:-1,ok:0};parts.forEach(m=>m.position.y=.1)}
  let p0={who:'you',m:5};
  function paint(){const show=p0.who!=='you'||p0.show;XS.forEach((x,i)=>{const a=b.n[i]?b.win[i]/b.n[i]:0,h=Math.max(.012,a*H);cols[i].scale.y=h;cols[i].position.y=.02+h/2;truth[i].visible=!!show;truth[i].position.y=.02+P[i]*H;lb[i].text(`${NAME[i]}: ${b.win[i]} of ${b.n[i]}`)})}
  return{
    controls:[{id:'who',type:'choice',label:'Who picks the grasp',value:'you',options:[['you','You'],['greedy','Greedy'],['commit','Try each m times, then commit']]},{id:'g',type:'choice',label:'Try a grasp',value:'',options:NAME.map((n,i)=>[String(i),'Grasp '+n])},
      {id:'m',label:'Tests per grasp, m',min:1,max:25,step:1,value:5},{id:'show',type:'toggle',label:'Show true rates (black)',value:false}],
    steps:[
      {text:'You are the algorithm. Each grasp works with a hidden chance, and the best one works 80% of the time. You do not know which one that is. Press <b>Grasp A</b> to <b>D</b> and try to get as many successes as you can.',set:{who:'you',show:false},run(){seed=1;sig=''}},
      {text:'Regret compares you with a robot that always used the best grasp. Every try with a worse grasp costs you a little, so testing is not free. Never testing can cost more. Make 20 tries, then tick the box to see the true rates.',set:{who:'you',show:false},run(){seed=4;sig=''}},
      {text:'Greedy tries each grasp once, then always takes the best average so far. Here the best grasp failed on its first try, so its average is 0 and greedy never goes back. On average, regret now grows with every try.',set:{who:'greedy',show:true},run(){seed=GREEDY[0];p0.gs=GREEDY[1];sig=''}},
      {text:'Now try each grasp $m$ times first, then commit. A small $m$ often commits to the wrong grasp. A large $m$ wastes tries on bad ones. The chart is measured on 3,000 runs of 100 tries for each $m$.',set:{who:'commit',m:2,show:true},run(){seed=2;sig=''}},
      {text:'Your turn. Find the $m$ with the lowest average regret. Then ask: would you still pick it for 1,000 tries instead of 100? (With more tries left, a wrong choice costs more, so you should test longer.)',set:{who:'commit',m:20,show:true},run(){seed=2;sig=''}}],
    update(q,ch){p0=Object.assign(p0,q);const s=[q.who,q.who==='commit'?q.m:0,seed].join();
      if(ch&&'g'in ch&&ch.g!==''){if(q.who!=='you'){ui.p.who='you';p0.who='you';sig=['you',0,seed].join();reset();ui.set({who:'you'})}tryIt(+ch.g)}else if(s!==sig){sig=s;reset()}
      if(q.who==='commit')avg=commit(+q.m,P,T,3000,rng(11));paint()},
    frame(dt){if(run&&b.t<T){acc+=dt*14;let any=false;while(acc>=1&&b.t<T){acc--;tryIt(run.next());any=true}if(any){paint();ui.refresh()}}
      let left=dt;while(way.length&&left>0){const w=way[0],a=arm.pos,d=Math.hypot(w.x-a.x,w.y-a.y,w.z-a.z),dg=Math.abs(w.g-grip),t=Math.max(d/3.2,dg/.2);
        // travel at hover height when changing bins
        const side=Math.hypot(w.x-a.x,w.z-a.z)>.02&&a.y<.55;if(side){const up=Math.min(.6-a.y,left*3.2);arm.tip(a.x,a.y+up,a.z,{grip});left-=up/3.2;continue}
        if(t<=left){arm.tip(w.x,w.y,w.z,{grip:grip=w.g});left-=Math.max(t,0);if(w.wait>0){w.wait-=left;left=0;if(w.wait>0)break}way.shift()}else{const f=left/t;grip+=(w.g-grip)*f;arm.tip(a.x+(w.x-a.x)*f,a.y+(w.y-a.y)*f,a.z+(w.z-a.z)*f,{grip});left=0}
        if(now.ok&&way.length<5&&way.length>1)parts[now.k].position.y=Math.max(.1,arm.pos.y)}},
    live(q){const best=RATES[0],r=T0(b.t)*best-sum,auto_=q.who!=='you';
      return{big:[[b.t,'tries so far, T'],[sum,'successes'],[r.toFixed(1),'regret so far',r>8],...(q.who==='commit'?[[avg.regret.toFixed(1),'average regret for this m'],[Math.round(avg.wrong*100)+'%','of runs commit to a wrong grasp',avg.wrong>.4]]:[])],
      tex:String.raw`\text{Reg}(T)=T\,E[r(a^\star)]-\sum_{t=1}^{T}r(a_t)=${b.t}\times ${best}-${sum}=${r.toFixed(1)}`,
      note:q.who==='you'&&b.t>=30?`After ${b.t} tries: ${r<3?'very good.':'a grasp you tried only once or twice may still be the best one.'}`:r<0?'Negative regret just means good luck. On average it cannot go below 0.':''}},
    plotLabel:'Average regret after 100 tries against m',
    plot(svg,q){svg.style.display=q.who==='commit'?'':'none';table??=Array.from({length:25},(_,i)=>[i+1,commit(i+1,RATES,T,3000,rng(11)).regret]);chart(svg,{x:[1,25],y:[0,Math.max(...table.map(t=>t[1]))*1.05],xl:'m, tries per grasp before committing',yl:'average regret after 100 tries',mark:q.who==='commit'?+q.m:null,series:[{pts:table,color:'var(--red)',label:'measured'}]})}}}
const T0=t=>t,GREEDY=[2,0];
regret.view={eye:[.7,3.9,5.6],look:[0,.62,-.3]};
