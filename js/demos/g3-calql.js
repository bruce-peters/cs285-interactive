// Guest talk 3: what a conservative value function does when practice starts, and the one-line change that fixes it.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp} from '../kit.js';
import {S,K,X,Y,id,good,truth,start,smooth} from './g3-calql.sim.js';
export const NS=[0,5,10,20,40,80,150,300,450],SIG=[.05,.1,.15,.2],AL=[.1,.5,1];
const LO=-1.5,TOP=1.15,U=.72,h=q=>.04+(Math.max(LO,Math.min(TOP,q))-LO)*U,px=x=>x*1.45,pz=s=>-Y(s)*1.45,INK='currentColor',RED='var(--red)';
export default function calql(st,ui){
  st.mesh(new THREE.BoxGeometry(4.6,.05,3.2),0xf4f4f1,[0,-.03,0]).castShadow=false;
  const surf=surface(st,{x:[px(-1.5),px(1.5)],z:[-1.45,1.45],n:K-1,opacity:.93}),line=st.group(),frame=st.group(),dots=(n,c,r)=>{const m=new THREE.InstancedMesh(new THREE.SphereGeometry(r,10,8),new THREE.MeshStandardMaterial({color:c}),n);m.frustumCulled=false;m.count=0;st.scene.add(m);return m},old=dots(400,C.ink,.02),fresh=dots(450,C.yellow,.036),aim=dots(S,C.red,.075),M=new THREE.Matrix4();
  st.label('grip further left',[px(-.85),0,1.72]);st.label('grip further right',[px(1.05),0,1.72]);st.label('17 kinds of part',[px(-1.5)-.35,0,.2]);const lp=st.label('policy',[0,1,0]),lv=st.label('success rate of the log: 78%',[0,1,0]);
  let p={},pair=null,key='',cache=new Map(),shown='';
  const build=()=>{key=[p.a,p.g].join();if(!cache.has(key)){cache.set(key,[false,true].map(cal=>start({alpha:AL[p.a],sig:SIG[p.g],cal,seed:1},rng)));if(cache.size>4)cache.delete(cache.keys().next().value)}pair=cache.get(key)};
  // the pair may have been trained further than the slider says: rebuild it then
  const goal=()=>NS[+p.n],at=()=>Math.min(goal(),...pair.map(o=>o.fresh.length));
  const draw=()=>{const o=pair[p.m==='cal'?1:0],q=(x,z)=>{const a=Math.round((x/1.45+1.5)/3*(K-1)),f=Math.max(0,Math.min(S-1,(1-z/1.45)/2*(S-1))),s=Math.min(S-2,Math.floor(f)),t=f-s;return o.Q[id(s,a)]*(1-t)+o.Q[id(s+1,a)]*t};
    surf.set((x,z)=>h(q(x,z)),(x,z,v)=>ramp((v-h(LO))/(h(TOP)-h(LO)),C.red,0xf6f1ee));
    const put=(m,D,up)=>{m.count=D.length;D.forEach(([s,a],i)=>m.setMatrixAt(i,M.makeTranslation(px(X(a)),h(o.Q[id(s,a)])+up,pz(s))));m.instanceMatrix.needsUpdate=true};put(old,o.log,.012);put(fresh,o.fresh,.035);
    line.wipe();const top=s=>h(o.Q[id(s,o.mean[s])])+.07;aim.count=S;for(let q=0;q<S;q++)aim.setMatrixAt(q,M.makeTranslation(px(X(o.mean[q])),top(q),pz(q)));aim.instanceMatrix.needsUpdate=true;st.line(Array.from({length:S},(_,s)=>[px(good(s)),h(TOP)+.02,pz(s)]),{color:C.ink,width:2.5,opacity:.55,parent:line});lp.pos.set(px(X(o.mean[0])),top(0)+.2,pz(0)+.05);
    frame.wipe();const y=h(o.V),a=px(-1.5),b=px(1.5);st.line([[a,y,-1.45],[b,y,-1.45],[b,y,1.45],[a,y,1.45],[a,y,-1.45]],{color:0xb59400,width:3,parent:frame});lv.pos.set(b-.45,y+.1,-1.45)};
  return{
    controls:[{id:'m',type:'choice',label:'Method',value:'cql',options:[['cql','CQL'],['cal','Cal-QL']]},{id:'n',label:'Practice picks',min:0,max:NS.length-1,step:1,value:0,fmt:v=>NS[v]},{id:'g',label:'How widely the policy spreads its grips',min:0,max:SIG.length-1,step:1,value:2,fmt:v=>SIG[v].toFixed(2)},{id:'a',label:'Penalty weight α',min:0,max:AL.length-1,step:1,value:1,fmt:v=>AL[v]}],
    steps:[
      {text:'A robot picks 17 kinds of part. Each kind has its own best place to grip (thin black line). The black dots are 400 logged picks. They lie in a narrow band, and 78% worked. The surface is the value $Q$ that CQL learned from this log.',set:{m:'cql',n:0,g:2,a:1}},
      {text:'The policy (red balls, one per part) aims at the band, but its grips spread wider than the log. CQL presses down on the grips that the policy tries and the log does not have. So there are deep valleys next to the band. $Q$ says the policy is worth -0.32. In truth, 74% of its picks work.',set:{m:'cql',n:0,g:2,a:1}},
      {text:'Practice starts, 20 new picks (yellow). Because of its valleys, the good band now looks no better to $Q$ than places nobody has tried. The policy always aims where $Q$ is highest. So a small update is enough to make a red ball jump to a bad place. After 20 picks only 55% work.',set:{m:'cql',n:3,g:2,a:1}},
      {text:'Cal-QL changes one line. It presses $Q$ down only where $Q$ is above the success rate of the log (yellow frame). The valleys are gone, and $Q$ now says 0.71. That is close to the truth.',set:{m:'cal',n:0,g:2,a:1}},
      {text:'450 practice picks for both. CQL works 72% of the time again, but 138 picks failed on the way, against 103 with Cal-QL. And its $Q$ is still far too low (-0.65), because CQL keeps pressing. Cal-QL has no drop and slowly gets better. Compare the two lines in the chart.',set:{m:'cal',n:8,g:2,a:1}},
      {text:'Your turn. Go back to CQL. Change only the spread of the policy until the drop at the start is gone. What does $Q$ say with 0 picks then? Why does a narrow policy hardly need the fix?',set:{m:'cql',n:4,g:3,a:1}}],
    update(q){p=q;const k=[q.a,q.g].join();if(k!==key)build();if(pair.some(o=>o.fresh.length>goal())){cache.delete(key);key='';build()}draw()},
    frame(){const n=goal();if(!pair.some(o=>o.fresh.length<n))return;const t=performance.now();while(performance.now()-t<14&&pair.some(o=>o.fresh.length<n))for(const o of pair)if(o.fresh.length<n)o.pick();draw();ui.refresh()},
    live(q){const o=pair[q.m==='cal'?1:0],f=v=>(Math.abs(v)<.005?0:v).toFixed(2),v=o.value(),H=smooth(o.hist),low=Math.min(...H),bad=o.fresh.filter(d=>!d[2]).length;
      return{big:[[Math.round(o.real()*100)+'%','of the picks of this policy really work',o.real()<o.hist[0]-.05],[f(v),'what Q says about the policy',v<o.V-.2],[Math.max(0,Math.round((H[0]-low)*100))+' points','deepest drop so far (average of 10)',H[0]-low>.05],[bad+' of '+o.fresh.length,'practice picks failed']],
        tex:q.m==='cal'?String.raw`\alpha\big(\mathbb E_{a\sim\pi}[\max(Q(a),\;V^\mu)]-\mathbb E_{a\sim\text{log}}[Q(a)]\big),\quad V^\mu=${f(o.V)}`:String.raw`\alpha\big(\mathbb E_{a\sim\pi}[Q(a)]-\mathbb E_{a\sim\text{log}}[Q(a)]\big)\quad\text{no floor}`,
note:'Both methods learn from the log first, then practise with the same formula. V is the success rate of the log. Neighbouring grips and parts share what they learn, a small stand-in for a network.'}},
    plotLabel:'Chance that a pick of the policy works, during practice',
    plot(svg,q){const n=Math.max(20,NS[+q.n]);chart(svg,{x:[0,n],y:[.2,.9],xl:'practice picks',yl:'chance a pick works',mark:null,series:[{pts:[[0,pair[0].V],[n,pair[0].V]],color:INK,label:'log',dash:true},...pair.map((o,i)=>({pts:smooth(o.hist).map((v,k)=>[k,Math.max(.2,v)]),color:i?'light-dark(#8a7400,#e0bf2e)':RED,label:i?'Cal-QL':'CQL'}))]})}}}
calql.view={eye:[-.9,3.9,5.3],look:[.05,.72,.05]};
