// Clip 5: maximise the same critic by sampling, CEM, NAF's formula or an actor. Surface = Q over where to grasp, other action numbers at their best.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ball,ramp} from '../kit.js';import {X,Z,Q,slice,TOP,MUG,BOLT,run,repeat,naf,ROUNDS} from './l8-maxq.sim.js';
const S=1.65,H=1.75,Ns=[8,16,32,64,128,256,512],pos=(a,q=Q(a),up=0)=>[a[0]*S,H*Math.max(0,q)+up,a[1]*S],say={random:'random',cem:'CEM',naf:'NAF',actor:'actor'};
export default function maxq(st,ui){
  const sheet=surface(st,{x:[-X*S,X*S],z:[-Z*S,Z*S],n:64,f:(x,z)=>H*slice(x/S,z/S),color:(x,z,h)=>ramp(h/H/.95,C.yellow)});sheet.castShadow=true;
  const quad=surface(st,{x:[-X*S,X*S],z:[-Z*S,Z*S],n:32,f:(x,z)=>H*naf.f(x/S,z/S),color:()=>ramp(1,C.red),opacity:.45});quad.receiveShadow=false;
  const lb=st.label('best grasp, on the bolt',[BOLT.at[0]*S,H*TOP+.38,BOLT.at[1]*S]);st.label('mug, easy but worth less',[MUG.at[0]*S-.2,H*.5+.4,MUG.at[1]*S]);
  const dots=new THREE.InstancedMesh(new THREE.SphereGeometry(.045,10,8),new THREE.MeshStandardMaterial({color:0xffffff,roughness:.5}),512);dots.frustumCulled=false;dots.count=0;st.scene.add(dots);const M=new THREE.Matrix4(),col=new THREE.Color();
  const pick=ball(st,[0,0,0],{r:.1}),lp=st.label('pick',[0,0,0]),trail=st.group();
  let r=null,t=0,seed=1,P=null,shown=-1,avg=null,curve=[],all=[],sig='';
  const start=()=>{r=run(P.how,rng(seed),+P.d,Ns[+P.N]);t=0;shown=-1;all=[];trail.wipe();dots.count=0;pick.visible=lp.on=false};
  const showRound=k=>{r.rounds[k].forEach(s=>all.push([s,k]));dots.count=all.length;const last=k;all.forEach(([s,j],i)=>{dots.setMatrixAt(i,M.makeTranslation(...pos(s.a,s.q,.03)));dots.setColorAt(i,col.setHex(j===last?C.ink:0x9a9a94))});dots.instanceMatrix.needsUpdate=true;dots.instanceColor.needsUpdate=true};
  const place=(a,q)=>{const p=pos(a,q,.08);pick.position.set(...p);pick.visible=lp.on=true;lp.pos.set(p[0]+.25,p[1]-.02,p[2]+.28)};
  return{
    controls:[{id:'how',type:'choice',label:'How to find the maximum',value:'random',options:[['random','Random samples'],['cem','CEM'],['naf','NAF'],['actor','Actor (DDPG)']]},{id:'d',label:'Numbers in the action',min:2,max:8,step:1,value:2},{id:'N',label:'Budget',min:0,max:6,step:1,value:3,fmt:v=>Ns[v]}],
    steps:[
      {text:'The surface is a toy critic: its height is $Q(s,a)$ for grasping at each spot on the table. Two numbers make the action. Simplest way to get $\\max_a Q$: score 64 random grasps (black dots) and keep the best (red). Good enough here, about 0.77 on average out of 0.95.',set:{how:'random',d:2,N:3}},
      {text:'A real grasp also has a yaw, a height, a finger opening and more. With 6 numbers the same 64 samples get only about 0.2. Dots under the surface have a good spot but a wrong yaw or height. Random search fades as the action grows.',set:{how:'random',d:6,N:3}},
      {text:'The cross-entropy method (CEM) spends the budget in 4 rounds. Each round fits a Gaussian to the best tenth and samples from it. Black dots are the newest round. With 6 numbers and 256 samples it averages about 0.7. Random samples get 0.3.',set:{how:'cem',d:6,N:5}},
      {text:'NAF makes the network output an upside-down bowl (red), so the maximum is a formula and costs nothing extra. A bowl has one top. Fitted to two hills it peaks between them, where there is nothing to grasp.',set:{how:'naf',d:2,N:3}},
      {text:'DDPG trains an actor by pushing its output uphill along $dQ/da$. Budget is now training steps. When it runs, the actor costs one call. It climbs whichever hill is nearest: it ends on the bolt in about 3 of 10 starts.',set:{how:'actor',d:2,N:5}},
      {text:'Your turn. The arm has 7 action numbers and you must average at least 0.55. Which methods can do it, and how many network calls does each decision cost?',set:{how:'random',d:7,N:4}}],
    update(p){P={...p};const s=[p.how,p.d,p.N].join();if(s===sig)return;sig=s;quad.visible=p.how==='naf';sheet.material.transparent=+p.d>2;sheet.material.opacity=+p.d>2?.6:1;sheet.material.needsUpdate=true;avg=repeat(p.how,rng,+p.d,Ns[+p.N]);curve=['random','cem','actor'].map(h=>[h,Ns.slice(0,6).map((N,i)=>[i,repeat(h,rng,+p.d,N,N>100?12:40).q])]);seed=1;start()},
    frame(dt){if(!r)return;t+=dt;const many=r.rounds?.length??0;if(many){const k=Math.min(many-1,Math.floor(t/(many>1?1.1:.3)));if(k>shown){shown=k;showRound(k)}if(shown===many-1&&t>(many>1?1.1*many:.9))place(r.pick.a,r.pick.q)}
      else if(r.path){const k=Math.min(r.path.length-1,Math.floor(t*60));if(k!==shown){shown=k;place(r.path[k]);trail.wipe();if(k>1)st.line(r.path.slice(0,k+1).map(a=>pos(a,Q(a),.06)),{color:C.red,width:4,parent:trail})}}
      else place(r.pick.a,r.pick.q);
      const long=many?(many>1?1.1*many+2.2:3):r.path?r.path.length/60+2:1e9;if(t>long&&!st.paused){seed++;start()}},
    live(p){const N=Ns[+p.N],q=r.pick.q.toFixed(2),h=p.how;return{big:[[avg.q.toFixed(2),'average Q of the pick, many tries',avg.q<.5],['0.95','Q of the best grasp'],[avg.calls,'network calls for each decision'+(h==='cem'?`, ${ROUNDS} rounds`:'')],...(h==='naf'?[]:[[Math.round(avg.bolt*100)+'%','of tries end near the bolt']])],
      tex:h==='random'?String.raw`\max_aQ(s,a)\approx\max\{Q(s,a_1),\dots,Q(s,a_{${N}})\}=${q}`:h==='cem'?String.raw`\max_aQ(s,a)\approx\max_iQ(s,a_i)=${q},\quad a_i\sim\mathcal N(\mu,\Sigma)\text{ refitted }${ROUNDS-1}\text{ times}`:h==='naf'?String.raw`Q=-\tfrac12(a-\mu)^TP(a-\mu)+V,\quad\mu=(${naf.mu.map(v=>v.toFixed(2)).join(',\\,')}),\quad V=${naf.V.toFixed(2)},\quad\text{real }Q(\mu)=${q}`:String.raw`\max_aQ(s,a)\approx Q\big(s,\mu_\theta(s)\big)=${q}\qquad\theta\leftarrow\theta+\beta\,\tfrac{d\mu}{d\theta}\tfrac{dQ}{da}`}},
    plotLabel:'Average Q of the pick against budget, for this many action numbers',
    plot(svg,p){chart(svg,{x:[0,5],y:[0,1],xl:'budget doubles each step, 8 to 256',yl:'average Q of the pick',mark:+p.N<=5?+p.N:null,series:curve.map(([h,pts])=>({pts,label:say[h],color:h==='random'?'currentColor':h==='cem'?'light-dark(#8a7400,#e0bf2e)':'var(--red)'}))})}}}
maxq.view={eye:[-.5,4.1,6],look:[.05,.45,0]};
