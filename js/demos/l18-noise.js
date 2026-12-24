// Lecture 18 clip 3: the same samples, two gradient estimators. Hill = log p(x,z) of the leaning peg, balls = samples of q, arrows = what each sample votes for.
import {THREE,C,rng,chart} from '../stage.js';import {arrow} from '../kit.js';
import {r,dr,score,path,stats,repeats,train,truth} from './l18-noise.sim.js';
const X=z=>z*1.15,LO=-9,Y=v=>.12+1.5*Math.max(0,(v-LO)/(-1.4-LO)),ZB=-.85,A=.35,B=2.15,GR=50,GX=g=>g*2.3/GR,BINS=50,REP=400;
export default function noise(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(5.4,.06,4.2),0xc6caca,[0,-.04,.25]);fl.castShadow=false;
  const zs=Array.from({length:121},(_,i)=>-2.2+4.4*i/120);
  {const s=new THREE.Shape();s.moveTo(X(zs[0]),0);zs.forEach(z=>s.lineTo(X(z),Y(r(z))));s.lineTo(X(zs.at(-1)),0);const m=st.mesh(new THREE.ExtrudeGeometry(s,{depth:.5,bevelEnabled:false}),0xd9dcdc,[0,0,ZB-.5]);m.castShadow=false;st.line(zs.map(z=>[X(z),Y(r(z))+.01,ZB]),{width:3})}
  st.label('height = r(z)',[X(-1.4),Y(-1.6)+.22,ZB]);st.label('lean z →',[X(1.95),.05,ZB+.28]);
  const g=st.group(),gq=st.group(),rows={score:st.group(),path:st.group()},Z={score:1.0,path:2.0};
  const bars={};for(const k of['score','path']){bars[k]=Array.from({length:BINS},(_,i)=>{const m=new THREE.Mesh(new THREE.BoxGeometry(2*2.3/BINS*.86,1,.3),new THREE.MeshStandardMaterial({color:k==='path'?C.red:0x5d6468}));m.position.set(GX(-GR+(i+.5)*2*GR/BINS),0,Z[k]);m.castShadow=true;st.scene.add(m);return m});
    st.line([[GX(-GR),.005,Z[k]+.19],[GX(GR),.005,Z[k]+.19]],{width:2})}
  st.label('height estimator',[GX(-38),.12,Z.score]);st.label('slope estimator',[GX(-38),.12,Z.path]);const lt=st.label('true gradient',[0,0,0]),post=st.group();
  let S=null,h=null,runs=null,sig='',seed=1;
  return{
    controls:[{id:'kind',type:'choice',label:'Arrows show',value:'score',options:[['score','Height × noise'],['path','Slope']]},{id:'m',label:'Centre of q, μ',min:.4,max:1.6,step:.05,value:.6,fmt:v=>(+v).toFixed(2)},{id:'v',label:'Width of q, σ',min:.05,max:.6,step:.01,value:.23,fmt:v=>(+v).toFixed(2)},{id:'M',label:'Samples per gradient, M',min:0,max:8,step:1,value:0,fmt:v=>2**v}],
    steps:[
      {text:'The leaning peg again. The hill is $r(z)=\\log p(x|z)+\\log p(z)$, and the balls are samples of $z$ from $q$. We want to know which way to move the centre $\\mu$. In front: 400 separate estimates of that gradient, for two methods. The yellow line is the exact answer.',set:{kind:'score',m:.6,v:.23,M:0}},
      {text:'Look at the arrows. This method knows only how <b>high</b> each ball sits. Heights here are negative, so every ball votes to move $\\mu$ away from itself, and the low ones shout loudest. The votes point both ways and nearly cancel. Averaged over many balls they are right. One ball alone is a coin flip.',set:{kind:'score',m:.6,v:.23,M:0}},
      {text:'Now each ball reads the <b>slope</b> under its feet. They all point uphill, and one ball already gives a good answer. The red bars in front stand close to the yellow line, while the grey ones are spread over the whole floor.',set:{kind:'path',m:.6,v:.23,M:0}},
      {text:'Raise $M$ to 256. The grey estimates close in on the yellow line too: averaging works, and 256 samples bring the spread down by $\\sqrt{256}=16$. The slope method had about that spread with a single sample.',set:{kind:'score',m:.6,v:.23,M:8}},
      {text:'Make $q$ very narrow. The grey spread explodes, because the height method divides by $\\sigma$. The slope method gets better. VAE encoders often have a small $\\sigma$, so this matters.',set:{kind:'score',m:.6,v:.06,M:0}},
      {text:'Your turn, near the top of the hill ($\\mu=1.3$). The true gradient is almost 0 here, so both methods are mostly noise. Find the smallest $M$ that gets the slope method under a spread of 1. Then check how many samples the height method needs. What does the chart show after 100 steps?',set:{kind:'path',m:1.3,v:.23,M:0}}],
    update(p,ch){const m=+p.m,v=+p.v,M=2**p.M,k=p.kind;const s=[m,v,M].join();
      if(s!==sig){sig=s;S=stats(m,v);h=repeats(m,v,M,REP,rng(5));runs=['score','path'].map(q=>train(q,m,v,M,.02,100,rng(8)))
        for(const q of['score','path']){const n=new Float64Array(BINS);for(const e of h[q])n[Math.max(0,Math.min(BINS-1,Math.floor((e+GR)/(2*GR)*BINS)))]++;const top=Math.max(...n);bars[q].forEach((b,i)=>{const y=Math.max(.004,.8*n[i]/top);b.scale.y=y;b.position.y=y/2;b.visible=n[i]>0})}
        post.wipe();const t=GX(truth(m,v));st.line([[t,.01,Z.score-.25],[t,1.02,Z.score-.25]],{color:C.yellow,width:6,parent:post});st.line([[t,.01,Z.score-.25],[t,.01,Z.path+.35]],{color:C.yellow,width:6,parent:post});lt.pos.set(t+.05,1.15,Z.score-.25)}
      g.wipe();gq.wipe();const u=rng(21),pts=zs.filter(z=>Math.abs(z-m)<3.6*v);if(pts.length>2)st.line(pts.map(z=>[X(z),.03+.55*Math.exp(-((z-m)**2)/(2*v*v)),ZB+.03]),{color:C.red,width:3.5,parent:gq});
      for(let i=0;i<6;i++){const e=u.normal(),z=m+v*e;if(Math.abs(z)>2.2)continue;const b=new THREE.Mesh(new THREE.SphereGeometry(.06,16,12),new THREE.MeshStandardMaterial({color:C.red}));b.position.set(X(z),Y(r(z))+.06,ZB+.02);b.castShadow=true;g.add(b);
        const q=k==='path'?path(e,m,v):score(e,m,v),l=Math.sign(q)*Math.min(.95,Math.abs(q)*.026+.05);arrow(st,[X(z),Y(r(z))+.06,ZB+.09],[X(z)+l,Y(r(z))+.06,ZB+.09],{color:C.yellow,r:.017,parent:g})}},
    live(p){const M=2**p.M,sd=k=>S[k][1]/Math.sqrt(M),f=x=>Math.abs(x)<10?x.toFixed(2):x.toFixed(0),t=truth(+p.m,+p.v),ratio=(S.score[1]/S.path[1])**2,z=(+p.m).toFixed(2);
      return{big:[[f(t),'exact gradient for μ'],['± '+f(sd('score')),'typical error, height method',sd('score')>5],['± '+f(sd('path')),'typical error, slope method',sd('path')>5],[ratio<1e4?(ratio<10?ratio.toFixed(1):Math.round(ratio).toLocaleString())+'×':'over 10,000×','samples the height method needs for the same error']],
        tex:p.kind==='path'?String.raw`\nabla_\mu J\approx\frac1M\sum_j r'(\mu+\sigma\epsilon_j)\qquad\text{error}\approx\frac{${f(S.path[1])}}{\sqrt{${M}}}=${f(sd('path'))}`:String.raw`\nabla_\mu J\approx\frac1M\sum_j r(z_j)\,\frac{z_j-\mu}{\sigma^2}\qquad\text{error}\approx\frac{${f(S.score[1])}}{\sqrt{${M}}}=${f(sd('score'))}`,note:'The bars at the two ends also hold every estimate beyond ±50. Each row is scaled to its own tallest bar.'}},
    plotLabel:'100 steps of gradient ascent on μ, from here, one run each',
    plot(svg){chart(svg,{x:[0,100],y:[-2.4,2.4],xl:'steps',yl:'centre μ',series:[{pts:[[0,1.29],[100,1.29]],color:'light-dark(#8a7400,#e0bf2e)',label:'best μ',dash:1},{pts:runs[0].map((y,i)=>[i,y]),color:'currentColor',label:'height'},{pts:runs[1].map((y,i)=>[i,y]),color:'var(--red)',label:'slope'}]})}}}
noise.view={eye:[.2,3.7,6.6],look:[0,.35,.35]};
