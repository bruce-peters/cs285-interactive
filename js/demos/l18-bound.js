// Lecture 18 clip 2: the bound as a landscape over q's centre and width, under a flat ceiling at log p(x). The gap to the ceiling is the KL.
import {THREE,C} from '../stage.js';import {surface,ramp,ball} from '../kit.js';
import {N,elbo,parts,logPx,posterior,climb,best} from './l18-bound.sim.js';
const MR=2.4,LO=Math.log(.12),HI=Math.log(1.3),X=m=>m*1.08,Z=v=>1.05-2.6*(Math.log(v)-LO)/(HI-LO),ZI=z=>Math.exp(LO+(1.05-z)/2.6*(HI-LO)),DROP=7,TOP=1.75;
export default function bound(st,ui){
  const land=surface(st,{x:[X(-MR),X(MR)],z:[Z(1.3),Z(.12)],n:70}),ceil=st.mesh(new THREE.BoxGeometry(X(MR)*2,.012,2.6),C.ink,[0,TOP,(Z(1.3)+Z(.12))/2],{transparent:true,opacity:.13,depthWrite:false});ceil.receiveShadow=false;
  const fl=st.mesh(new THREE.BoxGeometry(5.7,.05,4.3),0xc6caca,[0,-.05,.35]);fl.castShadow=false;
  const b=ball(st,[0,0,0],{r:.085,color:C.yellow}),lb=st.label('q is here',[0,0,0]),lc=st.label('ceiling: log p(x)',[X(-1.75),TOP+.04,Z(1.3)]),lk=st.label('gap = KL',[0,0,0]);
  const g=st.group(),gap=st.group(),trail=st.group(),ZF=1.95;st.label('tilt z, and centre of q →',[0,.02,2.42]);st.label('wide q',[X(-2.35),.25,Z(1.1)]);st.label('narrow q',[X(-2.35),.25,Z(.14)]);
  const lp=st.label('p(z|x), true answer',[0,0,0]),lq=st.label('q(z), our guess',[0,0,0]);
  const zs=Array.from({length:161},(_,i)=>-MR+2*MR*i/160);
  const curt=(f,color,op,z,w)=>{const s=new THREE.Shape();s.moveTo(X(-MR),0);zs.forEach(q=>s.lineTo(X(q),f(q)));s.lineTo(X(MR),0);const m=new THREE.Mesh(new THREE.ShapeGeometry(s),new THREE.MeshBasicMaterial({color,transparent:true,opacity:op,side:THREE.DoubleSide,depthWrite:false}));m.position.z=z;g.add(m);st.line(zs.map(q=>[X(q),f(q),z]),{color,width:w,parent:g})};
  let run=0,L=0,sig='',lpx=0,tr=[],cur={};
  const h=v=>TOP*Math.max(0,1+(v-lpx)/DROP);
  return{
    controls:[{id:'x',type:'choice',label:'What the camera saw',value:'1',options:[['1','Top has dropped: x = 1'],['0','Top has not dropped: x = 0']]},{id:'m',label:'Centre of q, μ',min:-2.2,max:2.2,step:.01,value:.4,fmt:v=>(+v).toFixed(2)},{id:'v',label:'Width of q, σ',min:.12,max:1.3,step:.01,value:.6,fmt:v=>(+v).toFixed(2)},
      {id:'s',label:'Decoder noise (part of θ)',min:.2,max:.6,step:.02,value:.3,fmt:v=>(+v).toFixed(2)},{id:'go',type:'button',go:1,label:'Climb the bound',run(){run=140;tr=[[cur.m,cur.v]]}}],
    steps:[
      {text:'A peg leans by a hidden tilt $z$: minus is left, plus is right. The camera only sees that its top dropped by $x=1$, so both leans explain it: the black curve in front has two humps. The red curve is our guess $q$. The landscape shows the bound for every $q$ we could pick.',set:{x:'1',m:.4,v:.6,s:.3}},
      {text:'The sheet above is $\\log p(x)$, and no $q$ gets through it. The yellow line from the ball up to the sheet is the KL between $q$ and the true answer. Move the two sliders. The bound and the KL change, and their sum never does.',set:{x:'1',m:.9,v:.4,s:.3}},
      {text:'Make $q$ very narrow on top of a hump. The fit term is about as good as it gets, but the bound is far from its best, because the entropy $\\mathcal H(q)$ is very low. That term keeps $q$ from shrinking to a single point.',set:{x:'1',m:1.3,v:.12,s:.3}},
      {text:'Press <b>Climb the bound</b>. Gradient ascent moves $\\mu$ and $\\sigma$ up to a peak over one hump. It stops about 0.7 below the sheet. One bell cannot cover two humps, so it settles for one. Then set $\\mu$ to −0.4 and climb again.',set:{x:'1',m:.4,v:.6,s:.3}},
      {text:'Now the top has not dropped, so the peg is upright and the true answer has one hump. Climb: the ball almost touches the sheet. When $q$ can match the true answer, the bound is nearly the real $\\log p(x)$.',set:{x:'0',m:1.2,v:.3,s:.3}},
      {text:'Your turn. Lower the decoder noise to 0.20 without touching $q$: the gap grows, because the true answer got sharper and $q$ is now stale. That is why training alternates. Get the gap back under 0.75, by hand or by climbing.',set:{x:'1',m:1.29,v:.23,s:.3}}],
    update(p,ch){const x=+p.x,s=+p.s,m=+p.m,v=+p.v;cur={x,s,m,v};const k=x+','+s;if(k!==sig){sig=k;lpx=logPx(x,s);land.set((a,z)=>h(elbo(x,a/1.08,ZI(z),s)),(a,z,y)=>ramp(Math.max(0,y/TOP*1.25-.25),C.red));trail.wipe();tr=[];if(ch&&!('m'in ch))run=0}
      if(ch&&('m'in ch)&&!ch.auto){run=0;tr=[];trail.wipe()}
      L=elbo(x,m,v,s);g.wipe();gap.wipe();const f=.52;curt(q=>f*posterior(x,q,s,lpx),C.ink,.3,ZF,3);curt(q=>Math.min(1.75,f*N(q,m,v)),C.red,.3,ZF+.12,3.5);
      const y=h(L);b.position.set(X(m),y+.06,Z(v));lb.pos.set(X(m)+.6,y-.02,Z(v)+.12);if(TOP-y>.03)st.line([[X(m),y+.1,Z(v)],[X(m),TOP,Z(v)]],{color:C.yellow,width:7,parent:gap});lk.pos.set(X(m)+.62,(y+TOP)/2+.14,Z(v));
      const pk=x>0?-Math.sqrt(2):0;lp.pos.set(X(pk)-(x>0?.35:.9),f*posterior(x,pk,s,lpx)+.16,ZF);lq.pos.set(X(m)+.55,Math.min(1.6,f*N(m,m,v))*.55+.1,ZF+.12)},
    frame(){if(run<=0)return;run--;let{x,m,v,s}=cur;for(let i=0;i<2;i++)[m,v]=climb(x,m,v,s);v=Math.max(.12,Math.min(1.3,v));if(Math.hypot(m-cur.m,v-cur.v)<1e-5){run=0;return}
      tr.push([m,v]);trail.wipe();st.line(tr.map(([a,c])=>[X(a),h(elbo(x,a,c,s))+.03,Z(c)]),{color:C.ink,width:3,parent:trail});ui.set({m,v,auto:1})},
    live(p){const x=+p.x,s=+p.s,q=parts(x,+p.m,+p.v,s),l=q.fit+q.H,f=a=>(Math.abs(a)<.005?0:a).toFixed(2),br=a=>a<0?`(${f(a)})`:f(a);
      return{big:[[f(l),'the bound 𝓛'],[f(lpx-l),'KL: the gap to the sheet',lpx-l>1],[f(lpx),'log p(x): the sheet'],[f(q.H),'entropy of q',q.H<-.5]],
        tex:String.raw`\begin{aligned}\mathcal L&=\underbrace{\mathbb E_q[\log p(x|z)+\log p(z)]}_{${f(q.fit)}}+\underbrace{\mathcal H(q)}_{${f(q.H)}}=${f(l)}\\ \log p(x)&=\mathcal L+D_{\mathrm{KL}}(q\,\|\,p(z|x))=${br(l)}+${f(lpx-l)}=${f(lpx)}\end{aligned}`}}}}
export {best};
bound.view={eye:[-.5,4,6.9],look:[0,.5,.45]};
