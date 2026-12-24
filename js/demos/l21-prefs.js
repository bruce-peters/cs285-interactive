// Lecture 21 clip 2: fit a reward model to comparisons, push the policy towards it, and watch the true reward turn around.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp} from '../kit.js';
import {NX,NZ,at,base,ask,fit,reward,TRUE,optimise,sample,sig,truth} from './l21-prefs.sim.js';
export const NS=[25,50,100,200,500,1000],BS=[10,5,3,2,1,.7,.5,.3,.2,.1,.05];
const X=u=>(u-.5)*3.9,Z=v=>.95-v*2.75,CAP=1.35,Y=r=>Math.max(-.57,Math.min(CAP,.42*Math.asinh(r))); // squeezed, so that 2 and 8 both fit in the picture
export default function prefs(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(4.6,.06,3.7),0xc6caca,[0,-.62,-.4]);fl.castShadow=false;
  const sf=surface(st,{x:[X(0),X(1)],z:[Z(1),Z(0)],n:48,opacity:.93}),g=st.group(),q=st.group();
  st.label('longer answers →',[X(.5),-.5,Z(0)+.42]);st.label('sounds more sure ↗',[X(1)+.25,-.5,Z(.5)]);const lb=st.label('answers before RL',[0,0,0]),lp=st.label('answers after RL',[0,0,0]),ls=st.label('',[X(.12),1.1,Z(1)]);
  let D=[],w=null,r=null,o=null,sig0='',extra=0,curve=null,u=null,p={};
  const cell=k=>{const[a,b]=at(k);return[a,b]},h=(R,a,b)=>{const f=a*(NX-1),e=b*(NZ-1),i=Math.min(NX-2,Math.floor(f)),j=Math.min(NZ-2,Math.floor(e)),s=f-i,t=e-j,v=(i,j)=>R[j*NX+i];return(1-s)*(1-t)*v(i,j)+s*(1-t)*v(i+1,j)+(1-s)*t*v(i,j+1)+s*t*v(i+1,j+1)};
  const refit=()=>{w=fit(D);r=reward(w);curve=BS.map(b=>[b,optimise(r,b)])};
  const dots=(P,color,n,seed,R,rad)=>{const s=rng(seed),j=.5/(NX-1),G=new THREE.InstancedMesh(new THREE.SphereGeometry(rad,10,8),new THREE.MeshStandardMaterial({color}),n),M=new THREE.Matrix4();for(let i=0;i<n;i++){const[a,b]=cell(sample(P,s)),x=Math.max(0,Math.min(1,a+(s()-.5)*2*j)),z=Math.max(0,Math.min(1,b+(s()-.5)*2*j));G.setMatrixAt(i,M.makeTranslation(X(x),Y(h(R,x,z))+rad*.8,Z(z)))}G.castShadow=true;g.add(G)};
  const mean=P=>{let a=0,b=0;P.forEach((v,k)=>{const[x,y]=at(k);a+=v*x;b+=v*y});return[a,b]};
  const paint=()=>{const S=p.show==='true'?TRUE:r;g.children.forEach(c=>c.dispose?.());g.wipe();sf.set((x,z)=>Y(h(S,Math.max(0,Math.min(1,x/3.9+.5)),Math.max(0,Math.min(1,(.95-z)/2.75)))),(x,z,y)=>ramp((y+.55)/(CAP+.55),p.show==='true'?C.yellow:C.red));
    dots(base,C.ink,60,4,S,.03);const after=o.kl>.05;if(after)dots(o.p,p.show==='true'?C.red:C.yellow,60,6,S,.045);lp.on=after;const m=mean(o.p),b=mean(base);lb.pos.set(X(0)-.12,Y(h(S,0,b[1]))+.3,Z(b[1])+.2);lp.pos.set(X(m[0])+(m[0]<.8?.7:p.show==='true'?.1:-.75),Y(h(S,...m))+(m[0]>.8&&p.show==='true'?.5:.26),Z(m[1]));ls.text(p.show==='true'?'what people really like':'what the reward model thinks')};
  return{
    controls:[{id:'show',type:'choice',label:'Surface shows',value:'learned',options:[['learned','Reward model'],['true','What people really like']]},{id:'n',label:'Comparisons by people',min:0,max:NS.length-1,step:1,value:3,fmt:v=>NS[v]},{id:'b',label:'Weight of the KL, β',min:0,max:BS.length-1,step:1,value:0,fmt:v=>BS[v]},
      {id:'more',type:'button',go:1,label:'Compare 100 more',run(){D=[...D,...ask(o.p,100,u,base)];extra++;refit();o=optimise(r,BS[+p.b]);paint();ui.refresh()}}],
    steps:[
      {text:'One question, thousands of possible answers. Each dot is an answer: how long it is (left to right) and how sure it sounds (front to back). Black dots: what the model writes before RL, short and careful. People saw 200 pairs of these and picked the better one. The red surface is the reward model fitted to their picks.',set:{show:'learned',n:3,b:0}},
      {text:'Lower $\\beta$ and the policy climbs the red surface (yellow dots). At $\\beta=0.3$ the reward model says the answers got better, and people would agree: both rewards went up.',set:{show:'learned',n:3,b:7}},
      {text:'Keep pushing: $\\beta=0.1$. The reward model is thrilled. All answers are now as long and as sure as possible. No person ever compared an answer like that, so the surface there is a guess.',set:{show:'learned',n:3,b:9}},
      {text:'Here is what people really like. The hill has a top in the middle, and the policy ran past it into the far corner. This is <b>overoptimisation</b>: in the chart, the learned reward keeps rising while the true one falls. With other random comparisons, 7 in 10 runs also ended worse than before RL.',set:{show:'true',n:3,b:9}},
      {text:'One cure: ask people again, about the answers you get <i>now</i>. Press <b>Compare 100 more</b> once. The surface drops in the far corner, and the same $\\beta$ now gives good answers. Press a few more times.',set:{show:'learned',n:3,b:9}},
      {text:'Your turn. With 200 comparisons and no new ones, find the $\\beta$ with the best true reward. Then try 1,000 comparisons of the old kind. Do they protect you at $\\beta=0.1$?',set:{show:'true',n:3,b:4}}],
    update(v,ch){p=v;const s=v.n+'';if(s!==sig0||!ch||ch&&('n'in ch)||!w){sig0=s;extra=0;u=rng(51);D=ask(base,NS[+v.n],rng(1));refit()}o=optimise(r,BS[+v.b]);paint()},
    live(v){const b=BS[+v.b],f=x=>x.toFixed(2),[i,j]=D[0],a=h(r,...at(i)),c=h(r,...at(j));return{big:[[f(o.learned),'learned reward, average (0 = before RL)'],[f(o.true),'true reward, average',o.true<0],[f(o.kl),'KL from the model before RL',o.kl>10],[D.length.toLocaleString(),'comparisons by people'+(extra?`, ${extra*100} of them new`:'')]],
      tex:String.raw`\max_\theta\;\mathbb E[r_\psi]-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_\beta)=${f(o.learned)}-${b}\times${f(o.kl)}=${f(o.learned-b*o.kl)}`,
      note:`First pair: the person took the answer that now scores ${f(a)} over one with ${f(c)}. The model gives that choice a chance of σ(${f(a-c)}) = ${f(sig(a-c))}.`}},
    plotLabel:'Average reward against the push from the reward model (1/β)',
    plot(svg,v){const L=b=>Math.log10(1/b);chart(svg,{x:[-1,1.31],y:[-2.5,9],xl:'log₁₀(1/β)',yl:'reward',mark:L(BS[+v.b]),series:[{pts:curve.map(([b,q])=>[L(b),q.learned]),color:'var(--red)',label:'learned'},{pts:curve.map(([b,q])=>[L(b),q.true]),color:'light-dark(#8a7400,#e0bf2e)',label:'true'}]})}}}
prefs.view={eye:[-1.6,3.5,4.9],look:[.1,.1,-.2]};
