// Lecture 14, clip 1: how much control does the gripper have over where it ends? Entropy and mutual information, computed exactly.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ramp,ball} from '../kit.js';import {NX,NZ,N,PLACE,NAMES,info,weights,run} from './l14-info.sim.js';
const S=.52,MAX=30,ARROW=['→','←','↑','↓','stay'];
export default function infoDemo(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(NX*S+.16,.05,NZ*S+.16),0x5d6263,[0,-.03,0]);fl.castShadow=false;
  const T=tiles(st,{nx:NX,nz:NZ,size:S,gap:.03}),lb=st.label('start',[0,0,0]),me=ball(st,[0,0,0],{color:C.ink,r:.11}),ring=st.mesh(new THREE.TorusGeometry(.17,.02,10,36),C.ink);ring.rotation.x=-Math.PI/2;
  let p={},r=null,key='',place='',u=rng(5),curve=[],path=[],t=0;const at=s=>T.all[s],top=s=>[at(s).x,at(s).h,at(s).z];
  const go=()=>{path=run(p.place,+p.bumps,weights(+p.fav),u).P;t=0};
  const paint=()=>{const v=p.view==='all'?r.m:r.cond[+p.view],W=PLACE[p.place].walls;for(let s=0;s<N;s++)if(W.includes(s))at(s).set({color:ramp(1,0x5b6266,0x5b6266),h:.5,text:''});else{const q=v[s];at(s).set({color:ramp(Math.min(1,Math.sqrt(q)*1.35),C.red),h:.05+1.25*Math.sqrt(q)*.8,text:q>=.005?Math.round(q*100)+'%':'',ink:q>.24?'#fff':'#111'})}
    const[x,y,z]=top(PLACE[p.place].s);ring.position.set(x,y+.02,z);lb.pos.set(x+(p.place==='corner'?-.5:0),y+.02,z+(p.place==='corner'?.12:.36))};
  return{
    controls:[{id:'place',type:'choice',label:'Where the gripper starts',value:'open',options:[['open','Open table'],['corner','Corner'],['pocket','Narrow slot']]},{id:'view',type:'choice',label:'Which moves to show',value:'all',options:[['all','All moves'],...NAMES.map((n,i)=>[String(i),ARROW[i]])]},
      {id:'bumps',label:'Random bumps after the move',min:0,max:MAX,step:1,value:0},{id:'fav',label:'How often it picks “right”',min:.2,max:1,step:.05,value:.2,fmt:v=>Math.round(v*100)+'%'}],
    steps:[
      {text:'The black ball is a gripper, seen on a grid. It picks one of five moves: two cells right, left, back or front, or stay. Red tiles show how often it ends there. Here the end tells you exactly which move it picked, so it controls $\\log_2 5=2.32$ bits.',set:{place:'open',bumps:0,fav:.2,view:'all'}},
      {text:'Now the table is bumped 4 times after the move, one cell at a time. The gripper ends in many more places, so $\\mathcal H(s\')$ goes <b>up</b> to 5.52 bits. But the mutual information falls to about 1 bit. More places does not mean more control.',set:{place:'open',bumps:4,fav:.2,view:'all'}},
      {text:'Look at the move “right” alone. The spread of this cloud is $\\mathcal H(s\'|a)$: what stays open although you know the move. Switch between the arrows. The more the five clouds overlap, the less control there is.',set:{place:'open',bumps:4,fav:.2,view:'0'}},
      {text:'In a corner, left, back and stay all end in the same place. No bumps here, and still only 1.37 bits. In the narrow slot it is 0.72. Rewarding this number pushes a robot away from places where it is stuck.',set:{place:'corner',bumps:0,fav:.2,view:'all'}},
      {text:'Control also needs variety. This robot picks “right” 95% of the time. You can guess the end before it moves, so its choice carries only 0.39 bits. This is why skills are picked with equal chance in clip 4.',set:{place:'open',bumps:0,fav:.95,view:'all'}},
      {text:'Your turn. Build a robot that ends almost anywhere, with $\\mathcal H(s\')$ above 5.5 bits, but controls less than 0.2 bits. What would such a robot look like in your lab? Which of the two numbers would you want to reward?',set:{place:'open',bumps:2,fav:.2,view:'all'}}],
    update(q){p=q;r=info(p.place,+p.bumps,weights(+p.fav));const k=[p.place,p.bumps,p.fav].join();if(k!==key){key=k;const pa=weights(+p.fav);curve=[];for(let n=0;n<=MAX;n+=n<6?1:2){const i=info(p.place,n,pa);curve.push([n,i.Hs,i.Hsa])}go()}paint()},
    frame(dt){t+=dt;const L=path.length-1,A=.45,B=.16; // the two cells of the move are slow, bumps are quick
      const dur=i=>i<2?A:B;let i=0,x=t-.5;while(i<L&&x>dur(i)){x-=dur(i);i++}if(i>=L&&x>1.1)return go();
      const a=top(path[Math.min(i,L)]),b=top(path[Math.min(i+1,L)]),f=i<L?Math.max(0,Math.min(1,x/dur(i))):0;me.position.set(a[0]+(b[0]-a[0])*f,Math.max(a[1],a[1]+(b[1]-a[1])*f)+.11+(i<2?.12*Math.sin(Math.PI*f)*(path[i]!==path[i+1]):.02),a[2]+(b[2]-a[2])*f)},
    live(){const f=x=>x.toFixed(2);return{big:[[f(r.Hs),"entropy of where it ends, H(s')"],[f(r.Hsa),"still open once you know the move, H(s'|a)"],[f(r.I)+' bits','mutual information: the control it has',r.I<.5],[(2**r.I).toFixed(1),'moves you could tell apart, 2 to the I']],
      tex:String.raw`\mathcal I(s';a)=\mathcal H(s')-\mathcal H(s'\mid a)=${f(r.Hs)}-${f(r.Hsa)}=${f(r.I)}\text{ bits}`,note:''}},
    plotLabel:'Both entropies against the number of bumps. The gap between them is the mutual information',
    plot(svg){chart(svg,{x:[0,MAX],y:[0,6],xl:'random bumps',yl:'bits. The gap between the lines is the control',mark:+p.bumps,series:[{pts:curve.map(c=>[c[0],c[1]]),color:'var(--red)',label:"H(s')"},{pts:curve.map(c=>[c[0],c[2]]),color:'currentColor',label:"H(s'|a)"}]})}}}
infoDemo.view={eye:[.9,5,4.7],look:[0,.05,.1]};
