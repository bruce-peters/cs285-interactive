// Lecture 14, 2026 page: Go-Explore. Remember every place, go back to one of them first, and only then explore.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ramp,ball} from '../kit.js';import {NX,NZ,N,START,FREE,WALL,wall,explorer,curve} from './l14-archive.sim.js';
const S=.4,GAP=200,MAX=6000,PACE=1500;
export default function archive(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(NX*S+.16,.05,NZ*S+.16),0x5d6263,[0,-.03,0]);fl.castShadow=false;const T=tiles(st,{nx:NX,nz:NZ,size:S,gap:.03}),at=s=>T.all[s],lines=st.group(),me=ball(st,[0,0,0],{color:C.ink,r:.11});
  for(const s of WALL)at(s).set({color:ramp(1,0x5b6266,0x5b6266),h:.2});const s0=st.label('start',[at(START).x+.1,.06,at(START).z-.33]);
  let A=null,p={},seed=2,left=0,hist=[],key='',way=[],ph=0,ref=new Map(),want=0;
  const reset=()=>{A=explorer(p.rule,+p.k,p.drive?'drive':'jump',rng(seed));hist=[[0,1/FREE]];left=0;way=[START];ph=0;lines.wipe();paint()};
  const one=()=>{A.round();hist.push([A.t,A.n/FREE])};
  const trace=()=>{lines.wipe();const r=A.last;if(!r)return;const f=(P,y,c,w,k)=>P.length>1&&st.line(P.map((s,i)=>[at(s).x+k,at(s).h+y+.0006*i,at(s).z+k]),{color:c,width:w,parent:lines});f(r.go,.03,C.ink,4,0);f(r.way,.05,C.red,3,.03);way=[...(p.drive?r.go:[r.from]),...r.way.slice(1)];ph=0};
  const paint=()=>{const c=Object.keys(A.path).map(Number),w=c.map(A.weight),W=Math.max(...w);for(let s=0;s<N;s++)if(!wall.has(s))at(s).set({color:ramp(0,C.yellow),h:.04,text:''});c.forEach((s,i)=>{const f=w[i]/W;at(s).set({color:ramp(.3+.7*f,C.yellow),h:.05+.22*f,text:A.seen[s]>999?'999+':String(A.seen[s])})})};
  const base=k=>{if(!ref.has(k))ref.set(k,[...curve('start',k,'jump',MAX,GAP,6,rng)].map((v,i)=>[i*GAP,v]));return ref.get(k)};
  const go=n=>()=>{key='';want=n;seed=2};
  return{
    controls:[{id:'rule',type:'choice',label:'Where each try begins',value:'start',options:[['start','From the start'],['any','Any known cell'],['rare','Rare cells first']]},{id:'k',label:'Random moves per try',min:5,max:60,step:5,value:10},{id:'drive',type:'toggle',label:'Must drive back',value:false},
      {id:'r1',type:'button',label:'1 try',run(){left=0;one();paint();trace()}},{id:'r10',type:'button',go:1,label:'3000 moves',run(){left+=3000}},{id:'new',type:'button',label:'New run',run(){seed++;want=0;key='';ui.set({})}}],
    steps:[
      {text:'A gripper (black ball) explores a maze from above. It starts in the corner and has no reward. Each try is 10 random moves from the start. Yellow cells are known, and the number says in how many tries they were seen. After 3000 moves it knows 19% of the maze.',set:{rule:'start',drive:false,k:10},run:go(3000)},
      {text:'Go-Explore keeps an <b>archive</b>: every cell it has reached, and the way there. A try now has two parts. First go back to a known cell (black line). Then explore from it (red line). Press <b>1 try</b> several times and follow the lines.',set:{rule:'any',drive:false,k:10},run:go(400)},
      {text:'The same 3000 moves, each try from any known cell. Now it knows over 80%. The start is no longer the only place where exploring can begin, so what it found stays found.',set:{rule:'any',drive:false,k:10},run:go(3000)},
      {text:'Which cell to go back to? Here the weight is $1/\\sqrt{\\text{seen}+1}$: high yellow tiles are picked more often. These are mostly at the edge of what is known. Over many runs it knows about 93% after 3000 moves, against 85% for picking any cell.',set:{rule:'rare',drive:false,k:10},run:go(3000)},
      {text:'So far it jumped back for free, which only a simulator can do. A real arm has to <b>drive</b> back, and those moves count too. The same rule now needs far more moves. This is where a policy for reaching goals comes in.',set:{rule:'rare',drive:true,k:10},run:go(3000)},
      {text:'Your turn. With driving back, know at least 90% within 6000 moves. Change the number of random moves per try. One run can be luck, so press <b>New run</b> and test it again. Why do longer tries help more here than with jumping?',set:{rule:'rare',drive:true,k:5},run:go(0)}],
    update(q){p=q;const k=[p.rule,p.drive,p.k].join();if(k!==key){const n=key===''?want:Math.min(MAX,Math.round(A.t/100)*100);key=k;reset();left=n}},
    frame(dt){if(left>0){const goal=A.t+Math.min(left,PACE*dt),t0=A.t;while(A.t<goal)one();left=Math.max(0,left-(A.t-t0));if(left<=0)left=0;paint();trace();ui.refresh()}
      const L=way.length-1;ph+=dt*Math.max(6,L/3);if(ph>L+6)ph=0;const i=Math.min(L,Math.floor(ph)),f=i<L?ph-i:0,a=at(way[i]),b=at(way[Math.min(L,i+1)]);me.position.set(a.x+(b.x-a.x)*f,Math.max(a.h,b.h)+.12,a.z+(b.z-a.z)*f)},
    live(){const c=Object.keys(A.path).map(Number),w=c.map(A.weight),W=w.reduce((a,b)=>a+b),i0=c.indexOf(START);let b=0;w.forEach((v,i)=>{if(v>w[b])b=i});const pc=v=>(100*v).toFixed(1)+'%',nn=A.seen;
      return{big:[[A.t.toLocaleString('en-US'),'moves used'],[Math.round(100*A.n/FREE)+'%','of the maze known',A.t>=2900&&A.n/FREE<.4],[A.rounds.toLocaleString('en-US'),'tries'],[pc(w[i0]/W),'chance that the next try begins at the start']],
        tex:p.rule==='rare'?String.raw`w(s)=\frac{1}{\surd\overline{\,n(s)+1\,}}:\quad\text{start }\frac{1}{\surd\overline{${nn[START]}+1}}=${w[i0].toFixed(3)}\qquad\text{rarest cell }\frac{1}{\surd\overline{${nn[c[b]]}+1}}=${w[b].toFixed(3)}`:p.rule==='any'?String.raw`w(s)=1\quad\Rightarrow\quad p(s)=\frac{1}{${A.n}}\ \text{for each of the ${A.n} known cells}`:String.raw`w(\text{start})=1,\quad w(\text{any other cell})=0`,note:''}},
    plotLabel:'Share of the maze that is known against moves used',
    plot(svg){const m=Math.max(MAX,Math.ceil(A.t/2000)*2000);chart(svg,{x:[0,m],y:[0,1],xl:'moves used',yl:'share of the maze that is known',series:[{pts:base(+p.k),color:'currentColor',label:'from the start',dash:1},{pts:hist.length>300?hist.filter((_,i)=>i%Math.ceil(hist.length/300)===0||i===hist.length-1):hist,color:'var(--red)',label:'this run'}]})}}}
archive.view={eye:[.8,5,4.1],look:[0,0,.12]};
