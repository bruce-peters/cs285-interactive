// Checks the numbers and statements of the Lecture 14 demos and text by running the same algorithms the demos run.
import {readFileSync} from 'fs';
const rng=new Function(readFileSync(new URL('../../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+';return rng')();
const D='../../js/demos/',[I,K,M,Z,X]=await Promise.all(['info','skew','smm','diayn','archive'].map(n=>import(D+`l14-${n}.sim.js`)));
let ok=true;const t=(n,v,b)=>{ok&&=!!b;console.log(b?'ok  ':'FAIL',n,Array.isArray(v)?v.join(' '):v)},near=(a,b,e)=>Math.abs(a-b)<=e,f=(v,d=2)=>+v.toFixed(d),L2=Math.log2;
// ---- clip 1: entropy and mutual information ----
{const g=(p,n,v=.2)=>I.info(p,n,I.weights(v)),a=g('open',0),b=g('open',4),c=g('corner',0),d=g('pocket',0),e=g('open',0,.95);
t('info: open table, no bumps, log2 5 bits',f(a.I),near(a.I,L2(5),1e-9)&&near(a.Hsa,0,1e-9));
t('info: 4 bumps, entropy up to 5.52 and control down to about 1',[f(b.Hs),f(b.Hsa),f(b.I)],near(b.Hs,5.52,.005)&&near(b.I,1,.03));
t('info: corner 1.37, narrow slot 0.72',[f(c.I),f(d.I)],near(c.I,1.37,.005)&&near(d.I,.72,.005));t('info: right in 95% of moves gives 0.39',f(e.I),near(e.I,.39,.005));
const h=[...Array(31).keys()].filter(n=>{const i=g('open',n);return i.Hs>5.5&&i.I<.2}),s=g('open',2);t('info: the challenge can be solved, the start is no solution',h,h.length>3&&!(s.Hs>5.5&&s.I<.2));
// the exact numbers against sampled runs
const u=rng(9),n=60000,J=new Map(),pa=I.weights(.2);for(let i=0;i<n;i++){const{a,P}=I.run('open',4,pa,u),q=a+','+P.at(-1);J.set(q,(J.get(q)||0)+1/n)}const px=new Map(),py=new Map();for(const[q,v]of J){const[x,y]=q.split(',');px.set(x,(px.get(x)||0)+v);py.set(y,(py.get(y)||0)+v)}let mi=0;for(const[q,v]of J){const[x,y]=q.split(',');mi+=v*L2(v/px.get(x)/py.get(y))}
t('info: 60,000 sampled moves give the same mutual information',[f(mi,3),f(b.I,3)],near(mi,b.I,.012));
const H=p=>-p.reduce((s,v)=>s+(v?v*L2(v):0),0);t('text: 1/2 1/4 1/8 1/8 is 1.75 bits, worth 3.4 places',[H([.5,.25,.125,.125]),f(2**1.75)],H([.5,.25,.125,.125])===1.75&&near(2**1.75,3.4,.05));
t('text: 90/10 gives 0.47 left and 0.53 of control',[f(H([.9,.1])),f(1-H([.9,.1]))],near(H([.9,.1]),.47,.005));t('quiz: pushes 1/4 1/4 1/2',H([.25,.25,.5]),H([.25,.25,.5])===1.5);t('quiz: six pushes, two alike',f(H([1/6,1/6,1/6,1/6,1/3])),near(H([1/6,1/6,1/6,1/6,1/3]),2.25,.005));t('quiz: log2 25 and 40',[f(L2(25),1),f(L2(40),1)],f(L2(25),1)===4.6&&f(L2(40),1)===5.3)}
// ---- clip 2: Skew-Fit ----
{const go=(al,cm,k=40,seed=1)=>{const A=K.skewfit(rng(seed)),h=[K.H(A.p)];let first=0;for(let i=1;i<=k;i++){A.round(al,cm/18.5);h.push(K.H(A.p));if(!first&&h[i]-K.leftover(A.p,cm/18.5)>5)first=i}return{A,h,H:h[k],I:h[k]-K.leftover(A.p,cm/18.5),first}};
const a=go(0,2),b=go(-1,2),c=go(-.5,2),d=go(-1,10);{const A=K.skewfit(rng(1));for(let i=0;i<40;i++)A.round(0,2/18.5);const h=K.H(A.p);A.fit(-1);t('skew: the same dots, weighted, give 6.5 bits',[f(h),f(K.H(A.p))],f(h,1)===5.4&&f(K.H(A.p),1)===6.5)}
t('skew: largest entropy is 8.6 bits',f(K.UNI,1),f(K.UNI,1)===8.6);t('skew: no skew stays at 5.4 bits after 40 rounds',f(a.H),f(a.H,1)===5.4);t('skew: alpha -1 is almost at the maximum',f(b.H),b.H>8.5);t('skew: alpha -0.5 is at 7.6 after 40 rounds',f(c.H),f(c.H,1)===7.6);
t('skew: an arm that misses by 10 cm: even goals, only 1.5 bits',[f(d.H),f(d.I)],d.H>8.5&&near(d.I,1.5,.06));t('skew: other seeds behave the same way',[2,3,4].map(s=>[go(0,2,40,s).H,go(-.5,2,40,s).H,go(-1,2,40,s).H].map(v=>f(v,1)).join('/')),[2,3,4].every(s=>go(0,2,40,s).H<6.2&&go(-1,2,40,s).H>8.2));
t('skew: challenge, more than 5 bits, reached and at different speeds',[go(-1,2).first,go(-1,1).first,go(-.25,4).first],go(-1,1).first>0&&go(-1,1).first<go(-1,2).first&&go(-.25,4).first===0);
const s=[0,-.5,-1].map(al=>{const x=80*.8**al,y=20*.2**al;return x/(x+y)});t('text: shares of A for alpha 0, -0.5, -1',s.map(v=>f(v)),near(s[0],.8,1e-9)&&near(s[1],.67,.005)&&near(s[2],.5,1e-9));t('text: weights 89, 45, 100, 100',[80*.8**-.5,20*.2**-.5,80/.8,20/.2].map(v=>f(v,1)),near(80*.8**-.5,89,.5)&&near(20*.2**-.5,45,.5));
// entropy goes up for every alpha in [-1, 0), for random distributions, and down for +0.5
const u=rng(4);let up=true,dn=true;for(let i=0;i<300;i++){const p=[...Array(8)].map(()=>u()**3+1e-4),S=p.reduce((a,b)=>a+b),h=al=>{const q=p.map(v=>(v/S)**(1+al)),T=q.reduce((a,b)=>a+b);return-q.reduce((s,v)=>s+v/T*L2(v/T),0)};for(const al of[-1,-.75,-.5,-.25,-.05])up&&=h(al)>h(0)-1e-12;dn&&=h(.5)<h(0)}t('text: any alpha in [-1,0) raises the entropy, +0.5 lowers it',[up,dn],up&&dn);
t('quiz: 384 cells, 5 goals, 20 s',f(384*5*20/3600,1),K.N===384&&f(384*5*20/3600,1)===10.7)}
// ---- clip 3: state marginal matching ----
{const go=(all,more,k,seed=3)=>{const G=M.game(rng(seed)),p=M.target(more);let first=0,low=9;for(let i=1;i<=k;i++){G.round(all,p);const v=M.KL(G.mix,p);low=Math.min(low,v);if(!first&&v<.1)first=i}return{G,p,kl:M.KL(G.mix,p),last:M.KL(G.last,p),first,low,min:Math.min(...M.FREE.map(s=>G.mix[s]/p[s])),right:M.FREE.filter(s=>s%11>7).reduce((a,s)=>a+G.mix[s],0)}};
const a=go(false,1,60),b=go(true,1,60);t('smm: newest policy only: stuck near 1 bit, right room nearly empty',[f(a.kl),f(a.right)],near(a.kl,1,.08)&&a.right<.06);t('smm: all states: 0.06 bits, every cell at least 40%',[f(b.kl),f(b.min)],near(b.kl,.06,.006)&&b.min>=.4);t('smm: the newest policy alone is far off',f(b.last),b.last>2);
t('smm: more rounds do not help the wrong loop',[f(go(false,1,400).kl),f(go(false,1,400,8).kl)],go(false,1,400).kl>.8&&go(false,1,400,8).kl>.6);t('smm: the wrong loop never gets below 0.5 bits for any target',[1,2,3,4,5,6,7,8].map(m=>f(go(false,m,200).low)),[1,2,3,4,5,6,7,8].every(m=>go(false,m,200).low>.5));t('smm: 5 times the right room is slower',[f(go(true,5,60).kl),go(true,5,300).first],go(true,5,60).kl>b.kl&&go(true,5,300).first>go(true,1,300).first);t('smm: challenge, 0.1 bits needs about 50 rounds',go(true,1,300).first,near(go(true,1,300).first,51,3));
// planning is right: no random path collects more reward
const u=rng(6),r=Float64Array.from({length:M.N},()=>u()),B=M.best(r,rng(1)),sum=P=>P.slice(1).reduce((s,q)=>s+r[q],0);let mx=0;const wall=new Set(M.WALLS);for(let i=0;i<20000;i++){let s=M.START,v=0;for(let k=0;k<M.T;k++){const[dx,dz]=M.MOVES[Math.floor(u()*5)],x=s%11+dx,z=(s/11|0)+dz,q=z*11+x;if(x>=0&&z>=0&&x<11&&z<7&&!wall.has(q))s=q;v+=r[s]}mx=Math.max(mx,v)}t('smm: the planner beats 20,000 random paths',[f(sum(B.path)),f(mx)],sum(B.path)>=mx);
// the slip on the slide: KL to uniform is log N - H
const p=b.G.mix,U=M.target(1);t('text: KL(p||U) = log N - H(p)',[f(M.KL(p,U),4),f(L2(M.F)-M.H(p),4)],near(M.KL(p,U),L2(M.F)-M.H(p),1e-9))}
t('quiz: ln .25, KL of 4 of 16, weld view',[f(Math.log(.25),3),L2(16)-L2(4),100*2/50],near(Math.log(.25),-1.386,.001)&&2/50===.04);
// ---- clip 4: DIAYN ----
{const go=(k,al,s,n,seed=1)=>{const A=Z.diayn(k,rng(seed));for(let i=0;i<n;i++)A.round(al,s);return A};const a=go(6,.2,'pos',20),b=go(6,.2,'side',20),c=go(6,4,'pos',20),z=go(6,.2,'pos',0);
t('diayn: untrained skills are near a blind guess',[f(z.mi),f(z.acc)],z.mi<.1&&z.acc<.3);t('diayn: about 2.5 of 2.58 bits after 20 rounds',[f(a.mi),f(a.acc)],near(a.mi,2.5,.06)&&near(L2(6),2.58,.006));t('diayn: seeing only left to right gives less',f(b.mi),b.mi<a.mi-.3);t('diayn: very random skills separate slowly',f(c.mi),c.mi<1.4);
const ds=a.runs.map(R=>R.reduce((v,P)=>{const e=P.at(-1);return v+Math.abs(e%13-6)+Math.abs((e/13|0)-4)},0)/R.length);t('diayn: most skills end 3 or 4 cells from the start',ds.map(v=>f(v,1)),ds.filter(v=>v>2.4&&v<4.6).length>=4&&Math.max(...ds)<6);
const e=[8,9,10].map(k=>2**go(k,.2,'pos',30).mi),g=[6,8,10].map(k=>2**go(k,.2,'side',30).mi);t('diayn: challenge, 7.5 skills need 9 or 10 and the full position',[...e.map(v=>f(v,1)),'|',...g.map(v=>f(v,1))],e[0]<7.5&&Math.max(e[1],e[2])>7.5&&g.every(v=>v<6.5));
t('diayn: other seeds',[2,3].map(s=>f(go(6,.2,'pos',20,s).mi)),[2,3].every(s=>go(6,.2,'pos',20,s).mi>2.3))}
t('quiz: ln .5 - ln 1/8',f(Math.log(.5)+Math.log(8),3),near(Math.log(4),1.386,.001));
// ---- 2026 page: Go-Explore ----
{const run=(rule,back,k,m,seed=2)=>{const A=X.explorer(rule,k,back,rng(seed));while(A.t<m)A.round();return A},s=A=>A.n/X.FREE,av=(rule,back,k,m)=>[...X.curve(rule,k,back,m,1000,30,rng)].at(-1);
t('archive: from the start, 3000 moves give 19%',f(s(run('start','jump',10,3000))),near(s(run('start','jump',10,3000)),.19,.006));t('archive: any known cell gives over 80%',f(s(run('any','jump',10,3000))),s(run('any','jump',10,3000))>.8);
const a=av('rare','jump',10,3000),b=av('any','jump',10,3000);t('archive: over 30 runs, rare first beats any cell',[f(a),f(b)],a>b+.05&&near(a,.93,.015)&&near(b,.85,.015));
const c=av('rare','drive',10,3000),d=['5','20','40','60'].map(k=>av('rare','drive',+k,6000));t('archive: driving back needs far more moves',[f(c),f(a)],c<a-.2);t('archive: with driving, longer tries help on average',d.map(v=>f(v)),d[3]>d[0]+.05);
const w=[5,10,20,30,40,50,60].filter(k=>[2,3,4,5].some(q=>s(run('rare','drive',k,6000,q))>=.9));t('archive: challenge can be solved, k = 5 with the first run cannot',w,w.length>1&&s(run('rare','drive',5,6000))<.9);
const A=run('rare','jump',10,9000);t('archive: every stored way is a real path from the start',A.n,Object.entries(A.path).every(([c,P])=>P[0]===X.START&&P.at(-1)==c&&P.slice(1).every((q,i)=>[0,1,2,3].some(m=>X.step(P[i],m)===q))));
t('quiz: weights 99 and 3 seen',(1/2)/(1/10),(1/2)/(1/10)===5)}
process.exit(ok?0:1);
