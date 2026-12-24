// Checks every number that the Lecture 7 demos and pages state.
import {readFileSync} from 'fs';
import * as d from '../../js/demos/l7-dp.sim.js';
import * as f from '../../js/demos/l7-fqi.sim.js';
import * as x from '../../js/demos/l7-explore.sim.js';
import * as h from '../../js/demos/l7-theory.sim.js';
import * as a from '../../js/demos/l7-noactor.sim.js';
const R=readFileSync(new URL('../../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','');
const rng=new Function(R+';return rng')();
let ok=true;const t=(n,v,b)=>{ok&&=!!b;console.log(b?'ok  ':'FAIL',n,Array.isArray(v)?v.map(q=>typeof q==='number'?+q.toFixed(4):q).join(' '):typeof v==='number'?+v.toFixed(4):v)};
const near=(p,q,e)=>Math.abs(p-q)<=e;
// ---- clip 1: policy iteration and value iteration, as the demo runs them (tolerance .001) ----
{const g=.9,sl=.2,TOL=.001;let V=d.zeros(),pi=d.RANDOM(),n=0,rounds=0,ch;const first=()=>{const r=d.evaluate(V,pi,g,sl,TOL);V=r.V;n+=r.n;const p=d.improve(V,pi,g,sl);ch=p.filter((q,s)=>q!==pi[s]&&!d.isEnd(s)).length;pi=p;rounds++};first();
const bin=[14,7,22].map(s=>pi[s]);t('dp: after one improvement tiles near the bin go to the bin',bin.map(k=>d.MOVES[k]?.[2]),d.MOVES[pi[14]][2]==='front'&&d.MOVES[pi[22]][2]==='left');
while(ch)first();t('dp: 6 rounds, nothing changes in the last one',[rounds,n],rounds===6);const o=d.optimal(g,sl);t('dp: policy iteration ends at the best policy',0,pi.every((q,s)=>d.isEnd(s)||Math.abs(d.q(o.V,s,q,g,sl)-o.V[s])<2e-3));
const follow=s=>{let k=0;while(!d.isEnd(s)&&k++<40){const m=d.outcomes(s,pi[s],0)[0].n;s=m}return s};const go=Array.from({length:d.S},(_,s)=>s).filter(s=>!d.isEnd(s)).map(follow);t('dp: nearly every tile goes for the tray',go.filter(s=>s===6).length+'/'+go.length,go.filter(s=>s===6).length>=go.length-3);
let W=d.zeros(),k=0,settled,right;for(;k<60;){const r=d.viSweep(W,g,sl);W=r.V;k++;if(right==null&&Array.from({length:d.S},(_,s)=>s).every(s=>{if(d.isEnd(s))return true;const q=d.qs(W,s,g,sl);return Math.abs(d.q(o.V,s,q.indexOf(Math.max(...q)),g,sl)-o.V[s])<1e-6}))right=k;if(settled==null&&r.d<TOL)settled=k}
t('dp: values settle after 18 sweeps, moves are final after 9',[settled,right],settled===18&&right===9);
W=d.zeros();for(let i=0;i<3;i++)W=d.viSweep(W,g,0).V;t('dp: 3 sweeps carry a prize 3 tiles',[W[3],W[2]],W[3]>0&&W[2]===0);
const sw=q=>{const z=d.optimal(q,0);return d.MOVES[z.pi[14]][2]};t('dp: challenge, switch at gamma^7 = .3',[.3**(1/7),sw(.86),sw(.82)],near(.3**(1/7),.842,.001)&&sw(.86)!=='front'&&sw(.82)==='front');t('dp: 8 moves to the tray',d.optimal(.9,0).V[14],near(d.optimal(.9,0).V[14],.9**7,1e-9));t('page 1: 50^7',50**7/1e9,near(50**7/1e9,781,1))}
// ---- clip 2 ----
{const mk=(n,k)=>{const D=f.collect(n,rng(3)),F=new f.FQI(D,.9);for(let i=0;i<k;i++)F.step();return F},go=(n,k)=>{const F=mk(n,k);return[F.drive(f.START),f.reach(F),F]};
const D=f.collect(600,rng(3));let start=0,any=0;{let left=false;for(const q of D){if(q.t===0)left=q.x<0;if(q.end&&left)any++}}t('fqi: no recorded run goes from the left side to the tray',any,any===0);
const F0=mk(600,1);t('fqi: round 1 targets are the rewards',0,F0.y.every((y,i)=>y===D[i].r));const r5=go(600,5),r20=go(600,20),r100=go(100,20);t('fqi: round 5 not from the start yet, some other starts work',[r5[1]],!r5[0].ok&&r5[1]>.3&&r5[1]<.9);t('fqi: round 20 works',[r20[0].P.length-1,r20[1]],r20[0].ok&&r20[1]>.95);t('fqi: 100 moves fail',[r100[1]],!r100[0].ok&&r100[1]<.4);const top=[1,20,200].map(k=>{const F=mk(600,k);return Math.max(...f.weights(D,D.map(q=>[q.x,q.z]),F.C).flatMap(w=>[...F.q(w)]))}),sums=f.weights(D,D.map(q=>[q.x,q.z])).flat().map(w=>w.reduce((s,q,j)=>j%2?s+q:s,0));t('fqi: this fit is an average pulled toward 0, so no value ever passes the largest reward',[...top,Math.max(...sums)],top.every(q=>q<=1)&&sums.every(q=>q<1));const r100b=go(100,200);t('fqi: more rounds do not help',r100b[1],!r100b[0].ok);
const first=[...Array(20).keys()].find(k=>go(600,k)[0].ok);t('fqi: challenge, smallest K',first,first===9);t('page 2: numbers',[1+.9*5,.95],near(1+.9*5,5.5,1e-9))}
// ---- clip 3 ----
{const S=(k,p,n)=>x.success(k,p,.3,n,40,rng);const g4=S('greedy',0,4000),e5=S('eps',.5,4000),b1=S('boltz',.1,4000),b0=S('boltz',.01,4000);t('explore: share of trainings that find the tray, greedy / eps .5 / T .1 / T .01',[g4,e5,b1,b0],g4<.2&&e5>.9&&b1>.95&&b0<.2);
const one=(k,p)=>{const L=new x.Learner(rng(1));const E=[];let q=0;for(let i=0;i<4000;i++){const z=L.go(k,p,.3);if(z.end)E.push(z.r);else if(L.t===0)E.push(0)}return[L.greedy().r,E.slice(-30).reduce((u,v)=>u+v,0)/30]};
t('explore: the demo run, greedy',one('greedy',0),one('greedy',0)[0]===.2);t('explore: the demo run, eps .5 finds it but wastes moves',one('eps',.5),one('eps',.5)[0]===1&&one('eps',.5)[1]<.95);t('explore: the demo run, T .1',one('boltz',.1),one('boltz',.1)[0]===1&&one('boltz',.1)[1]>.95);t('explore: the demo run, T .01',one('boltz',.01),one('boltz',.01)[0]===.2);t('explore: exp(.1/.01)',Math.exp(10),near(Math.exp(10),20000,2500));
{const L=new x.Learner(rng(2)),E=[];for(let i=0;i<10000;i++){const z=L.go('eps',i<6000?.6:0,.3);if(i>8000&&z.end)E.push(z.r)}const m=E.reduce((u,v)=>u+v,0)/E.length;t('explore: challenge, high then low',m,m>.95)}
t('explore: rules',[...x.rule.eps([1,0,0,0],.1)],near(x.rule.eps([1,0,0,0],.1)[1],.0333,.0001)&&near(x.rule.eps([1,0,0,0],.1)[0],.9,1e-9));t('page 3: one update',2+.5*(1+.9*3-2),near(2+.5*(1+.9*3-2),2.85,1e-9))}
// ---- clip 4 ----
{const e=P=>h.maxnorm(P.at(-1).V);t('theory: factor 1.08 and 5/6',[h.factor(.9,2),h.factor(5/6,2)],near(h.factor(.9,2),1.08,1e-9)&&near(h.factor(5/6,2),1,1e-9));const T=h.roll([1,2],.9,2,'tab',12),F=h.roll([1,2],.9,2,'fit',12);t('theory: table ends at .56, fit at 5',[e(T),e(F)],near(e(T),2*.9**12,1e-9)&&near(e(T),.56,.01)&&near(e(F),5.04,.02));
const u=rng(7);let c=0,p=0,w=0;for(let i=0;i<4000;i++){const V=[u()*8-4,u()*8-4],Z=[u()*8-4,u()*8-4];if(h.maxnorm(h.B(V,.9),h.B(Z,.9))<=.9*h.maxnorm(V,Z)+1e-12)c++;if(h.l2(h.project(V,2),h.project(Z,2))<=h.l2(V,Z)+1e-12)p++;if(h.maxnorm(h.project(V,2),h.project(Z,2))>h.maxnorm(V,Z))w++}t('theory: backup shrinks the max norm, fit never grows the distance, but can grow the max norm',[c,p,w],c===4000&&p===4000&&w>0);
t('theory: safe features at gamma .95',[0,.5,.9,1,1.1,2,3].map(k=>h.factor(.95,k)),h.factor(.95,.9)<1&&h.factor(.95,2)>1);
// Same case, but the fit only counts the state the robot is in all the time (state 2): it converges.
let q=1;for(let i=0;i<200;i++)q=.9*2*q/2;t('theory: fit on state 2 only shrinks',q,q<1e-6);t('page 4: numbers',[10*.9**20,10*.99**20,1/.02],near(10*.9**20,1.216,.001)&&near(10*.99**20,8.18,.01)&&near(1/.02,50,1e-9))}
{// Contraction with a max over actions, on random problems.
const u=rng(11);let bad=0;for(let i=0;i<500;i++){const n=5,P=[0,1,2].map(()=>Array.from({length:n},()=>{const p=Array.from({length:n},()=>u()**4),z=p.reduce((s,v)=>s+v);return p.map(v=>v/z)})),r=[0,1,2].map(()=>Array.from({length:n},()=>u())),B=V=>V.map((_,s)=>Math.max(...[0,1,2].map(k=>r[k][s]+.9*P[k][s].reduce((m,p,j)=>m+p*V[j],0)))),V=Array.from({length:n},()=>u()*10),Z=V.map(()=>u()*10),m=(A,C)=>Math.max(...A.map((v,j)=>Math.abs(v-C[j])));if(m(B(V),B(Z))>.9*m(V,Z)+1e-9)bad++}t('page 4: the backup with a max is a contraction',bad,bad===0)}
// ---- 2026 ----
{const v=T=>{const Q=a.solve(T);return a.next(Q[18],T)},m=T=>a.steps(a.solve(T),T,18);t('noactor: values rise as the actor gets sharper',[v(.3),v(.1),v(0)],v(.3)<v(.1)&&v(.1)<v(0));t('noactor: start tile worth .9^7',v(0),near(v(0),.9**7,1e-9)&&near(v(0),.48,.005));t('noactor: challenge, moves at T 0, .03, .05, .1',[m(0),m(.03),m(.05),m(.1)],near(m(0),8,1e-6)&&m(.03)<10&&m(.05)>10);
const u=rng(5),D=a.buffer(2000,u),Q=a.fresh();for(let i=0;i<400;i++)a.learn(Q,D,0,u);t('noactor: 400 batches are enough',Math.max(...Q[18]),near(Math.max(...Q[18]),.9**7,.02));t('page x: .45',.9*(3-(.25+2.25)),near(.9*(3-2.5),.45,1e-9))}
process.exit(ok?0:1);
