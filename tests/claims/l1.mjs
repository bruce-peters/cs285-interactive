// Checks the numbers and claims in the Lecture 1 demos.
import {readFileSync} from 'fs';
const R=readFileSync(new URL('../../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','');const rng=new Function(R+'return rng')();
const A=await import('../../js/demos/l1-attempts.sim.js'),C=await import('../../js/demos/l1-credit.sim.js'),S=await import('../../js/demos/l1-stitch.sim.js'),P=await import('../../js/demos/l1-search.sim.js');
let ok=true;const t=(n,v,b)=>{ok&&=b;console.log(b?'ok  ':'FAIL',n,v)};
// clip 1
const pick=(n,e,c)=>{const s=A.attempts(n,e,c,rng(13)),b=A.best(s.S,s.N,rng(4));return{v:A.truth(A.X(b),c),k:s.S[b],n:s.N[b]}};
{const a=A.mean(A.labels(14,rng(2)));t('clip 1: the average label is near the middle, and a bad spot',[a.toFixed(2),A.truth(a,.5).toFixed(2)],Math.abs(a-A.LABEL)<.1&&A.truth(a,.5)<.3)}
{const a=pick(8,.2,.5),b=pick(150,.2,.5),c=pick(150,0,.5),d=pick(5,.05,-.6);t('clip 1: 8 attempts: trusts a bad spot, 1 of 1',[a.k,a.n,a.v.toFixed(2)],a.k===1&&a.n===1&&a.v<.4);t('clip 1: 150 attempts: near the best',b.v.toFixed(2),b.v>.9);t('clip 1: no random tries: stuck on a mediocre spot',c.v.toFixed(2),c.v>.35&&c.v<.65);t('clip 1: challenge not solved at the start',d.v.toFixed(2),d.v<.85);
 let best=null;for(const e of[.1,.2,.3,.4,.5])for(let n=1;n<=200;n++)if(pick(n,e,-.6).v>.85&&(!best||n<best[1]))best=[e,n];t('clip 1: challenge has a solution',best,!!best)}
{const y=A.curve(0,.5,200,120,rng(3)),z=A.curve(.2,.5,200,120,rng(3));t('clip 1: average curves, no random tries stays behind',[y[200].toFixed(2),z[200].toFixed(2)],y[200]<.8&&z[200]>.88)}
// clip 2
const cr=(n,T,l)=>{const q=C.credit(C.runs(200,T,2,l,rng(79)),T,n);return[C.top(q),q[C.top(q)]]};
{const a=cr(6,8,.3),b=cr(60,8,.3),c=cr(20,8,.7);t('clip 2: 6 runs point at the wrong step',a,a[0]!==2);t('clip 2: 60 runs point at step 3',b,b[0]===2);t('clip 2: 70% luck, 20 runs, wrong step wins',c,c[0]!==2)}
{const y=C.right(8,2,.7,rng(5)),z=C.right(12,2,.5,rng(5)),n=C.GRID[z.findIndex(v=>v>=.95)];t('clip 2: more runs fix it slowly',y.map(v=>v.toFixed(2)).join(' '),y[4]<.6&&y.at(-1)>.95);t('clip 2: challenge, 95% needs about',n,n>=30&&n<=80);
 const big=C.credit(C.runs(40000,8,2,.3,rng(1)),8);t('clip 2: true credit is 1 - luck, and 0 elsewhere',big.map(v=>v.toFixed(2)).join(' '),Math.abs(big[2]-.7)<.03&&big.every((v,i)=>i===2||Math.abs(v)<.03))}
// clip 3
for(const b of[4,10,19]){const D=S.data(true,b,rng(2)),N=S.table(D);t(`clip 3: ${b} of 20: copy reaches the goal b/20 of the time`,S.copyChance(N).toFixed(3),Math.abs(S.copyChance(N)-b/20)<1e-9);t('clip 3: no recorded run links start and goal',D.filter(d=>d[0]===S.START&&d.at(-1)===S.GOAL).length,!D.some(d=>d[0]===S.START&&d.at(-1)===S.GOAL))}
{const N=S.table(S.data(true,4,rng(2))),good=k=>S.bestRun(N,S.sweep(N,k)).at(-1)===S.GOAL,ks=[...Array(13).keys()].filter(good);t('clip 3: smallest number of sweeps that works',ks[0],ks[0]>4&&ks[0]<=8&&ks.length===13-ks[0]);t('clip 3: at the smallest k the route works while the start still has value 0',ks[0],ks[0]===7&&!S.sweep(N,7)[S.START]&&S.sweep(N,8)[S.START]>0);const V=S.sweep(N,12);t('clip 3: value of the start is 0.9^7, 8 moves',[V[S.START].toFixed(3),S.bestRun(N,V).length-1],Math.abs(V[S.START]-.9**7)<1e-9&&S.bestRun(N,V).length===9);
 const M=S.table(S.data(false,4,rng(2)));t('clip 3: no crossing, no route',S.bestRun(M,S.sweep(M,40)).at(-1),S.bestRun(M,S.sweep(M,40)).at(-1)!==S.GOAL&&S.copyChance(M)===0)}
// 2026 page
const cm=18.5,one=(n,m,g=[.6,1])=>{const D=P.collect(n,rng(3)),f=P.fit(D),s=m?P.search(f,g,m,rng(8)):{v:P.copy(D,g)};return[cm*P.dist(P.land(s.v),g),cm*(s.hope??0),cm*Math.min(...D.map(d=>P.dist(d.q,g)))]},avg=(n,m)=>cm*P.miss(n,m,rng(9),8);
{const a=one(10,0),b=one(10,100),c=one(3,300),d=one(200,3),f=v=>v.map(x=>x.toFixed(1)).join('/');t('2026: model + search lands closer than any recorded push',f(b),b[0]<b[2]&&b[0]<a[0]/2);t('2026: 3 pushes: expected miss is much smaller than the real one',f(c),c[0]>1.6*c[1]);t('2026: 200 pushes, 3 plans: expected miss is right, plan is bad',f(d),Math.abs(d[0]-d[1])<1&&d[0]>12);
 const g=[30,100,300].map(m=>avg(3,m));t('2026: with 3 pushes more search stops helping',g.map(v=>v.toFixed(1)),Math.min(...g)>7);t('2026: challenge: under 4 cm is possible with few pushes',[avg(6,10),avg(6,100)].map(v=>v.toFixed(1)),avg(6,10)>4&&avg(6,100)<4)}
process.exit(ok?0:1);
