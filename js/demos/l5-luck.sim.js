// 2026 extra: runs from preset starts. Win = +1, lose = -1. The policy picks the good move half the time.
export const WIN={easy:{good:.98,bad:.8},hard:{good:.2,bad:.02}},EASY=.7;
export function play(u){const start=u()<EASY?'easy':'hard',move=u()<.5?'good':'bad',R=u()<WIN[start][move]?1:-1;return{start,move,R}}
const ev=(s,m)=>2*WIN[s][m]-1;
export const VALUE={easy:(ev('easy','good')+ev('easy','bad'))/2,hard:(ev('hard','good')+ev('hard','bad'))/2};
export const MEAN=EASY*VALUE.easy+(1-EASY)*VALUE.hard;
export const base=(kind,start)=>kind==='none'?0:kind==='one'?MEAN:VALUE[start];
export const mult=(r,kind)=>r.R-base(kind,r.start);
// One logit t for "good move", p = sigmoid(t) = 1/2. grad log pi = +1/2 for the good move, -1/2 for the bad one.
export const push=(r,kind)=>(r.move==='good'?.5:-.5)*mult(r,kind);
export const TRUE=.25*(EASY*(ev('easy','good')-ev('easy','bad'))+(1-EASY)*(ev('hard','good')-ev('hard','bad')));
export function stats(kind,n,u){let m=0,q=0,gd=0,g=0,bu=0,b=0;for(let i=0;i<n;i++){const r=play(u),x=push(r,kind);m+=x/n;q+=x*x/n;if(r.move==='good'){g++;gd+=mult(r,kind)<0}else{b++;bu+=mult(r,kind)>0}}return{mean:m,sd:Math.sqrt(q-m*m),goodDown:gd/g,badUp:bu/b}}
export function wrongWay(kind,N,u,B=3000){let w=0;for(let i=0;i<B;i++){let s=0;for(let k=0;k<N;k++)s+=push(play(u),kind);w+=Math.abs(s)<1e-9?.5:s<0}return w/B} // a batch that cancels exactly counts as half
export const noise=(k,N)=>{let q=0;for(const s of['easy','hard'])for(const m of['good','bad']){const p=(s==='easy'?EASY:1-EASY)/2,w=WIN[s][m],b=base(k,s);q+=p*.25*(w*(1-b)**2+(1-w)*(1+b)**2)}return Math.sqrt((q-TRUE**2)/N)}; // exact spread of one batch's push
