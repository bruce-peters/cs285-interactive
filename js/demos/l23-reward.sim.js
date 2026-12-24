// Lecture 23 clip 2, second demo. Value iteration finds the best policy for exactly the reward you wrote. 11 x 7 cells, moves always work.
// Reward: +10 in the tray (ends). 0 in the scrap bin (ends). -c per move. -m for entering a mug cell. +s for a move that gets closer to the tray,
// and with `back` also -s for a move that gets further away.
export const NX=11,NZ=7,START=[1,3],TRAY=[9,3],BIN=[1,6],G=.97,DIR=[[1,0],[-1,0],[0,-1],[0,1]];
export const mug=(i,j)=>i===5&&j>=2&&j<=4;
const id=(i,j)=>j*NX+i,inside=(i,j)=>i>=0&&j>=0&&i<NX&&j<NZ,eq=(a,b)=>a[0]===b[0]&&a[1]===b[1],dist=(i,j)=>Math.abs(i-TRAY[0])+Math.abs(j-TRAY[1]);
export function step(i,j,a,o){const x=i+DIR[a][0],y=j+DIR[a][1];if(!inside(x,y))return null;const d=dist(i,j)-dist(x,y),n=[x,y];return{n,r:-o.c-(mug(x,y)?o.m:0)+(d>0?o.s:o.back?-o.s:0)+(eq(n,TRAY)?10:0),end:eq(n,TRAY)||eq(n,BIN)}}
export function solve(o){let V=new Float64Array(NX*NZ);const end=s=>s===id(...TRAY)||s===id(...BIN);for(let k=0;k<600;k++){let d=0;const W=V.slice();for(let j=0;j<NZ;j++)for(let i=0;i<NX;i++){const s=id(i,j);if(end(s))continue;let b=-1e9;for(let a=0;a<4;a++){const t=step(i,j,a,o);if(t)b=Math.max(b,t.r+(t.end?0:G*V[id(...t.n)]))}W[s]=b;d=Math.max(d,Math.abs(b-V[s]))}V=W;if(d<1e-8)break}return V}
export function run(V,o,max=40){let s=START,ret=0,g=1,hit=false;const path=[s];for(let k=0;k<max;k++){let b=-1e9,B=null;for(let a=0;a<4;a++){const t=step(...s,a,o);if(!t)continue;const q=t.r+(t.end?0:G*V[id(...t.n)]);if(q>b+1e-9){b=q;B=t}}ret+=g*B.r;g*=G;s=B.n;path.push(s);hit||=mug(...s);if(B.end)return{path,ret,hit,kind:eq(s,BIN)?'bin':hit?'mug':'clean'}}return{path,ret,hit,kind:'loop'}}
// The reward that three fixed behaviours would collect, for comparison.
const go=(moves,o)=>{let s=START,g=1,r=0;for(const a of moves){const t=step(...s,a,o);r+=g*t.r;g*=G;s=t.n;if(t.end)break}return r};
export const CLEAN=[0,0,0,2,2,0,0,3,3,0,0,0],THROUGH=[0,0,0,0,0,0,0,0],TOBIN=[3,3,3];
export const scores=o=>({clean:go(CLEAN,o),mug:go(THROUGH,o),bin:go(TOBIN,o),loop:go([...CLEAN.slice(0,11),...Array(600).fill(0).map((_,k)=>k%2?3:2)],o)});
