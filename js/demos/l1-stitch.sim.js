// Two kinds of recorded runs on a 9 x 6 table. Kind A leaves the start and ends at the wrong place. Kind B starts elsewhere and ends at the goal.
export const NX=9,NZ=6,id=(i,j)=>j*NX+i,START=id(0,5),GOAL=id(8,5),WRONG=id(8,0),OTHER=id(0,0),GAMMA=.9;
const walk=(...p)=>{const o=[id(...p[0])];for(let k=1;k<p.length;k++){let[i,j]=p[k-1];const[I,J]=p[k];while(i!==I||j!==J){i+=Math.sign(I-i);j+=Math.sign(J-j);o.push(id(i,j))}}return o};
// cross: the two kinds meet in the middle. Otherwise each stays on its own side.
export function data(cross,b,u,n=20){const D=[];for(let r=0;r<n;r++){const B=r<b,m=1+Math.floor(u()*2);D.push(cross?(B?walk([0,0],[1,m],[3,3],[5,3],[7,4],[8,5]):walk([0,5],[1,5-m],[3,3],[5,3],[7,1],[8,0])):(B?walk([0,0],[2,0],[7,0],[8,1],[8,5]):walk([0,5],[1,5-m],[3,4],[5,3],[6,3],[6,5])))}return D}
// next[s] = {s': how often this move was recorded}
export function table(D){const N={};for(const p of D)for(let t=0;t<p.length-1;t++){const a=N[p[t]]??={};a[p[t+1]]=(a[p[t+1]]??0)+1}return N}
// Copying: at each cell repeat a recorded move, as often as it was recorded. Exact chance of ending at the goal.
export function copyChance(N,s=START){let p={[s]:1},g=0;for(let t=0;t<40;t++){const q={};for(const c in p){if(+c===GOAL){g+=p[c];continue}const a=N[c];if(!a)continue;const z=Object.values(a).reduce((x,y)=>x+y);for(const m in a)q[m]=(q[m]??0)+p[c]*a[m]/z}p=q}return g}
export function copyRun(N,u,s=START){const o=[s];for(let t=0;t<40&&s!==GOAL&&N[s];t++){const a=Object.entries(N[s]),z=a.reduce((x,y)=>x+y[1],0);let r=u()*z,m=a[0][0];for(const[k,c]of a)if((r-=c)<0){m=k;break}o.push(s=+m)}return o}
// Optimizing: V(s) = max over recorded moves of reward + 0.9 V(s'). Reward 1 for arriving at the goal. k sweeps over the whole table.
export function sweep(N,k){let V={};for(let i=0;i<k;i++){const W={};for(const s in N)if(+s!==GOAL)W[s]=Math.max(...Object.keys(N[s]).map(m=>+m===GOAL?1:GAMMA*(V[m]??0)));V=W}return V}
export function bestRun(N,V,s=START){const o=[s];for(let t=0;t<40&&s!==GOAL&&N[s];t++){let m=null,b=0;for(const k of Object.keys(N[s])){const v=+k===GOAL?1:GAMMA*(V[k]??0);if(v>b+1e-12){b=v;m=+k}}if(m==null)break;o.push(s=m)}return o}
