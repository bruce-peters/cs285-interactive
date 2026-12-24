// Go-Explore on a small maze. The archive holds, for every cell seen, the shortest known way to it and how often it was seen while exploring.
// Loop: choose a cell from the archive, go there, take k random moves, add what was found.
export const NX=13,NZ=9,N=NX*NZ,MOVES=[[1,0],[-1,0],[0,1],[0,-1]];
const MAP=['............S','.###########.','.#.........#.','.#.#######.#.','.#.#.....#.#.','.#.#.###.#.#.','.#.#...#.#.#.','.#.#####.#.#.','.........#...'].map(r=>r.split(''));
export const WALL=[...Array(N).keys()].filter(s=>MAP[s/NX|0][s%NX]==='#'),wall=new Set(WALL),START=12,FREE=N-WALL.length;
export const step=(s,a)=>{const x=s%NX+MOVES[a][0],z=(s/NX|0)+MOVES[a][1],q=z*NX+x;return x<0||z<0||x>=NX||z>=NZ||wall.has(q)?s:q};
// rule: 'start' always from the start, 'any' every known cell equally often, 'rare' weight 1/sqrt(seen+1)
// back: 'jump' puts the simulator back in that state for free, 'drive' replays the known way and pays for its moves
export function explorer(rule,k,back,u){const A={t:0,path:{[START]:[START]},seen:new Uint32Array(N),n:1,rounds:0,last:null};A.seen[START]=1;
  A.weight=s=>rule==='start'?(s===START?1:0):rule==='any'?1:1/Math.sqrt(A.seen[s]+1);
  A.pick=()=>{const c=Object.keys(A.path).map(Number),w=c.map(A.weight),W=w.reduce((a,b)=>a+b);let r=u()*W,i=0;while(i<c.length-1&&(r-=w[i])>=0)i++;return{s:c[i],p:w[i]/W}};
  A.round=()=>{const c=A.pick(),go=A.path[c.s],way=[c.s],now=new Set([c.s]);let s=c.s;if(back==='drive')A.t+=go.length-1;for(let i=0;i<k;i++){s=step(s,Math.floor(u()*4));A.t++;way.push(s);now.add(s);
      const len=go.length+way.length-1;if(!A.path[s]||A.path[s].length>len){if(!A.path[s])A.n++;A.path[s]=[...go,...way.slice(1)]}}
    now.forEach(q=>A.seen[q]++);A.rounds++;A.last={from:c.s,p:c.p,go,way};return A.last};return A}
// share of cells known after every `gap` moves, average of n runs
export function curve(rule,k,back,max,gap,n,rng){const c=new Float64Array(max/gap+1);for(let i=0;i<n;i++){const A=explorer(rule,k,back,rng(500+i));let j=0;while(j<c.length){while(j<c.length&&A.t>=j*gap)c[j++]+=A.n/FREE/n;A.round()}}return c}
