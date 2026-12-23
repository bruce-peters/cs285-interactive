// Count-based exploration on a small grid. The arm moves its gripper one cell at a time. A prize ends the episode.
// Q-learning on r+ = r + beta*B(N(s')), with replay, so old transitions are re-scored with today's counts.
// opt: untried actions start at the most bonus they could ever earn, beta*B(1)/(1-gamma). Without this, tried actions look better than untried ones.
export const NX=11,NZ=7,WALLS=[[3,0],[3,1],[3,2],[3,3],[3,4],[7,2],[7,3],[7,4],[7,5],[7,6]],START=[0,0],GOAL=[10,6],SMALL=[2,6],PAY=.1;
const wall=new Set(WALLS.map(([x,z])=>z*NX+x)),MOVE=[[1,0],[-1,0],[0,1],[0,-1]];
export const id=(x,z)=>z*NX+x,cells=NX*NZ-WALLS.length,isWall=s=>wall.has(s);
export const step=(s,a)=>{const x=s%NX+MOVE[a][0],z=(s/NX|0)+MOVE[a][1];return x<0||z<0||x>=NX||z>=NZ||wall.has(id(x,z))?s:id(x,z)};
export const FORM={ucb:(N,n)=>Math.sqrt(2*Math.log(Math.max(2,n))/N),mbie:N=>Math.sqrt(1/N),beb:N=>1/N};
export function agent({beta=1,form='mbie',eps=.1,g=.95,H=60,opt=true},u){const Q=new Float64Array(NX*NZ*4),N=new Uint32Array(NX*NZ),B=FORM[form],D=[],big=id(...GOAL),tiny=id(...SMALL);if(opt)Q.fill(beta*B(1,2)/(1-g));let s=id(...START),t=0;N[s]=1;
  const v=s=>Math.max(Q[s*4],Q[s*4+1],Q[s*4+2],Q[s*4+3]);
  const A={Q,N,t:0,s,seen:1,found:0,hits:0,small:0,bonus:s=>beta*B(Math.max(1,N[s]),A.t),v,
    learn(i){const[s,a,q]=D[i],done=q===big||q===tiny;Q[s*4+a]+=.5*((q===big?1:q===tiny?PAY:0)+A.bonus(q)+(done?0:g*v(q))-Q[s*4+a])},
    act(){A.t++;t++;let a=0;const s=A.s;if(u()<eps)a=Math.floor(u()*4);else{let m=-1e9,c=0;for(let k=0;k<4;k++){const q=Q[s*4+k];if(q>m+1e-12){m=q;c=1;a=k}else if(q>=m-1e-12&&u()<1/++c)a=k}}
      const q=step(s,a);if(!N[q]++)A.seen++;D.push([s,a,q]);A.learn(D.length-1);for(let k=0;k<16;k++)A.learn(Math.floor(u()*D.length));
      const goal=q===big;if(goal){A.hits++;A.found||=A.t}if(q===tiny)A.small++;const reset=goal||q===tiny||t>=H;A.s=reset?id(...START):q;if(reset){t=0;N[A.s]++}return{from:s,to:q,reset}}};return A}
