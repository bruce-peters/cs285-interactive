// Lecture 21 clip 3. A bot at a tool bench: ask a question, or hand over one of 4 tools. The person wants one of them and sometimes mumbles.
// State = everything said so far. Order does not matter here, so counts of the answers are enough: [long, short, dark, light].
export const P0=[.4,.3,.2,.1],TOOLS=[[0,0],[1,0],[0,1],[1,1]],WRONG=.1,MAX=6; // tool = [0 long 1 short, 0 dark 1 light]
export const ACTS=['ask length','ask colour','give 1','give 2','give 3','give 4'];
export const S0=[0,0,0,0],key=s=>s.join(''),turns=s=>s[0]+s[1]+s[2]+s[3];
export function belief(s){const w=P0.map((p,i)=>p*[0,1].reduce((m,q)=>{const a=TOOLS[i][q],yes=s[2*q+a],no=s[2*q+1-a];return m*(1-WRONG)**yes*WRONG**no},1)),z=w.reduce((a,b)=>a+b);return w.map(v=>v/z)}
export const next=(s,q,ans)=>{const t=s.slice();t[2*q+ans]++;return t};
const pAns=(b,q)=>b.reduce((m,p,i)=>m+p*(TOOLS[i][q]===1?1-WRONG:WRONG),0); // chance that the answer is number 1
// exact values, planning over all future answers; look: how many steps ahead count (1 = only this turn)
export function exact(cost){const M=new Map(),V=s=>Math.max(...Q(s)),Q=s=>{const k=key(s);if(M.has(k))return M.get(k);const b=belief(s),q=[0,1].map(j=>{if(turns(s)>=MAX)return-cost;const p=pAns(b,j);return-cost+p*V(next(s,j,1))+(1-p)*V(next(s,j,0))});const r=[...q,...b];M.set(k,r);return r};return{Q,V}}
// Logged dialogues of an old scripted bot: half the time it asks something at random, otherwise it hands over a tool, popular ones more often.
export function logs(n,u,ask=.55){const D=[];for(let e=0;e<n;e++){let r=u(),want=0;while(want<3&&(r-=P0[want])>0)want++;let s=S0;for(;;){if(u()<ask&&turns(s)<MAX){const q=u()<.5?0:1,a=u()<WRONG?1-TOOLS[want][q]:TOOLS[want][q],t=next(s,q,a);D.push([s,q,null,t]);s=t}else{let g=0,x=u();while(g<3&&(x-=P0[g])>0)g++;D.push([s,2+g,g===want?1:0,null]);break}}}return D}
// Q-learning on the log until it stops changing, one table entry per (state, action). Only actions seen in the log count in the max.
// care > 0: take care / sqrt(times seen) off every value, a simple stand-in for CQL's push on actions with little data.
export function learn(D,cost,look=99,care=0){const M=new Map();for(const[s,a,r,t]of D){const k=key(s);if(!M.has(k))M.set(k,{s,n:Array(6).fill(0),x:Array.from({length:6},()=>[]),q:Array(6).fill(null)});const o=M.get(k);o.n[a]++;o.x[a].push(t?key(t):r)}
  for(const o of[...M.values()].sort((a,b)=>turns(b.s)-turns(a.s)))o.q=o.x.map((x,a)=>!x.length?null:x.reduce((m,v)=>m+(a<2?-cost+(look>1&&M.has(v)?Math.max(...M.get(v).q.filter(z=>z!=null)):0):v),0)/x.length-care/Math.sqrt(x.length));
  return{Q:s=>M.get(key(s))?.q??Array(6).fill(null),n:s=>M.get(key(s))?.n??Array(6).fill(0),size:M.size}}
export const pick=q=>{let b=-1;q.forEach((v,i)=>{if(v!=null&&(b<0||v>q[b]+1e-12))b=i});return b<0?2:b}; // nothing known: hand over the popular tool
// true average outcome of a policy: reward, share of right tools, questions asked
export function score(pol,cost){const go=s=>{const b=belief(s);let a=pol(s);if(a<2&&turns(s)>=MAX)a=2+b.indexOf(Math.max(...b));if(a>=2)return[b[a-2],b[a-2],0];const p=pAns(b,a),x=go(next(s,a,1)),y=go(next(s,a,0));return[-cost+p*x[0]+(1-p)*y[0],p*x[1]+(1-p)*y[1],1+p*x[2]+(1-p)*y[2]]};return go(S0)}
