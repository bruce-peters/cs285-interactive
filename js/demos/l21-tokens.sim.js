// Lecture 21, 2026 page. A tiny language model that answers with two tokens, a and b, each a digit. Prompt: "Give two digits that add up to 7."
// p(a, b) = p(a) p(b | a) with one logit per case, so all 100 answers can be listed and everything below is exact.
export const V=10,SUM=7,right=(a,b)=>a+b===SUM;
const softmax=l=>{const m=Math.max(...l),e=l.map(x=>Math.exp(x-m)),z=e.reduce((a,b)=>a+b);return e.map(x=>x/z)};
// "pre-trained": likes some digits more than others and has a rough idea of adding
const REF={a:[.2,1.0,1.7,2.4,1.6,1.1,.6,.2,.3,-.3],b:Array.from({length:V},(_,a)=>Array.from({length:V},(_,b)=>-.42*Math.abs(a+b-SUM)+.5*Math.sin(3*a+5*b)))};
export const fresh=()=>({a:REF.a.slice(),b:REF.b.map(r=>r.slice())});
export const probs=m=>{const pa=softmax(m.a),pb=m.b.map(softmax);return{pa,pb,p:pa.map((x,i)=>pb[i].map(y=>x*y))}};
export const REFP=probs(REF);
const draw=(p,u)=>{let r=u(),i=0;while(i<p.length-1&&(r-=p[i])>0)i++;return i};
// one update from K sampled answers. base: 0 none, 1 subtract the group mean. beta: weight of the KL to the reference model. free: points every answer gets.
export function update(m,{K,lr,base,beta,free=0},u){const P=probs(m),S=[];for(let k=0;k<K;k++){const a=draw(P.pa,u),b=draw(P.pb[a],u);S.push([a,b,free+(right(a,b)?1:0)-beta*(Math.log(P.p[a][b])-Math.log(REFP.p[a][b]))])}
  const mean=base?S.reduce((s,x)=>s+x[2],0)/K:0,ga=Array(V).fill(0),gb=Array.from({length:V},()=>null);
  for(const[a,b,r]of S){const A=(r-mean)/K;for(let i=0;i<V;i++)ga[i]+=A*((i===a)-P.pa[i]);gb[a]??=Array(V).fill(0);for(let i=0;i<V;i++)gb[a][i]+=A*((i===b)-P.pb[a][i])}
  for(let i=0;i<V;i++){m.a[i]+=lr*ga[i];if(gb[i])for(let j=0;j<V;j++)m.b[i][j]+=lr*gb[i][j]}return S}
export function stats(m){const{p}=probs(m);let acc=0,kl=0,h=0;for(let a=0;a<V;a++)for(let b=0;b<V;b++){const q=p[a][b];if(right(a,b))acc+=q;if(q>1e-300)kl+=q*Math.log(q/REFP.p[a][b])}for(let a=0;a<=SUM;a++){const q=p[a][SUM-a]/acc;if(q>1e-300)h-=q*Math.log(q)}return{acc,kl,kinds:Math.exp(h)}}
// spread of the gradient from one group, measured on n fresh groups (root of the summed variances over all logits)
export function noise(m,o,u,n=300){const g=[];for(let i=0;i<n;i++){const c={a:m.a.slice(),b:m.b.map(r=>r.slice())};update(c,{...o,lr:1},u);g.push([...c.a.map((v,j)=>v-m.a[j]),...c.b.flatMap((r,k)=>r.map((v,j)=>v-m.b[k][j]))])}const d=g[0].length;let s=0;for(let j=0;j<d;j++){const q=g.reduce((t,x)=>t+x[j],0)/n;s+=g.reduce((t,x)=>t+(x[j]-q)**2,0)/n}return Math.sqrt(s)}
