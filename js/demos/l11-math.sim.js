// Small tools shared by the Lecture 11 and 12 demos: least squares, a real little neural network with Adam, and the bell curve.
// Cholesky factor of a symmetric positive definite matrix (array of rows).
export function chol(A){const n=A.length,L=Array.from({length:n},()=>new Float64Array(n));for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let s=A[i][j];for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];L[i][j]=i===j?Math.sqrt(Math.max(s,1e-12)):s/L[j][j]}return L}
export function solveL(L,b){const n=L.length,y=new Float64Array(n);for(let i=0;i<n;i++){let s=b[i];for(let k=0;k<i;k++)s-=L[i][k]*y[k];y[i]=s/L[i][i]}return y}
export function solveLT(L,b){const n=L.length,y=new Float64Array(n);for(let i=n-1;i>=0;i--){let s=b[i];for(let k=i+1;k<n;k++)s-=L[k][i]*y[k];y[i]=s/L[i][i]}return y}
// Ridge regression: minimize sum |w.x - y|^2 + reg |w|^2 for each column of Y. Returns the weights per output and the factor L of X'X + reg.
export function ridge(X,Y,reg){const m=X[0].length,o=Y[0].length,A=Array.from({length:m},(_,i)=>{const r=new Float64Array(m);r[i]=typeof reg==='number'?reg:reg[i];return r}),B=Array.from({length:o},()=>new Float64Array(m));
  X.forEach((x,n)=>{for(let i=0;i<m;i++){const v=x[i];if(!v)continue;const r=A[i];for(let j=0;j<=i;j++)r[j]+=v*x[j];for(let k=0;k<o;k++)B[k][i]+=v*Y[n][k]}});for(let i=0;i<m;i++)for(let j=i+1;j<m;j++)A[i][j]=A[j][i];
  const L=chol(A);return{W:B.map(b=>solveLT(L,solveL(L,b))),L}}
export const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
// chance that a standard normal draw is below x (Abramowitz and Stegun 7.1.26, error below 1e-7)
export function cdf(x){const t=1/(1+.3275911*Math.abs(x)/Math.SQRT2),e=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-x*x/2);return x<0?(1-e)/2:(1+e)/2}
export const pdf=x=>Math.exp(-x*x/2)/Math.sqrt(2*Math.PI);
// Fully connected network with tanh layers and a linear output, trained with Adam. sizes like [2,24,24,1].
export class MLP{
  constructor(sizes,u,gain=1){this.L=sizes.slice(1).map((o,l)=>{const i=sizes[l],w=new Float64Array(o*(i+1)),last=l===sizes.length-2,g=(last?1:gain)/Math.sqrt(i);for(let k=0;k<o;k++){for(let j=0;j<i;j++)w[k*(i+1)+j]=g*u.normal();w[k*(i+1)+i]=last?0:gain*(2*u()-1)}
      const z=()=>new Float64Array(w.length);return{i,o,w,g:z(),m:z(),v:z(),e:new Float64Array(i)}});this.t=0;this.H=this.tape()}
  // memory for one forward pass; ask for more than one tape to backpropagate through several uses of the same network
  tape(){return[null,...this.L.map(l=>new Float64Array(l.o))]}
  // forward pass. The last entry of the returned tape is the output (overwritten by the next run on the same tape)
  run(x,H=this.H){H[0]=x;const n=this.L.length;for(let l=0;l<n;l++){const{i,o,w}=this.L[l],h=H[l],y=H[l+1];for(let k=0,r=0;k<o;k++,r+=i+1){let s=w[r+i];for(let j=0;j<i;j++)s+=w[r+j]*h[j];y[k]=l===n-1?s:Math.tanh(s)}}return H}
  f(x){return this.run(x).at(-1).slice()}
  // add the gradient for output gradient d. Returns the gradient with respect to the input
  back(H,d){let e=d;for(let l=this.L.length-1;l>=0;l--){const{i,o,w,g,e:n}=this.L[l],h=H[l],y=H[l+1],last=l===this.L.length-1;n.fill(0);for(let k=0,r=0;k<o;k++,r+=i+1){const q=last?e[k]:e[k]*(1-y[k]*y[k]);if(!q)continue;g[r+i]+=q;for(let j=0;j<i;j++){g[r+j]+=q*h[j];n[j]+=q*w[r+j]}}e=n}return e}
  adam(lr,decay=0){const t=++this.t,a=1-.9**t,b=1-.999**t;for(const{w,g,m,v}of this.L)for(let i=0;i<w.length;i++){const q=g[i]+decay*w[i];m[i]=.9*m[i]+.1*q;v[i]=.999*v[i]+.001*q*q;w[i]-=lr*(m[i]/a)/(Math.sqrt(v[i]/b)+1e-8);g[i]=0}}
}
