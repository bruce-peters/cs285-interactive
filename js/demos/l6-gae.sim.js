// Grip quality goes from 0 to 10. Every step pays quality/10 plus noise. Quality drifts up and down by chance and is pulled back toward 5.
// Right now quality is 5 and the policy re-grips half the time: that costs 0.5 now and adds 2 to the quality. Everything here is about that one choice.
export const L=10,G=.95,K=.5,NOISE=.15,S0=5,COST=.5,JUMP=2,P=.5,H=100;
export const NS=[1,2,3,5,8,12,20,35,H],LS=[0,.3,.5,.7,.8,.9,.95,.98,1];
// The policy only faces this choice once, so after the first step the value depends on quality alone, and it is exactly a straight line.
const slope=.1/(1-G*(1-2*K/L)),mid=.5/(1-G);
export const V=s=>mid+slope*(s-5);
const after=(s)=>s+2*K*(5-s)/L; // expected quality one step later
const q=a=>.1*S0-(a?COST:0)+G*V(after(S0+(a?JUMP:0)));
export const exact={q1:q(1),q0:q(0),grad:P*(1-P)*(q(1)-q(0)),v0:P*q(1)+(1-P)*q(0)};
// Each run gives one gradient sample (a-P)*A_hat for every n and every lambda. A half trained critic is too flat:
// V_hat(s) = mid + (1-c)(V(s)-mid). Its error is -c*slope*(s-5), linear in c, so that part is stored apart.
export function rollouts(R,u){const kn=NS.length,kl=LS.length,make=n=>Array.from({length:n},()=>[new Float64Array(R),new Float64Array(R)]),n_=make(kn),l_=make(kl),g0=new Float64Array(kl),g1=new Float64Array(kl),c=new Float64Array(kl),err=s=>-slope*(s-5);
  for(let i=0;i<R;i++){const a=u()<P?1:0,w=a-P;let s=S0,sum=0,d=1,k=0;g0.fill(0);g1.fill(0);c.fill(1);
    for(let t=0;t<H;t++){let r=.1*s+NOISE*u.normal(),n=s;if(!t&&a){r-=COST;n+=JUMP}const x=u();if(x<K*(L-n)/L)n++;else if(x<K)n--;
      const v=t?V(s):exact.v0,del=r+G*V(n)-v,e=G*err(n)-(t?err(s):0);
      for(let j=0;j<kl;j++)if(c[j]>1e-6){g0[j]+=c[j]*del;g1[j]+=c[j]*e;c[j]*=G*LS[j]}
      sum+=d*r;d*=G;s=n;if(t+1===NS[k]){n_[k][0][i]=w*(sum+d*V(s)-exact.v0);n_[k][1][i]=w*d*err(s);k++}}
    for(let j=0;j<kl;j++){l_[j][0][i]=w*g0[j];l_[j][1][i]=w*g1[j]}}
  return{R,n:n_,l:l_}}
// Bias, spread of an average over a batch of B runs, and total error, for one column.
export function stats([b,e],c,B){const n=b.length;let m=0,v=0;for(let i=0;i<n;i++)m+=(b[i]+c*e[i])/n;for(let i=0;i<n;i++)v+=(b[i]+c*e[i]-m)**2/n;const bias=m-exact.grad,sd=Math.sqrt(v/B);return{mean:m,bias,sd,rms:Math.hypot(bias,sd)}}
export const dots=([b,e],c,B,k)=>Array.from({length:k},(_,j)=>{let m=0;for(let i=0;i<B;i++){const q=(j*B+i)%b.length;m+=(b[q]+c*e[q])/B}return m});
