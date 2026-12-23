// Buttons with meters. Pressing button i shows y = theta_i + noise. The model keeps a Gaussian belief N(mu, v) over each theta_i and knows each noise level.
// bonus 'error': squared prediction error. 'gain': KL(new belief || old belief), the information gained from this one reading.
export const kl=(m1,v1,m0,v0)=>.5*(v1/v0+(m1-m0)**2/v0-1+Math.log(v0/v1));
export const update=(m,v,y,s)=>{const w=1/(1/v+1/(s*s));return[w*(m/v+y/(s*s)),w]};
export function curious(theta,noise,rule,u){const K=theta.length,mu=new Float64Array(K),v=new Float64Array(K).fill(1),n=new Uint32Array(K),want=new Float64Array(K).fill(9);
  const M={mu,v,n,want,t:0,log:[],// the agent presses the button whose bonus has been highest lately (running average, rate 0.3)
    next(){let a=0;for(let i=1;i<K;i++)if(want[i]>want[a])a=i;return a},
    press(a){if(a==null)a=M.next();const y=theta[a]+noise[a]*u.normal(),old=[mu[a],v[a]],[m,w]=update(mu[a],v[a],y,noise[a]),error=(y-mu[a])**2,gain=kl(m,w,...old),b=rule==='error'?error:gain;
      mu[a]=m;v[a]=w;want[a]=n[a]?want[a]+.3*(b-want[a]):b;n[a]++;M.t++;const e={a,y,old,now:[m,w],error,gain};M.log.push(e);return e}};return M}
// Average bonus on the k-th press of one button with noise s
export function fade(s,T,runs,u){const E=new Float64Array(T),G=new Float64Array(T);for(let r=0;r<runs;r++){const th=u.normal();let m=0,v=1;for(let t=0;t<T;t++){const y=th+s*u.normal(),[a,b]=update(m,v,y,s);E[t]+=(y-m)**2/runs;G[t]+=kl(a,b,m,v)/runs;m=a;v=b}}return{E,G}}
