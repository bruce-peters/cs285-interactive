// Backpropagation through a policy and a model over T steps. s = sideways position of a ball on a bent track in cm, one number.
// s' = m s + a (m > 1: ridge, m < 1: groove), a = th s. Reward per step -(s^2) - RHO a^2. All derivatives by the chain rule, no shortcuts.
export const S1=1,RHO=.05; // start 1 cm off the middle, all lengths in cm
export function run(m,th,T,nudge=null){const s=[S1],a=[];for(let t=0;t<T;t++){a.push(th*s[t]+(nudge&&nudge.t===t?nudge.d:0));s.push(m*s[t]+a[t])}return{s,a}}
export const J=(m,th,T)=>{const{s,a}=run(m,th,T);let j=0;for(let t=0;t<T;t++)j-=s[t+1]**2+RHO*a[t]**2;return j};
// back[t] = d(total reward after step t)/d s_{t+1}; act[t] = dJ/da_t with the policy reacting afterwards; grad = dJ/dth
export function backprop(m,th,T){const{s,a}=run(m,th,T),c=m+th,back=new Float64Array(T),act=new Float64Array(T);let g=0,b=0;for(let t=T-1;t>=0;t--){b=-2*s[t+1]+(t<T-1?c*b-2*RHO*a[t+1]*th:0);back[t]=b;act[t]=b-2*RHO*a[t];g+=act[t]*s[t]}return{s,a,back,act,grad:g}}
// plain gradient ascent on J
export function learn(m,th,T,lr,n){const o=[{th,J:J(m,th,T)}];for(let i=0;i<n;i++){const g=backprop(m,th,T).grad;th=th+lr*g;if(!isFinite(th)||Math.abs(th)>1e6)th=Math.sign(th||1)*1e6;o.push({th,J:J(m,th,T),g});if(Math.abs(th)>10)break}return o}

// effect of a change of action t (0 = first) on the last state: one factor m + th for every later step
export const reach=(m,th,T)=>Array.from({length:T},(_,t)=>(m+th)**(T-1-t));
