// Lecture 23, 2026 recording. An arm slides a puck to a target line 0.5 m away. It lets go at speed v, friction stops it after v^2 / (2 mu g).
export const g=9.81,TARGET=.5,TOL=.03,REAL=.32,SPREAD=.02,HAND=.02;     // friction of the real table: 0.32, a little different every time. Release speed is off by 2%.
export const PROBE=.2;
export const dist=(v,mu)=>v*v/(2*mu*g),speed=(d,mu)=>Math.sqrt(2*mu*g*d);
const even=(a,b,n=41)=>Array.from({length:n},(_,i)=>a+(b-a)*(i+.5)/n);
// Train in simulation: friction is drawn evenly from [mu-w, mu+w]. The policy is one speed, chosen for the smallest average squared miss.
export function trainOne(mu,w){const M=even(mu-w,mu+w);let k=0,q=0;for(const m of M){const a=1/(2*m*g);k+=a;q+=a*a}return Math.sqrt(TARGET*k/q)}
// Success rate of a speed when friction is drawn from the training range, and on the real table.
export const simOK=(v,mu,w)=>even(mu-w,mu+w,201).filter(m=>Math.abs(dist(v,m)-TARGET)<=TOL).length/201;
const draws=(rng,n)=>{const u=rng(41);return Array.from({length:n},()=>({mu:Math.max(.05,REAL+SPREAD*u.normal()),a:1+HAND*u.normal(),b:1+HAND*u.normal()}))};
// Policy with memory: it slides a first puck gently, sees how far it goes, works out the friction, clips it to what it saw in training, then does the real slide.
export function adapt(mu,w,d){const v0=speed(PROBE,mu),x=dist(v0*d.a,d.mu),est=Math.max(mu-w,Math.min(mu+w,v0*v0/(2*g*x)));return{probe:x,est,v:speed(TARGET,est)}}
// n real slides, then correct the friction in the simulator to fit them (average of the measured values).
export function calibrate(mu,n,rng){if(!n)return mu;const v=speed(TARGET,mu),D=draws(rng,400).slice(-n);return D.reduce((s,d)=>s+v*v/(2*g*dist(v*d.a,d.mu)),0)/n}
export function realRuns(kind,mu,w,rng,n=400){const v=trainOne(mu,w);return draws(rng,n).map(d=>{const a=kind==='memory'?adapt(mu,w,d):{v};return dist(a.v*d.b,d.mu)})}
export const ok=L=>L.filter(x=>Math.abs(x-TARGET)<=TOL).length/L.length;
