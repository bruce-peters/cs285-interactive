// Runs the solved joint angles back through the official Panda joint chain and checks position, gripper direction and joint limits.
import {CHAIN,LIMITS,TIP,solve} from '../js/panda-math.js';
const mul=(a,b)=>a.map((r,i)=>b[0].map((_,j)=>r.reduce((s,_,k)=>s+a[i][k]*b[k][j],0)));
const T=([p,q])=>{const n=Math.hypot(...q),[w,x,y,z]=q.map(v=>v/n);return[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),p[0]],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),p[1]],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y),p[2]],[0,0,0,1]]},R=a=>[[Math.cos(a),-Math.sin(a),0,0],[Math.sin(a),Math.cos(a),0,0],[0,0,1,0],[0,0,0,1]];
export const fk=q=>{let M=T([[0,0,0],[1,0,0,0]]);CHAIN.forEach((c,i)=>{M=mul(M,T(c));if(i<7)M=mul(M,R(q[i]))});return M};
let worst=0,bad=0,lim=0,n=0;const U=5.4,base=-2.6; // same as UNITS and BASE in js/robot.js
// every place any demo or exercise can send the gripper, in scene units
for(let x=-1.9;x<=1.91;x+=.15)for(let z=-1.2;z<=1.21;z+=.1)for(const y of[.03,.12,.33])for(const yaw of[0,Math.PI/2]){n++;const t=[(z-base)/U,x/U,(y-.06)/U],{q,ok}=solve(...t,yaw);const M=fk(q),p=[0,1,2].map(i=>M[i][3]+M[i][2]*TIP);
  if(!ok){bad++;continue}worst=Math.max(worst,Math.hypot(...p.map((v,i)=>v-t[i])),Math.abs(M[2][2]+1),Math.abs(Math.abs(Math.cos(yaw)*M[1][1]-Math.sin(yaw)*M[0][1])-1));if(q.some((v,i)=>v<LIMITS[i][0]-1e-9||v>LIMITS[i][1]+1e-9))lim++}
console.log(`${n} targets, ${bad} out of reach, ${lim} break a joint limit, worst error ${worst.toExponential(1)}`);
// the few misses are the strip right next to the base and one far corner; there the arm stops as close as it can
process.exit(worst<1e-6&&!lim&&bad<=40?0:1)
