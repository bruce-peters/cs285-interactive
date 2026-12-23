// Franka Emika Panda geometry. Joint frames and limits are copied from MuJoCo Menagerie's panda.xml (metres, z up, x forward).
export const CHAIN=[ // [parent-to-joint position, quaternion wxyz], one per joint, then the hand mount
  [[0,0,.333],[1,0,0,0]],[[0,0,0],[1,-1,0,0]],[[0,-.316,0],[1,1,0,0]],[[.0825,0,0],[1,1,0,0]],[[-.0825,.384,0],[1,-1,0,0]],[[0,0,0],[1,1,0,0]],[[.088,0,0],[1,1,0,0]],[[0,0,.107],[.9238795,0,0,-.3826834]]];
export const LIMITS=[[-2.8973,2.8973],[-1.7628,1.7628],[-2.8973,2.8973],[-3.0718,-.0698],[-2.8973,2.8973],[-.0175,3.7525],[-2.8973,2.8973]];
export const FINGER=.0584,TIP=.112; // finger joint and fingertip, measured from the hand frame
const A=Math.hypot(.0825,.316),B=Math.hypot(.0825,.384),GA=Math.atan2(.0825,.316),GB=Math.atan2(.0825,.384);
// Joint angles that put the fingertips at (x,y,z) with the gripper pointing straight down.
// Joints 3 and 5 stay at 0, as in the arm's standard "ready" pose, so the rest is a two-link triangle in a vertical plane.
// yaw turns the line between the fingers: 0 means side to side (robot y).
export function solve(x,y,z,yaw=0){
  const q1=Math.atan2(y,x),r=Math.hypot(x,y)-.088,h=z+.107+TIP-.333; // wrist centre relative to the shoulder
  let d=Math.hypot(r,h);const far=reach(-.0698),close=reach(-3.0718),ok=d<=far&&d>=close;d=Math.min(far,Math.max(close,d));
  const phi=Math.atan2(r,h),al=Math.acos((A*A+d*d-B*B)/(2*A*d)),be=Math.acos((B*B+d*d-A*A)/(2*B*d));
  const q2=phi-al-GA,fore=phi+be+GB;let q7=Math.PI/4+q1-yaw;while(q7>2.8)q7-=Math.PI;while(q7<-2.8)q7+=Math.PI;
  return{q:[q1,q2,0,q2-fore,0,fore,q7],ok}}
// distance from shoulder to wrist centre at a given elbow angle
export const reach=q4=>{const px=.0825,pz=.316,c=Math.cos(-q4),s=Math.sin(-q4);return Math.hypot(px-.0825*c+.384*s,pz+.0825*s+.384*c)};
