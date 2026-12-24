// Start a new arm path from wherever the arm is now: up, across, down. Restarting it often, as when a slider is dragged, must not lift the arm higher each time.
export const fly=(arm,pts,o={})=>{const c=arm.pos,s=pts[0],y=Math.max(c.y,s[1]+.45),near=Math.hypot(c.x-s[0],c.z-s[2])<.03;arm.play([[c.x,c.y,c.z],...(near?[]:[[c.x,y,c.z],[s[0],y,s[2]]]),...pts],o.once?o:{...o,next:()=>pts})};
