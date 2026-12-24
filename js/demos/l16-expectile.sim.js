// One situation the robot has met many times. Each block is one logged try, placed at its value.
// 'grips': eleven logged grips with their Q-values. 'two': the example of the 2026 slides.
// 'raw' and 'q': 20 tries of two grips. The safe grip always gives 4. The gamble gives +10 or -10, half of the time each.
export const DATA={grips:[-7,-5,-4,-3,-2.5,-1,0,1.5,3,5,8],two:[-10,10],raw:[...Array(10).fill(4),...Array(5).fill(10),...Array(5).fill(-10)],q:[...Array(10).fill(4),...Array(10).fill(0)]};
export const weight=(q,V,tau)=>q>V?tau:1-tau;
// L(V) = average of weight * (V - q)^2
export const loss=(D,V,tau)=>D.reduce((a,q)=>a+weight(q,V,tau)*(V-q)**2,0)/D.length;
// Turning force of the blocks around V. Zero exactly where the loss is smallest: the slope of L is -2 * torque / n.
export const torque=(D,V,tau)=>D.reduce((a,q)=>a+weight(q,V,tau)*(q-V),0);
export function expectile(D,tau){let a=Math.min(...D),b=Math.max(...D);for(let i=0;i<60;i++){const m=(a+b)/2;torque(D,m,tau)>0?a=m:b=m}return(a+b)/2}
