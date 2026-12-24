// 2026 extra: two guesses for the values of a row of 10 cells. Back both up again and again, and watch the gap.
export const S=10,BOX=7;
export const reward=s=>s===BOX?1:0;
// actions: left, stay, right. No luck involved.
export const next=(s,a)=>Math.max(0,Math.min(S-1,s+a-1));
export const T=(V,g)=>V.map((_,s)=>reward(s)+g*Math.max(...[0,1,2].map(a=>V[next(s,a)])));
export const maxgap=(V,U)=>Math.max(...V.map((v,i)=>Math.abs(v-U[i]))),l2gap=(V,U)=>Math.hypot(...V.map((v,i)=>v-U[i]));
export function star(g){let V=Array(S).fill(0);for(let i=0;i<5000;i++)V=T(V,g);return V}
export const guess=(u,g)=>Array.from({length:S},()=>u()/(1-g));
export const roll=(V,U,g,K)=>{const R=[{V,U}];for(let k=0;k<K;k++)R.push({V:T(R[k].V,g),U:T(R[k].U,g)});return R.map(r=>({...r,max:maxgap(r.V,r.U),l2:l2gap(r.V,r.U)}))};
