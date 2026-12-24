// What does it cost to solve the grid of l4-grid.sim.js? Medians over 61 runs of each family, until the policy reached
// the goal 85% of the time for three rounds in a row (slip 10%). tests/claims/l4.mjs measures these numbers again.
// episodes: episodes played. updates: single table updates. batch: episodes that can run side by side before the next update.
export const COUNT={mb:{name:'Model-based',episodes:13,updates:31424,batch:1},q:{name:'Q-learning',episodes:19,updates:3800,batch:1},ac:{name:'Actor-critic',episodes:90,updates:17963,batch:10},pg:{name:'Policy gradient',episodes:180,updates:4232,batch:10},es:{name:'Evolution',episodes:840,updates:420,batch:40}};
export const ORDER=['mb','q','ac','pg','es'];
// seconds: collecting (episodes one after the other, unless copies can share a batch) and computing
export function cost(k,sec,copies,ms){const c=COUNT[k];return[c.episodes*sec/Math.min(copies,c.batch),c.updates*ms/1000]}
export const total=(k,...a)=>{const c=cost(k,...a);return c[0]+c[1]};
export const winner=(...a)=>ORDER.reduce((b,k)=>total(k,...a)<total(b,...a)?k:b);
