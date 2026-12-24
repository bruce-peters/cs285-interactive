// Lecture 23 clip 1, second demo. Robot time from the step counts on the slide (half-cheetah, a simulated runner. Papers from 2016 to 2018).
export const M=[['online','Fully online',1e8],['pg','Policy gradient',1e7],['replay','Replay buffer',1e6],['model','Model-based',3e4]],TRY=10,WEEK=40;
export const steps=k=>M.find(m=>m[0]===k)[2];
// N control steps at f per second, tries of 10 s, a reset after each try, shared by n arms.
export const cost=(N,f,reset,arms)=>{const move=N/f/3600,tries=N/f/TRY,resets=tries*reset/3600;return{move,tries,resets,total:(move+resets)/arms}};
