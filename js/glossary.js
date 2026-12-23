// Words that get a tap-to-define the first time they show up in a section. [pattern, plain definition]
export const terms=[
[/\bDAgger\b/,'Run the robot, have the expert label the states it reached, add those to the data, retrain. Lecture 2, clip 5 covers it.'],
[/\b(action chunk(s|ing)?|chunk actions|chunks?)\b/i,'Several future actions predicted in one go, such as the next 1 second of motion.'],
[/\bflow (matching|policy|or diffusion policy)\b/i,'A model that starts from random noise and follows a learned velocity until it becomes an action. See the 2026 extra in Lecture 2.'],
[/\bdiffusion( or flow)?( policy)?\b/i,'A model that starts from random noise and cleans it up over several steps until it is an action. It can produce more than one kind of answer.'],
[/\bmixture of Gaussians\b/i,'Several bell curves with a weight each, so the output can have several peaks.'],
[/\blatent variables?\b/i,'An extra random input that the model learns to use as a switch between ways of doing the task.'],
[/\bdistribution(al)? shift\b/i,'The inputs you see when running are not like the ones you trained on.'],
[/\bout of distribution\b/i,'Unlike anything in the training data.'],
[/\bi\.i\.d\./,'Independent, identically distributed: each example is a fresh draw from the same source. Normal supervised learning assumes this.'],
[/\bon-policy\b/i,'Collected by running your own current policy.'],
[/\bteleop(erate|erated)?\b/i,'A person drives the robot remotely, usually with a second arm or a controller.'],
[/\bfine-tun(e|ed|ing)\b/i,'Keep training an already trained model on a smaller set of your own data.'],
[/\bhorizon\b/i,'How many decisions the task takes from start to end.'],
[/\bcausal confusion\b/i,'The model learns from a clue that goes along with the action but does not cause it.'],
[/\bMSE\b/,'Mean squared error: the average of (prediction − target)². The best single answer under MSE is the average of the targets.'],
[/\bcloning\b/i,'Behavioral cloning: supervised learning from what the expert saw to what the expert did.']];
// extra: more [pattern, definition] pairs for one lecture. They win over the shared ones.
export function define(root,extra=[]){const left=new Set([...(Array.isArray(extra)?extra:[]),...terms]),w=document.createTreeWalker(root,NodeFilter.SHOW_TEXT,{acceptNode:n=>n.parentElement.closest('button,a,code,summary,.katex,h1,h2,h3,.term')?NodeFilter.FILTER_REJECT:NodeFilter.FILTER_ACCEPT}),nodes=[];while(w.nextNode())nodes.push(w.currentNode);
  for(let n of nodes)for(const t of[...left]){const m=n.data.match(t[0]);if(!m)continue;left.delete(t);const rest=n.splitText(m.index);rest.data=rest.data.slice(m[0].length);const b=document.createElement('button');b.type='button';b.className='term';b.textContent=m[0];b.setAttribute('aria-expanded','false');
    const d=document.createElement('span');d.className='def';d.hidden=true;d.textContent=' '+t[1]+' ';b.onclick=()=>{d.hidden=!d.hidden;b.setAttribute('aria-expanded',!d.hidden)};n.after(b,d);n=rest}}
export const symbols=[
['s_t,\\;o_t,\\;a_t','state, observation and action at step t. Example: true cube position, camera image, where to move the gripper'],
['\\pi_\\theta(a\\mid o)','the policy: how likely action a is when the robot sees o. The bar reads "given". θ stands for the network weights'],
['x\\sim p','x is a random draw from p. Example: one image picked from the training runs'],
['\\mathbb{E}_{x\\sim p}[\\cdot]','the average over many draws of x from p. Example: average error over all training images'],
['\\mathcal{N}(\\mu,\\sigma^2)','a bell curve centered at μ with width σ'],
['p_{data}\\text{ and }p_{\\pi_\\theta}','what the expert saw while recording, and what your own robot sees while running'],
['O(T^2)','grows like T squared: double the task length and it gets about four times bigger'],
['\\epsilon','a small mistake rate, such as 0.001 (one slip in 1,000 steps)']];
