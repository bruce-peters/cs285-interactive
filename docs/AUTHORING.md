# How to write a lecture page

The reader knows basic ML, writes Python, and works with robot arms. They watch the clip on the left and use the page on the right. After a page they should be able to explain the idea, read the equation, and pick a method for a real arm. `js/content/lecture2.js`, `labs2.js` and `js/demos/*.js` are the model. Read them before you start.

## Files for lecture N

| File | What |
|---|---|
| `js/content/lectureN.js` | the page text (default export) |
| `js/content/labsN.js` | Python exercises |
| `js/demos/lN-<name>.js` | one 3D demo each |
| `js/demos/lN-<name>.sim.js` | the algorithm behind a demo, with **no** three.js import, so Node can test it |
| `py/labN.py` | optional helpers for exercises, used with `import labN` |
| `tests/claims/lN.mjs` | checks that every number or claim in the demo text is what the simulation gives |

Guest talks: `guestN.js`, `labsgN.js`, `gN-<name>.js`, `labgN.py`, `tests/claims/gN.mjs`. Do not edit shared files (`app.js`, `lab.js`, `assist.js`, `docs.js`, `pyhelp.js`, `stage.js`, `kit.js`, `demo.js`, `glossary.js`, `style.css`, `lecture2.js`, the tests).

## The page object

```js
export default {
 '1':{title, slides:[url,'Slides 1 to 10'], quick, topics:[[heading, html, seconds?]], decode:{tex, terms:[[tex, meaning]]},
      demo:()=>import('../demos/lN-x.js'), demoTitle, demo2?, demo2Title?, practice:[...], job:[...], lab},
 ...one per clip,
 'x':{...same, video:'youtubeId', videoNote:'This is Spring 2026 Lecture 5. ...'},   // if the lecture has a 2026 recording
 review:{aid:[[symptom, likely cause, first thing to try], ...8 to 10 rows]},
 symbols:[[tex, meaning with an example]],     // only symbols new in this lecture. They show above the shared list
 terms:[[/\bword\b/i, 'plain definition']]}    // tap-to-define words new in this lecture
```

- **quick**: 2 or 3 sentences. The one thing to remember.
- **topics**: follow the clip in order and cover every slide in it. 5 to 8 topics, each 1 to 4 short paragraphs or a list. For a derivation, give numbered steps and say what each step uses. If the lecture skips a step, fill it in. Leave out `seconds`: only add a time you have checked against the video.
- **decode**: the clip's key equation, every symbol in plain words.
- **practice**: 4 or 5 questions that need thinking, with at least one number to work out: `{q, num, tol, why}`. Choices: `{q, o:[[text, 1 or 0, why], x3]}`. Every wrong option is a mistake someone would really make, and its `why` says what is wrong with it.
- **job**: 3 or 4 situations on a real robot arm: "in this case, what would you pick?" Give numbers (hours of data, Hz, budget, cycle time). The right answer says why and when it would change. Sometimes the right answer is not to use RL.
- **x page**: what the 2026 lecture adds or teaches differently. Do not repeat the 2023 page. `videoNote` says in one or two sentences what the recording covers.
- **review.aid**: rows that help someone debug. Real symptom, likely cause, cheapest useful check.

## Demos

A demo turns the clip's main equation into something to poke at. The reader must be able to change a quantity in the equation and see the consequence at once. A nice animation that does not do that is not a demo.

```js
import {THREE,C,rng,Arm,chart} from '../stage.js'; import {surface,tiles,bars,arrow,ball,ramp,every} from '../kit.js';
export default function x(st, ui){
  return {controls, steps, update(p, changed){}, frame(dt, t, p){}, live:p=>({big, tex, note}), plot?(svg,p){}, plotLabel?}}
x.view={eye:[2.4,5.8,6.4], look:[0,.8,-.6]};
```

- `controls`: `{id,label,min,max,step,value,fmt?}` slider, `{type:'choice',id,label,value,options:[[v,text]]}`, `{type:'toggle',...}`, `{type:'button',id,label,go:1,run}`. Four or fewer is best.
- `steps`: 4 to 6, each `{text, set:{...}, run?}`. Each step sets the controls, says what to look at, and says what it means. The last step is a challenge the reader can solve with the controls.
- `live`: `big` is 2 to 4 `[value, label, bad?]`. `tex` is the equation **with the current numbers in it**. `note` is an optional sentence.
- `ui.set({..})` changes controls from code (for example from a click). `st.label(text,[x,y,z])`, `st.line`, `st.mesh`, `st.group()` (`wipe()`), `st.table()`, `st.mug()`, `st.camera()`. `st.paused` is true when the reader pressed Pause or prefers less motion.
- Real algorithm, real numbers. Run the actual update (Bellman backup, policy gradient, particle filter) on a small problem. Never draw a curve that only looks right. Use `rng(seed)`, not `Math.random`.
- `update` must finish in about 30 ms. Cache by the values that matter, use fewer samples while dragging, or train step by step in `frame`.
- Use the arm when the idea is about behaviour. `arm=new Arm(st)`, `arm.play(points,{once,next,pause})`, `arm.drive(dt)` in `frame`, `arm.tip(x,y,z,{grip})`. 1 unit = 18.5 cm, base at (0,0,-2.6), reachable table area x from -1.9 to 1.9, z from -1.2 to 1.2. The arm must never teleport or go through objects. Use surfaces, tiles and bars when the idea is about values, losses or distributions. An arm that does nothing for the idea is clutter. Vary the setups across clips.
- Step 1 says in plain words what the scene is and what each thing in it stands for. Start each later step with what to look at.
- Colours: black = expert or data, red = the learned policy or model, yellow = goals, values, rewards, new data. Say so in a label if you add another.
- Everything the text mentions must be visible from the default camera, with labels that do not cover it. Labels are short (3 or 4 words).
- Walk text, view, numbers and controls must fit in 836 px at 1440x900 (the browser test checks). So keep step text under about 330 characters and controls to two rows.

## Python exercises

`{title, task, hint:[nudge, method, almost the line], starter, solution:[[from,to],...], check, wrong:[ [[from,to],...], ... ], after}`

- NumPy only (matplotlib works too). One function to write, 3 to 12 lines, the core algorithm of the clip. The starter runs as is and prints something. Its output should teach something once solved. `lab.show(points,'red')` draws a path under the robot in 3D, use it where it fits.
- `check` is Python with `assert cond, "helpful message"`. It runs after the reader's code. Test the function on fresh inputs with a reference answer, not on the printed output.
- `wrong`: 2 or 3 common mistakes as edits on top of the solution. The check must catch each with a message that says what is off.
- Under 2 seconds in plain Python, because the browser is 3 to 5 times slower.
- Every method in an exercise needs an entry in `docs/python-methods.txt`, and every function in `py/labN.py` a docstring with a short first sentence. Constants of a helper module get an entry too. Then run `python3 tools/build_docs.py` with NumPy 1.26.4 installed. It feeds the suggestions and the Docs tab, and `node tests/pyhelp.mjs` tells you what is missing. In examples, turn positions and counts into lists with `.tolist()`: the browser prints `dtype=int32` behind such arrays.
- These are our own small exercises. Do not copy homework code or give away homework solutions.

## Writing

- Short, plain sentences. Everyday words. Define a term the first time. One idea per sentence.
- Straight to the point: no "in this section", no hype, no filler, no long dashes, no "not X, but Y" patterns over and over.
- Say what is an opinion or a rule of thumb. Say when something is a toy number. If the slides do not say it and you cannot check it, leave it out.
- Write in your own words. Do not paste slide text beyond short names and equations. Use the lecture's notation.
- Papers: only claims you checked at the source. Link the source if the slides do not name it.
- Use real apostrophes and quotes inside template strings (`String.raw`) for anything with a backslash.
- Math goes in single `$...$` only. Inside it, write `\lt` or leave a space after `<`, or HTML eats the text. A dollar amount outside math needs words, such as 60,000 dollars.
- Link every paper or method you name, once, at its first mention in a topic: `<a href="https://arxiv.org/abs/ID" target="_blank" rel="noopener">`. Open the link and check that the title is the paper you mean.
- Python in the browser has 32-bit default integers. Large integer sums overflow there without a warning (`np.arange(100000).sum()`), so use floats for big sums. `js/py-worker.js` already patches `np.bincount`, `repeat`, `take`, `put` and `choose` to accept `rng.integers` output; the array method `x.repeat(k)` still fails.
- If the slides have a slip (a wrong index or sign), use the right version, say so in one sentence, and check it by running code.
- Do not write "as we saw in clip 3" unless clip 3 really says it. Name the lecture for anything outside this page.

## Mistakes to avoid (all happened before)

- An exercise check that passed code which skipped the point of the exercise.
- The right quiz answer was nearly always the longest. The test now measures this.
- Demo text claimed a result the simulation did not produce.
- A default setting where the effect was invisible, or already at its limit.
- Labels covering the thing they name, a cropped arm, white on white.
- A bound described as a prediction. A worst case described as typical.
- Changing a slider silently threw away the reader's progress.

## Check your work

```
node tests/lecture.mjs N                 # structure, equations, quizzes, Python, claims
node tests/browser.mjs N 3,4 /some/dir   # opens the page, runs every step, writes contact sheets
node tests/editor.mjs /some/dir          # after a change to the editor: types into it, with and without Vim keys
```

Look at every contact sheet, the Python screenshots and one phone screenshot yourself. Then read the page once as a student: could you answer the practice questions from it? Would each demo step make sense without the video?
