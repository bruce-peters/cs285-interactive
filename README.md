# CS285 workbook

Study site for Berkeley CS285 (Fall 2023 clips plus Spring 2026 updates). Static files, no build step.

Live at https://bruce-peters.github.io/cs285-interactive/

- Run it: `npm start`, then open http://localhost:8000
- Test it: `npm test` (robot joints, demo math, quiz answer lengths, every Python exercise with right and wrong answers; needs Node 20+ and NumPy)

Notes, answers, code, video times and demo steps are saved in the browser. There is no account or server.

## Publish

The site is served from the `gh-pages` branch, which is a copy of `main`: `git push origin main:gh-pages`.

## Add a lecture

1. Write `js/content/lectureN.js`, copying the shape of `lecture2.js`: one entry per clip (synopsis, equation, demo, practice, job, lab) and a `review` table.
   - `demo` and the optional `demo2` are functions that import the demo, so one broken file cannot take down the page.
   - `topics` are `[heading, html, seconds]`. Leave out the seconds if you do not know where the topic starts in the video.
2. Put new 3D demos in `js/demos/`. A demo returns `controls`, `steps`, `update`, `frame` and `live`; see `compound.js`.
3. Each lab has a `task`, `starter`, `solution`, `check` and three `hint`s, from a nudge to almost the answer. Add wrong answers it must reject to `tests/labs.mjs`.
4. Add the lecture to `workbooks` in `js/lectures.js`. New terms go in `js/glossary.js`.

Spring 2026 recordings have embedding turned off by the owner, so they open on YouTube.

## Robot

The arm is a Franka Emika Panda with its real shape, joint positions and joint limits, from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, see `models/PANDA-LICENSE.txt`). `tools/build_panda.py` made `models/panda.glb` from it. `js/panda-math.js` solves the joint angles; `js/robot.js` moves the arm at 0.3 m/s along a path.

`vendor/` holds three.js, KaTeX, CodeMirror and the Hanken Grotesk font, each with its license. Only Python (Pyodide) and the videos load from other sites.
