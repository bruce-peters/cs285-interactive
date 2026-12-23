# CS285 workbook

Study site for Berkeley CS285 (Fall 2023 clips plus Spring 2026 updates). Static files, no build step.

Live at https://bruce-peters.github.io/cs285-interactive/

- Run it: `npm start`, then open http://localhost:8000
- Test it: `npm test` checks every finished page (robot joints, equations, quizzes, demo claims, every Python exercise with right and wrong answers; needs Node 20+ and NumPy). `node tests/browser.mjs 2` opens a page in Chromium and runs everything on it.

Notes, answers, code, video times and demo steps are saved in the browser. There is no account or server.

## Publish

The site is served from the `gh-pages` branch, which is a copy of `main`: `git push origin main:gh-pages`.

## Add or change a lecture

See [docs/AUTHORING.md](docs/AUTHORING.md). Add `?try=5` to the address to see a page before it is listed in `js/lectures.js`.

Spring 2026 recordings have embedding turned off by the owner, so they open on YouTube.

## Robot

The arm is a Franka Emika Panda with its real shape, joint positions and joint limits, from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, see `models/PANDA-LICENSE.txt`). `tools/build_panda.py` made `models/panda.glb` from it. `js/panda-math.js` solves the joint angles; `js/robot.js` moves the arm at 0.3 m/s along a path.

`vendor/` holds three.js, KaTeX, CodeMirror and the Hanken Grotesk font, each with its license. Only Python (Pyodide) and the videos load from other sites.
