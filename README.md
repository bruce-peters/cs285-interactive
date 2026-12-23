# CS285 workbook

Study site for Berkeley CS285 (Fall 2023 clips plus Spring 2026 updates). Static files, no build step.

- Run it: `npm start`, then open http://localhost:8000
- Test it: `npm test` (demo math, plus every Python exercise; needs Node 20+ and NumPy)

## Add a lecture

1. Write `js/content/lectureN.js`, copying the shape of `lecture2.js` (one entry per clip: synopsis, equation, demo, practice, job, lab).
2. Put new 3D demos in `js/demos/`. A demo returns `controls`, `steps`, `update`, `frame` and `live`; see `compound.js`.
3. Add it to `workbooks` in `js/lectures.js`.

Spring 2026 recordings have embedding turned off by the owner, so they open on YouTube.
