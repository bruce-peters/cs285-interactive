// Python exercises for Lecture 1. Each has: task, starter, solution, hint, check.
const r=String.raw;
export const labs={
tries:{title:'Learn a grasp from your own attempts',task:'Write the loop in `learn`. On each attempt, pick a random spot with chance `eps`. Otherwise pick the spot with the best success rate so far. Then try it and record what happened. Nobody ever tells you the right spot.',
hint:['Each attempt has three parts: choose a spot, try it, update the two counts.','The success rate of each spot is S / N. Use S / np.maximum(N, 1) so that spots you never tried count as 0.','spot = rng.integers(len(N)) if rng.random() < eps else np.argmax(S / np.maximum(N, 1)). Then N[spot] += 1 and S[spot] += attempt(spot).'],
starter:r`import numpy as np

SPOTS = np.linspace(-1, 0.9, 11)     # places along the handle
# how often each spot really works. The robot never sees this
true_rate = 0.95 * np.exp(-0.5 * ((SPOTS - 0.5) / 0.34) ** 2)

def learn(attempt, n_spots, n, eps, rng):
    """attempt(spot) returns 1 (lifted) or 0 (dropped).
    Return N (tries per spot) and S (lifts per spot)."""
    N, S = np.zeros(n_spots), np.zeros(n_spots)
    for _ in range(n):
        # TODO: choose a spot, try it, update N and S
        pass
    return N, S

for eps in [0.0, 0.1, 0.3, 1.0]:
    end, during = [], []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        attempt = lambda i: int(rng.random() < true_rate[i])
        N, S = learn(attempt, 11, 150, eps, rng)
        during.append(S.sum() / 150)
        end.append(true_rate[np.argmax(S / np.maximum(N, 1))])
    print(f"eps={eps:.1f}   lifts while learning: {np.mean(during):4.0%}"
          f"   true rate of the final pick: {np.mean(end):4.0%}")
`,
solution:[['        # TODO: choose a spot, try it, update N and S\n        pass','        rate = S / np.maximum(N, 1)\n        spot = rng.integers(n_spots) if rng.random() < eps else np.argmax(rate)\n        N[spot] += 1\n        S[spot] += attempt(spot)']],
wrong:[[['np.argmax(rate)','np.argmax(S)']],[['rng.random() < eps else','rng.random() > eps else']],[['        N[spot] += 1\n        S[spot] += attempt(spot)','        N[spot] += 1\n        S[spot] = attempt(spot)']]],
check:r`
import numpy as np
def _watch(p, n, eps, seed):
    r, n0, s0, log = np.random.default_rng(seed), np.zeros(len(p)), np.zeros(len(p)), []
    def attempt(i):
        i = int(i); rate = s0 / np.maximum(n0, 1); log.append(bool(rate[i] >= rate.max() - 1e-12))
        x = int(r.random() < p[i]); n0[i] += 1; s0[i] += x; return x
    out = learn(attempt, len(p), n, eps, np.random.default_rng(seed + 50))
    return out, n0, s0, log
_p = np.array([.3, .5, .9, .6, .2])
(_N, _S), _n, _s, _log = _watch(_p, 400, .3, 1)
assert len(_log) == 400, f"Call attempt() once per loop. For n=400 it was called {len(_log)} times."
assert np.allclose(_N, _n), "N should count how often each spot was tried."
assert np.allclose(_S, _s), "S should add up the lifts at each spot. Do not overwrite the old count."
_g = np.mean([np.mean(_watch(_p, 300, .3, k)[3]) for k in range(6)])
assert _g < .95, "With eps=0.3, about 3 in 10 tries should go to a random spot. Yours hardly ever explores."
assert _g > .68, f"With eps=0.3, at least 70% of the tries should use the best success rate so far (S / N). In yours it was {_g:.0%}."
assert all(_watch(_p, 200, 0., k)[3] == [True] * 200 for k in range(4)), "With eps=0, every try should go to the spot with the best rate S / N so far, not the most lifts."
_c = _watch(_p, 2000, 1., 3)[1]
assert _c.min() > 300, "With eps=1, all spots should be tried about equally often."
`,after:'Look at the two columns. With eps = 0 all rates start equal, argmax returns the first spot, and the robot grabs the wrong end for ever. With eps = 1 it ends with a good pick, but it drops the tool most of the time while learning. In between you get both. Lecture 13 is about doing this well.'},

credit:{title:'Work out which choice earned the reward',task:'Write `credit(A, R)`. Row $i$ of `A` holds the choices of run $i$ (1 or 0 at each step). `R[i]` is the one reward at the end of that run. For each step, return the average reward of runs that chose 1 there, minus the average of runs that chose 0.',
hint:['Handle one step (one column of A) at a time. Split the runs in two groups by what they chose there.','R[A[:, t] == 1].mean() is the average reward of the runs that chose 1 at step t.','return np.array([R[A[:, t] == 1].mean() - R[A[:, t] == 0].mean() for t in range(A.shape[1])])'],
starter:r`import numpy as np

def make_runs(n, T, key, luck, rng):
    """n runs of T choices. The result copies choice number "key",
    except when it is pure luck."""
    A = rng.integers(0, 2, (n, T))
    lucky = rng.random(n) < luck
    R = np.where(lucky, rng.integers(0, 2, n), A[:, key]).astype(float)
    return A, R

def credit(A, R):
    """A: (n, T) choices, R: (n,) rewards. Return T numbers."""
    # TODO: for each step: average reward with choice 1,
    #       minus average reward with choice 0
    return np.zeros(A.shape[1])

rng = np.random.default_rng(0)
A, R = make_runs(40, 12, key=4, luck=0.5, rng=rng)
print("credit per step, 40 runs:")
print(credit(A, R).round(2))
for n in [20, 30, 50, 100, 200]:
    wins = np.mean([np.argmax(credit(*make_runs(n, 12, 4, 0.5, rng))) == 4
                    for _ in range(300)])
    print(f"{n:3d} runs: step 4 gets the most credit {wins:.0%} of the time")
`,
solution:[['    # TODO: for each step: average reward with choice 1,\n    #       minus average reward with choice 0\n    return np.zeros(A.shape[1])','    return np.array([R[A[:, t] == 1].mean() - R[A[:, t] == 0].mean()\n                     for t in range(A.shape[1])])']],
wrong:[[['R[A[:, t] == 1].mean() - R[A[:, t] == 0].mean()','R[A[:, t] == 1].sum() - R[A[:, t] == 0].sum()']],[[' - R[A[:, t] == 0].mean()','']],[['R[A[:, t] == 0].mean()','R.mean()']]],
check:r`
import numpy as np
_r = np.random.default_rng(5); _A = _r.integers(0, 2, (60, 7)); _R = _r.normal(size=60) + 2 * _A[:, 3] - _A[:, 5] + 4
_got = np.asarray(credit(_A, _R), float)
assert _got.shape == (7,), f"Return one number per step, so shape (7,). Yours has shape {_got.shape}."
_one = np.array([_R[_A[:, t] == 1].mean() for t in range(7)]); _zero = np.array([_R[_A[:, t] == 0].mean() for t in range(7)])
assert not np.allclose(_got, _one), "You only averaged the runs that chose 1. Compare them with the runs that chose 0."
assert np.allclose(_got, _one - _zero), "The numbers do not match. Use the mean of each group (not the sum), and subtract the group that chose 0."
`,after:'One run tells you almost nothing about which choice mattered. The average over many runs does. This is the credit assignment problem, and it is the reason RL needs so many runs. Policy gradients (Lecture 5) use the same idea: raise the actions that came with better than average results.'},

stitch:{title:'Go beyond the recorded runs',task:'Write `sweep_values`. `moves[s]` lists every next state that was recorded after `s`. The value of a move is 1 if it lands on the goal, and otherwise 0.9 times the value of the state it lands on. The value of `s` is the value of its **best** recorded move. Repeat for `k` sweeps.',
hint:['One sweep makes a new dictionary with one number per state. It uses the numbers from the sweep before.','For a state s, look at every n in moves[s]. Its worth is 1.0 if n == goal, otherwise 0.9 * V.get(n, 0.0). Keep the largest.','V = {s: max(1.0 if n == goal else 0.9 * V.get(n, 0.0) for n in moves[s]) for s in moves}'],
starter:r`import numpy as np
import lab

def line(*pts):
    """All grid cells on the way through these corner points."""
    out = [pts[0]]
    for b in pts[1:]:
        while out[-1] != b:
            (i, j), (I, J) = out[-1], b
            out.append((i + (I > i) - (I < i), j + (J > j) - (J < j)))
    return out

start, goal = (0, 5), (8, 5)
# 16 runs from our start to the wrong bin, 4 from elsewhere to the goal
runs = 16 * [line(start, (3, 3), (5, 3), (8, 0))]
runs += 4 * [line((0, 0), (3, 3), (5, 3), goal)]

moves = {}
for run in runs:
    for s, n in zip(run, run[1:]):
        moves.setdefault(s, []).append(n)

def sweep_values(moves, goal, k):
    """Return a dictionary: state -> value after k sweeps."""
    V = {s: 0.0 for s in moves}
    for _ in range(k):
        # TODO: give every state the value of its best recorded move
        pass
    return V

V = sweep_values(moves, goal, 20)
s, route = start, [start]
while s in moves and s != goal and len(route) < 30:
    s = max(moves[s], key=lambda n: 1.0 if n == goal else 0.9 * V.get(n, 0.0))
    route.append(s)
print("value of our start:", round(V[start], 3))
print("best route:", route)
print("reaches the goal:", route[-1] == goal)
at = lambda cells: np.array([[(i - 4) * 0.4, (j - 2.5) * 0.4] for i, j in cells])
lab.show(at(runs[0]), "black")
lab.show(at(runs[-1]), "grey")
lab.show(at(route), "red")
`,
solution:[['        # TODO: give every state the value of its best recorded move\n        pass','        V = {s: max(1.0 if n == goal else 0.9 * V.get(n, 0.0) for n in moves[s])\n             for s in moves}']],
wrong:[[['max(1.0 if n == goal else 0.9 * V.get(n, 0.0) for n in moves[s])\n','np.mean([1.0 if n == goal else 0.9 * V.get(n, 0.0) for n in moves[s]])\n']],[['1.0 if n == goal else 0.9 * V.get(n, 0.0) for','1.0 if n == goal else V.get(n, 0.0) for']],[['max(1.0 if n == goal else 0.9 * V.get(n, 0.0) for','max(0.9 * V.get(n, 0.0) for']]],
check:r`
import numpy as np
_m = {"a": ["b", "b", "b", "c"], "b": ["d"], "c": ["e", "d"], "e": ["G"], "d": ["d"], "f": ["a"]}
_v = sweep_values(_m, "G", 12)
assert set(_v) == set(_m), "Return one value for every state in moves."
assert abs(_v["e"] - 1) < 1e-9, f"A move that lands on the goal is worth 1. For a state right before the goal you got {_v['e']:.2f}."
assert abs(_v["c"] - .9) < 1e-9, f"Two moves before the goal the value should be 0.9 (the best move, one step further away). Yours: {_v['c']:.3f}. Did you take the max, and multiply by 0.9?"
assert abs(_v["a"] - .81) < 1e-9 and abs(_v["f"] - .729) < 1e-9, "States further back do not match. Use the best recorded move, not the average or the most common one."
assert abs(_v["d"]) < 1e-9, "A state that never leads to the goal should have value 0."
_w = sweep_values(_m, "G", 1)
assert abs(_w["e"] - 1) < 1e-9 and sweep_values(_m, "G", 0)["a"] == 0, "The number of sweeps k is not used."
`,after:'The black run starts at our start and misses. The grey run reaches the goal but starts elsewhere. The red route joins the two and appears in no recording. Copying the data would take the wrong branch 16 times out of 20. Offline RL (Lectures 15 and 16) builds on this.'},

plan:{title:'Learning plus search',task:'A small model of the table is already fitted: `features(V) @ W` predicts where pushes `V` land. Write `plan`. Draw `m` random pushes (sideways from −1 to 1, forward from 0 to 1), predict where each one lands, and return the push that lands closest to the goal.',
hint:['The model is cheap to ask. Ask it about many pushes and keep one.','Draw pushes with rng.uniform([-1, 0], [1, 1], size=(m, 2)). Predict all of them at once with features(V) @ W.','d = np.linalg.norm(features(V) @ W - goal, axis=1), then return V[np.argmin(d)]'],
starter:r`import numpy as np

def land(V):
    """The real table, hidden from the robot. Do not use it in plan().
    Push (sideways -1 to 1, forward 0 to 1) in, landing spot (x, z) out."""
    x, z = np.atleast_2d(V).T
    return np.stack([1.9*x + .5*z*z - .35*x*z, 1.05*z + z*z - .45*x*x*z - .8], 1)

def features(V):
    x, z = np.atleast_2d(V).T
    return np.stack([np.ones_like(x), x, z, x*x, x*z, z*z], 1)

def fit(V, Q):
    """Least squares model of where a push ends up, with a small ridge term."""
    F = features(V)
    return np.linalg.solve(F.T @ F + 1e-2 * np.eye(6), F.T @ Q)

def plan(W, goal, m, rng):
    """Return the best of m imagined pushes, shape (2,)."""
    # TODO: draw m pushes, predict them, keep the closest to the goal
    return np.array([0.0, 0.5])

goals = np.array([[-1.2, .5], [-.7, 1], [.1, .7], [.6, 1], [.9, .2], [1.3, .8]])
print("average miss in cm. Rows: real pushes. Columns: imagined pushes")
print("       ", "".join(f"{m:>7d}" for m in [3, 30, 300]))
for n in [3, 10, 100]:
    row = []
    for m in [3, 30, 300]:
        miss = []
        for seed in range(12):
            rng = np.random.default_rng(seed)
            V = rng.uniform([-1, 0], [1, 1], size=(n, 2))
            W = fit(V, land(V) + .05 * rng.normal(size=(n, 2)))
            miss += [np.linalg.norm(land(plan(W, g, m, rng))[0] - g) for g in goals]
        row.append(18.5 * np.mean(miss))
    print(f"{n:6d} ", "".join(f"{x:7.1f}" for x in row))
`,
solution:[['    # TODO: draw m pushes, predict them, keep the closest to the goal\n    return np.array([0.0, 0.5])','    V = rng.uniform([-1, 0], [1, 1], size=(m, 2))\n    d = np.linalg.norm(features(V) @ W - goal, axis=1)\n    return V[np.argmin(d)]']],
wrong:[[['V[np.argmin(d)]','V[np.argmax(d)]']],[['size=(m, 2)','size=(8, 2)']],[['features(V) @ W - goal','land(V) - goal']],[['rng.uniform([-1, 0], [1, 1], size=(m, 2))','rng.random((m, 2))']],[['rng.uniform([-1, 0], [1, 1], size=(m, 2))','rng.normal(0, 0.5, size=(m, 2))']],[['features(V) @ W - goal, axis=1)','V - goal, axis=1)']]],
check:r`
import numpy as np
_r = np.random.default_rng(7); _V = _r.uniform([-1, 0], [1, 1], size=(200, 2)); _W = fit(_V, land(_V)); _g = np.array([.7, .6])
_p = np.asarray(plan(_W, _g, 400, np.random.default_rng(1)), float)
assert _p.shape == (2,), f"Return one push with shape (2,). Yours has shape {_p.shape}."
assert abs(_p[0]) <= 1 and 0 <= _p[1] <= 1, "Pushes must stay in the box: sideways -1 to 1, forward 0 to 1."
_e = lambda m, g=_g: np.mean([np.linalg.norm(features(plan(_W, g, m, np.random.default_rng(k))) @ _W - g) for k in range(40)])
_a, _b = _e(5), _e(400)
assert _b < .12, f"With 400 imagined pushes, the best one should land very close to the goal in the model. Yours is {_b:.2f} away on average."
for _h in ([2.8, 1.5], [-2.8, 1.5], [0, -2.5]):
    _p = plan(_W, np.array(_h), 400, np.random.default_rng(3))
    assert abs(_p[0]) <= 1 and 0 <= _p[1] <= 1, f"For a goal that is too far away, plan returned the push {np.round(_p, 2)}. Draw pushes only in the box: sideways -1 to 1, forward 0 to 1."
assert _e(400, np.array([-.9, .5])) < .15, "Goals on the left are missed by a lot. Draw the sideways part from -1 to 1, not from 0 to 1."
assert _a > 2.5 * _b, "The number of imagined pushes m does not seem to matter. Draw exactly m."
_W2 = _W.copy(); _W2[0] += [.8, -.6]; _g2 = (features([[-.3, .6]]) @ _W2)[0]; _q = plan(_W2, _g2, 400, np.random.default_rng(2))
assert np.linalg.norm(features(_q) @ _W2 - _g2) < .3, "Given another model W, plan still acts as before. Predict with features(V) @ W, not with the real table."
`,after:'Read the table along a row and down a column. More search does not fix a model built from 3 pushes, and 100 pushes do not help if you only imagine 3 plans. The bottom right corner needs both.'}};
