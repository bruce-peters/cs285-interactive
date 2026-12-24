// Python exercises for Lecture 12.
const r=String.raw;
export const labs={
chain:{wrong:[[['lam = rs(S[t], A[t]) + lam @ fs(S[t], A[t]) + dJda * w','lam = rs(S[t], A[t]) + lam @ fs(S[t], A[t])']],[['lam = rs(S[t], A[t]) + lam @ fs(S[t], A[t]) + dJda * w','lam = lam @ fs(S[t], A[t]) + dJda * w']],[['dJda = ra(S[t], A[t]) + lam @ fa(S[t], A[t])','dJda = ra(S[t], A[t])']]],
title:'Backpropagation through a model',task:'A ball rolls along a track for `T` steps. The policy is $a_t=w^\\top s_t$. All derivatives of the model `f` and of the reward are given as functions. Fill in `gradient`: go through the steps backwards and collect $dJ/dw$. `lam` is $\\frac{d}{ds_{t+1}}$ of all rewards after step $t$. Use no automatic differentiation.',
hint:['At step t: first find how the total changes with the action, dJ/da = (own reward) + lam @ (derivative of f by a). The weights act through a = w @ s, so step t adds dJ/da * S[t] to the gradient.','Then make lam ready for the step before: the state changes the reward directly, the next state through f, and the action through the policy. That is three terms.','dJda = ra(S[t], A[t]) + lam @ fa(S[t], A[t]);  g += dJda * S[t];  lam = rs(S[t], A[t]) + lam @ fs(S[t], A[t]) + dJda * w'],
starter:r`import numpy as np
import lab
from lab12 import ball

def rollout(w, T, shape, s0=(0.3, 0.0)):
    f, fs, fa, rew, rs, ra = ball(shape)
    s, S, A, J = np.array(s0), [], [], 0.0
    for t in range(T):
        a = w @ s
        S.append(s); A.append(a); J += rew(s, a)
        s = f(s, a)
    return np.array(S), np.array(A), J

def gradient(w, T, shape):
    """Returns dJ/dw, two numbers."""
    f, fs, fa, rew, rs, ra = ball(shape)
    S, A, _ = rollout(w, T, shape)
    g = np.zeros(2)
    lam = np.zeros(2)      # after the last step no reward follows
    for t in reversed(range(T)):
        # TODO 1: dJda, the change of the total reward with the action of step t
        dJda = 0.0
        # TODO 2: add the part of step t to g
        # TODO 3: lam for the step before: reward, model, and policy path
        lam = lam
    return g

print("steps   ridge: size of dJ/dw   groove: size of dJ/dw")
for T in (5, 10, 20, 40, 60):
    print(f"{T:5d}   {np.linalg.norm(gradient(np.zeros(2), T, 1.5)):21.3g}   {np.linalg.norm(gradient(np.zeros(2), T, -1.5)):22.3g}")

w = np.zeros(2)
for i in range(300):       # gradient ascent. The length of each step is capped at 0.05
    g = gradient(w, 40, 1.5)
    w = w + 0.05 * g / max(1.0, np.linalg.norm(g))
print("weights after 300 capped steps:", np.round(w, 2))
print("total reward:", round(rollout(w, 40, 1.5)[2], 2), "  with w = 0:", round(rollout(np.zeros(2), 40, 1.5)[2], 1))
`,
solution:[['dJda = 0.0','dJda = ra(S[t], A[t]) + lam @ fa(S[t], A[t])'],['        # TODO 2: add the part of step t to g\n','        g += dJda * S[t]\n'],['lam = lam\n','lam = rs(S[t], A[t]) + lam @ fs(S[t], A[t]) + dJda * w\n']],
check:r`
import numpy as np
_k, _ro = [0], rollout
def rollout(*a, **k):
    _k[0] += 1; return _ro(*a, **k)
gradient(np.array([-2.0, -1.0]), 6, 1.5); rollout = _ro
assert _k[0] <= 1, f"gradient played {_k[0]} rollouts. One is enough: go through its steps backwards with the given derivatives, without nudging the weights."
def _num(w, T, shape):
    e = 1e-5
    return np.array([(rollout(w + e * d, T, shape)[2] - rollout(w - e * d, T, shape)[2]) / (2 * e) for d in np.eye(2)])
_g = np.asarray(gradient(np.array([-2.0, -1.0]), 6, 1.5), float)
assert _g.shape == (2,), "gradient should return two numbers, one for each weight."
assert np.any(_g != 0), "gradient still returns zero. Fill in the three TODOs."
for _w, _T, _k in ((np.zeros(2), 2, 1.5), (np.zeros(2), 12, 1.5), (np.array([-2.0, -1.0]), 3, 1.5), (np.array([-2.5, -1.5]), 25, 1.5), (np.array([0.4, -0.7]), 15, -1.5)):
    _g, _n = np.asarray(gradient(_w, _T, _k), float), _num(_w, _T, _k)
    assert np.allclose(_g, _n, rtol=1e-3, atol=1e-6), f"With w = {_w} and T = {_T}, nudging the weights gives a slope of {np.round(_n, 4)}, but gradient returns {np.round(_g, 4)}. " + ("Your version is right for w = 0, where every action is 0. So look at the two parts that vanish there: ra in dJda, and the path through the policy, dJda * w, in lam." if _w.any() else "Check dJda and the three parts of lam.")
print("Correct. Your backward pass agrees with small nudges of the weights.")
`,
after:'On the ridge, 20 steps give a gradient about 700 times larger than 5 steps. In the groove it stops growing, because the ball forgets where it was. The training loop caps the length of each step. Remove the cap: the first step jumps to weights near (-20, -4), and after 300 steps the reward is still about twice as bad.'},

branch:{wrong:[[['t = rng.integers(0, T, size=n)','t = np.zeros(n, int)']],[['return CM * np.linalg.norm(model - world, axis=2).mean(1)[1:]','return CM * np.linalg.norm((model - world).mean(1), axis=1)[1:]']],[['bad = np.flatnonzero(err > tol)\n    return int(bad[0]) if len(bad) else len(err)','return int(np.sum(err <= tol))']]],
title:'How many steps may you imagine?',task:'A model was learned from five runs of the **old** policy. How long may the **new** policy run inside it? `play(step, S, k)` makes `k` moves from every state in `S`, in the model (`step = f`) or in the real world (`step = real`). Fill in three pieces. `branch`: pick `n` random states from the real runs. `drift`: the average distance between model and world after each move, in cm. `longest`: how many moves stay within a tolerance.',
hint:['runs has the shape (number of runs, T + 1, 2). With two arrays of random indices i and t, runs[i, t] gives n states at once.','model - world has the shape (k + 1, n, 2). Take the length over the last axis first, then the average over the n starts. Row 0 is the start itself, where both agree, so leave it out.','return runs[rng.integers(0, len(runs), size=n), rng.integers(0, T, size=n)];  return CM * np.linalg.norm(model - world, axis=2).mean(1)[1:];  bad = np.flatnonzero(err > tol); return int(bad[0]) if len(bad) else len(err)'],
starter:r`import numpy as np
import lab
from lab12 import CM, T, learn_model, play, real

def branch(runs, n, rng):
    """n random real states: any run, any time step from 0 to T - 1. Returns shape (n, 2)."""
    return np.tile(runs[0, 0], (n, 1))              # TODO 1

def drift(f, S, k):
    """Average distance in cm between model and world after 1, 2, ... k moves. Returns k numbers."""
    model, world = play(f, S, k), play(real, S, k)  # each has the shape (k + 1, n, 2), the starts come first
    return np.zeros(k)                              # TODO 2

def longest(err, tol):
    """err[0] is the error after 1 move. The number of moves before err goes above tol for the first time."""
    return 0                                        # TODO 3

rng = np.random.default_rng(0)
f, runs = learn_model(5, rng)                       # five real runs of the old policy: 200 real steps
first = np.tile(runs[0, 0], (300, 1))               # 300 times the state where every run begins
S = branch(runs, 300, rng)
print("error in cm after     1     5    10    20 moves      moves within 0.5, 1 and 2 cm")
for name, start in (("from the start", first), ("from real states", S)):
    err = drift(f, start, 40)
    print(f"{name:17s}" + "".join(f"{err[k - 1]:6.2f}" for k in (1, 5, 10, 20)) + "            ", [longest(err, tol) for tol in (0.5, 1, 2)])
lab.show(runs[0], "black")
for path in play(f, S[:6], 8).swapaxes(0, 1):       # six short imagined runs
    lab.show(path, "red")
`,
solution:[['return np.tile(runs[0, 0], (n, 1))              # TODO 1','i = rng.integers(0, len(runs), size=n)\n    t = rng.integers(0, T, size=n)\n    return runs[i, t]'],['return np.zeros(k)                              # TODO 2','return CM * np.linalg.norm(model - world, axis=2).mean(1)[1:]'],['return 0                                        # TODO 3','bad = np.flatnonzero(err > tol)\n    return int(bad[0]) if len(bad) else len(err)']],
check:r`
import numpy as np
_f, _runs = learn_model(4, np.random.default_rng(7))
_S = np.asarray(branch(_runs, 400, np.random.default_rng(1)), float)
assert _S.shape == (400, 2), f"branch(runs, 400, rng) should return 400 states with 2 numbers each. Yours has the shape {_S.shape}."
_d = np.linalg.norm(_S[:, None, None] - _runs[None], axis=3).reshape(400, -1)
assert _d.min(1).max() < 1e-9, "Every start should be a state out of the real runs."
_i, _t = np.unravel_index(_d.argmin(1), (4, T + 1))
assert len(np.unique(_t)) > 30, f"The starts should be spread over the whole task. Yours use only {len(np.unique(_t))} of the 40 time steps. Draw a time step for each start."
assert _t.max() < T, "Row T is the state after the last move, where the run is over. Draw the time step from 0 to T - 1."
assert len(np.unique(_i[_t > 0])) == 4, "Draw the run at random too. Yours never uses some of the runs."
assert len(np.unique(_d.argmin(1))) > 110, "Draw a run and a time step for each start separately. Yours repeats the same few pairs."
_M, _W = play(_f, _S, 7), play(real, _S, 7)
_ref, _e = CM * np.linalg.norm(_M - _W, axis=2).mean(1), np.asarray(drift(_f, _S, 7), float)
assert _e.shape == (7,), f"drift with k = 7 should return 7 numbers, one after each move. Yours has the shape {_e.shape}. The start itself does not count."
assert not np.allclose(CM * _e, _ref[1:]), "Your distances are in scene units. Multiply by CM to get centimeters."
assert np.allclose(_e, _ref[1:]), f"After 7 moves the average distance should be {_ref[7]:.2f} cm, yours is {_e[-1]:.2f}. Take the length of model - world for each start first, and then average. Otherwise errors to the left and to the right cancel."
for _err, _tol, _n in (([0.1, 0.2, 0.5, 0.9], 0.5, 3), ([0.2, 0.7, 0.4, 0.3], 0.5, 1), ([2.0, 3.0], 1, 0), ([0.1, 0.2], 1, 2)):
    _g = longest(np.array(_err), _tol)
    assert _g == _n, f"For the errors {_err} and a tolerance of {_tol}, the answer is {_n}. Yours is {_g}. Stop at the first error above the tolerance, also if a later one is smaller."
print("Correct. Now you can read off how long an imagined run may be.")
`,
after:'Judged from the start alone, 16 moves look safe if 1 cm is acceptable. That tests a single path. From states all over the task it is 10 moves, and after 20 moves the error is about 3 cm. So measure the error in the states where the imagined runs will begin. On a real arm you cannot replay the new policy everywhere. Play recorded actions through the model and compare with what really followed, in runs that the model was not trained on.'},

dyna:{wrong:[[['s_, a_ = keys[rng.integers(len(keys))]','s_, a_ = s, a']],[['        n_, r_, d_ = model[(s_, a_)]\n','        n_, r_, d_ = model[(s_, a_)]; continue\n']],[['(0 if done else Q[n].max())','(0 if done else Q[s].max())']],[['n_, r_, d_ = model[(s_, a_)]','n_, r_, d_ = grid_step(s_, a_)']]],
title:'Dyna-Q: think 50 times per step',task:'Fill in three pieces of Dyna. `update`: one Q-learning step without a discount, $Q(s,a)\\leftarrow Q(s,a)+\\alpha[r+\\max_{a\'}Q(n,a\')-Q(s,a)]$, with nothing after the end of a run. In `episode`: store what happened in the dictionary `model`, as `model[(s, a)] = (n, r, done)`. Then replay `K` random remembered moves with the same `update`. The replay must not ask `grid_step`, which is the real world.',
hint:['A dictionary entry model[(s, a)] = (n, r, done) is the whole learned model. In this world the same move always has the same result.','For one replay, take a random key out of list(model), look up what followed, and call update with it.','Q[s, a] += ALPHA * (r + (0 if done else Q[n].max()) - Q[s, a]);  model[(s, a)] = (n, r, done);  keys = list(model); then K times: s_, a_ = keys[rng.integers(len(keys))]; n_, r_, d_ = model[(s_, a_)]; update(Q, s_, a_, r_, n_, d_)'],
starter:r`import numpy as np
from lab12 import START, grid_step

ALPHA, EPS = 0.5, 0.1

def update(Q, s, a, r, n, done):
    """One Q-learning step for the move (s, a) that gave reward r and led to n."""
    # TODO 1

def episode(Q, model, K, rng):
    """One real run from START to the tray. Returns the number of real steps."""
    s, steps, done = START, 0, False
    while not done and steps < 3000:
        a = rng.integers(4) if rng.random() < EPS else rng.choice(np.flatnonzero(Q[s] == Q[s].max()))
        n, r, done = grid_step(s, a)
        update(Q, s, a, r, n, done)
        # TODO 2: remember this move in model
        # TODO 3: K times, replay a random remembered move with update

        s, steps = n, steps + 1
    return steps

for K in (0, 5, 50):
    runs = []
    for seed in range(10):
        rng, Q, model = np.random.default_rng(seed), np.zeros((40, 4)), {}
        runs.append([episode(Q, model, K, rng) for _ in range(8)])
    print(f"K = {K:2d}: real steps in runs 1 to 8, average of 10 arms:", np.mean(runs, 0).round().astype(int))
`,
solution:[['    # TODO 1\n','    Q[s, a] += ALPHA * (r + (0 if done else Q[n].max()) - Q[s, a])\n'],['        # TODO 2: remember this move in model\n','        model[(s, a)] = (n, r, done)\n'],['        # TODO 3: K times, replay a random remembered move with update\n','        keys = list(model) if K else []\n        for _ in range(K):\n            s_, a_ = keys[rng.integers(len(keys))]\n            n_, r_, d_ = model[(s_, a_)]\n            update(Q, s_, a_, r_, n_, d_)\n']],
check:r`
import numpy as np
_Q = np.zeros((40, 4)); _Q[1] = [-3, -2, -5, -4]
update(_Q, 0, 2, -1.0, 1, False)
assert abs(_Q[0, 2] + 1.5) < 1e-9, f"With Q(s,a) = 0, r = -1 and a best next value of -2, the new Q is 0.5 * (-1 - 2) = -1.5. Yours is {_Q[0, 2]:.2f}."
update(_Q, 0, 2, -1.0, 1, True)
assert abs(_Q[0, 2] + 1.25) < 1e-9, "When done is True, nothing follows: the target is r alone."
_rng, _Q, _m = np.random.default_rng(1), np.zeros((40, 4)), {}
_n = episode(_Q, _m, 0, _rng)
assert len(_m) > 20 and all(tuple(_m[k]) == grid_step(*k) for k in _m), "model should have one entry model[(s, a)] = (n, r, done) for every tile and move that was tried."
_log, _up, _gs, _c = [], update, grid_step, [0]
def grid_step(s, a):
    _c[0] += 1; return _gs(s, a)
def update(Q, s, a, r, n, done):
    _log.append((int(s), int(a), n, r, done)); _up(Q, s, a, r, n, done)
_rng, _Q, _m = np.random.default_rng(1), np.zeros((40, 4)), {}
_n = episode(_Q, _m, 7, _rng); update, grid_step = _up, _gs
assert _c[0] == _n, f"Imagined moves must not use the real world. This run had {_n} real steps, and grid_step was called {_c[0]} times. Look up what followed in model."
assert len(_log) == 8 * _n, f"With K = 7 there are 8 updates per real step: one real and seven imagined. I counted {len(_log) / _n:.1f}."
_im = _log[-7:]
assert len({q[:2] for q in _im}) > 2, "The replayed moves should be drawn at random from everything in model, not only the last move."
assert all((q[2], q[3], q[4]) == tuple(grid_step(q[0], q[1])) for q in _log), "A replayed move should use the n, r and done that are stored for it."
_r = {}
for _K in (0, 50):
    _all = []
    for _s in range(6):
        _g, _Q, _m = np.random.default_rng(_s + 20), np.zeros((40, 4)), {}
        _all.append([episode(_Q, _m, _K, _g) for _ in range(6)])
    _r[_K] = np.mean(_all, 0)[2:].mean()
assert _r[50] < 0.5 * _r[0], f"In runs 3 to 6, K = 50 should need less than half the real steps of K = 0. Yours: {_r[50]:.0f} against {_r[0]:.0f}."
print(f"Correct. Runs 3 to 6 take {_r[50]:.0f} real steps on average with K = 50, and {_r[0]:.0f} without imagination.")
`,
after:'Each real step costs as much as before. With imagined updates the arm learns more from it, and this already shortens the first run (94 steps with K = 50, 157 without). In a big world, the table becomes a network, and the remembered moves come from a learned model that can also predict moves nobody tried.'},

sf:{wrong:[[['phi + (0 if done else GAMMA * P[n, pi[n]])','phi + (0 if done else P[n, pi[n]])']],[['np.max([P @ w for P in PSI], 0).argmax(1)','PSI[int(np.argmax([(P @ w).max(1).mean() for P in PSI]))].dot(w).argmax(1)']],[['np.linalg.lstsq(F, R, rcond=None)[0]','np.ones(3)']],[['GAMMA * P[n, pi[n]]','GAMMA * P[n, pi[s]]']]],
title:'Old policies, new reward: successor features',task:'Two old policies bring a part to tray A or tray B and ignore a spill in between. Fill in `successor`: repeat $\\psi(s,a)=\\phi+\\gamma\\,\\psi(n,\\pi(n))$, with nothing after the end. Fill in `fit_reward`: find $w$ with $\\phi^\\top w\\approx r$ by least squares from a few rewards. Fill in `combine`: on every tile, take the move with the highest $\\psi^\\top w$ over **both** policies.',
hint:['One sweep goes over all tiles and moves: n, phi, done = tray_step(s, a). The new psi[s, a] is phi plus gamma times psi at the next tile, with the move that pi makes there.','np.linalg.lstsq(F, R, rcond=None)[0] solves the least squares problem. P @ w turns the array (tiles, moves, 3) into (tiles, moves).','P[s, a] = phi + (0 if done else GAMMA * P[n, pi[n]]);  w = np.linalg.lstsq(F, R, rcond=None)[0];  np.max([P @ w for P in PSI], 0).argmax(1)'],
starter:r`import numpy as np
from lab12 import tray_step, best_policy, run_value

GAMMA = 0.9

def successor(pi):
    """psi[s, a] = discounted sum of the features when the first move is a and pi does the rest."""
    P = np.zeros((40, 4, 3))
    for sweep in range(60):
        for s in range(40):
            for a in range(4):
                n, phi, done = tray_step(s, a)
                # TODO 1

    return P

def fit_reward(F, R):
    """Rows of F are features, R the rewards that were seen with them. Returns w, three numbers."""
    return np.zeros(3)                         # TODO 2

def combine(PSI, w):
    """The best move on every tile, over all policies in PSI. Returns 40 moves."""
    return np.zeros(40, int)                   # TODO 3

old = [best_policy(np.array([1.0, 0, 0])), best_policy(np.array([0, 1.0, 0]))]
PSI = [successor(pi) for pi in old]

rng = np.random.default_rng(0)
true_w = np.array([1.0, 1.0, -1.0])            # the new task: both trays pay, the spill costs
F = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]] * 5, float)
w = fit_reward(F, F @ true_w + 0.05 * rng.normal(size=20))
print("w from 20 noisy rewards:", np.round(w, 2))
for name, pi in (("old policy A", old[0]), ("old policy B", old[1]), ("best of both per tile", combine(PSI, w)), ("learned from scratch", best_policy(true_w))):
    print(f"{name:22s} average return {run_value(pi, true_w):6.2f}")
`,
solution:[['                # TODO 1\n','                P[s, a] = phi + (0 if done else GAMMA * P[n, pi[n]])\n'],['return np.zeros(3)                         # TODO 2','return np.linalg.lstsq(F, R, rcond=None)[0]'],['return np.zeros(40, int)                   # TODO 3','return np.max([P @ w for P in PSI], 0).argmax(1)']],
check:r`
import numpy as np
_pi = best_policy(np.array([1.0, 0, 0])); _P = successor(_pi)
assert np.shape(_P) == (40, 4, 3), "successor should return an array (40 tiles, 4 moves, 3 features)."
assert abs(_P[1, 3, 0] - 1) < 1e-6, "Tile 1 is next to tray A. The move to the left reaches it, so the first feature should be 1."
assert abs(_P[32, 0, 0] - 0.9 ** 3) < 1e-6, f"From tile 32, policy A reaches the tray with its fourth move, so psi should be 0.9 ** 3 = 0.729. Yours is {_P[32, 0, 0]:.3f}. Did you use GAMMA?"
assert _P[37, 0, 2] > 1, "From tile 37, policy A crosses two spill tiles. The third feature should count them, with a discount."
_L = successor(np.full(40, 3))
assert np.allclose(_L[37, 3], 0), "A policy that always moves left never leaves the front row from tile 37, so all its features there should be 0. After the first move, use the move that pi makes, not the best one."
_z = np.random.default_rng(1).integers(4, size=40); _Q = successor(_z)
for _s, _a in ((21, 2), (9, 1), (27, 0), (14, 3), (30, 1), (17, 0)):
    _t, _b, _d, _c, _x = _s, _a, False, 1.0, np.zeros(3)
    while not _d and _c > 1e-9:
        _t, _f, _d = tray_step(_t, _b); _x = _x + _c * _f; _c *= 0.9; _b = _z[_t]
    assert np.allclose(_Q[_s, _a], _x, atol=0.03), f"For a policy with random moves, psi at tile {_s} and move {_a} should be {np.round(_x, 2)}. Yours is {np.round(_Q[_s, _a], 2)}. The second move is made on the next tile n, so it is pi[n]."
_g = np.random.default_rng(3); _F = _g.normal(size=(30, 3)); _w = np.array([0.7, -0.4, 1.3])
assert np.allclose(fit_reward(_F, _F @ _w), _w, atol=1e-6), "fit_reward should find the weights that turn the features into the rewards."
_Z = [_P, successor(best_policy(np.array([0, 1.0, 0])))]
for _w in (np.array([1.0, 1.0, -1.0]), np.array([1.0, 0.5, 0.0]), np.array([1.0, 0.2, -1.0])):
    _m = np.asarray(combine(_Z, _w)); _q = np.max([p @ _w for p in _Z], 0)
    assert _m.shape == (40,), "combine should return one move for each of the 40 tiles."
    _bad = [s for s in range(1, 40) if s != 7 and _q[s, _m[s]] < _q[s].max() - 1e-9]
    assert not _bad, f"With w = {_w}, tile {_bad[0]} does not take the best move over both policies. Compare all 2 x 4 numbers on each tile, not only those of one policy."
print("Correct. The combination avoids the spill, and no policy was ever trained to do that.")
`,
after:'Here the combination equals learning from scratch. That is luck of the layout. Set true_w to [1, 0, -1] and compare again: the right half would need a way around the spill to tray A, and no old policy knows one.'},

filter:{wrong:[[['b = b @ P if t else b','b = b']],[['b = b * likelihood(o)','b = b * likelihood(o) if o is not None else np.full(60, 1 / 60)']],[['b = b @ P if t else b','b = np.full(60, 1 / 60)']]],
title:'An encoder with a memory',task:'A block slides through a tunnel. The hidden state $z$ is one of 60 values: 30 places times 2 speeds. Fill in `history`, the exact version of $q(z_t|o_{1:t})$. For each reading: push the belief `b` through the dynamics `P` (not before the first reading), multiply it by the chance of the reading, and divide by the sum.',
hint:['P[z, z2] is the chance that z is followed by z2, so the pushed belief is b @ P.','likelihood(o) also works for o = None. It then says: the block is somewhere in the tunnel.','if t: b = b @ P;  b = b * likelihood(o);  b = b / b.sum();  B.append(b)'],
starter:r`import numpy as np
from lab12 import tunnel, tunnel_run, likelihood

P = tunnel()
PLACE, SPEED = np.arange(60) // 2, np.arange(60) % 2

def single(O):
    """q(z_t | o_t): each belief uses one reading only."""
    B = np.array([likelihood(o) for o in O])
    return B / B.sum(1, keepdims=True)

def history(O):
    """q(z_t | o_1 ... o_t): the belief after each reading, one row per step."""
    b, B = np.full(60, 1 / 60), []
    for t, o in enumerate(O):
        # TODO: push b (from the second reading on), weigh it, normalize

        B.append(b)
    return np.array(B)

rng = np.random.default_rng(0)
err = {"one reading": [], "all readings so far": []}
for _ in range(100):
    X, V, O = tunnel_run(rng)
    for name, B in (("one reading", single(O)), ("all readings so far", history(O))):
        hid = np.array([o is None for o in O])
        e = np.abs(B @ PLACE - X)
        err[name].append([e[~hid].mean(), e[hid].mean() if hid.any() else np.nan, np.abs(B[-1] @ SPEED - V[-1])])
for name, e in err.items():
    a = np.nanmean(e, 0)
    print(f"{name:20s} place error outside {a[0]:.2f}, in the tunnel {a[1]:.2f}   speed error at the end {a[2]:.2f}")
`,
solution:[['        # TODO: push b (from the second reading on), weigh it, normalize\n','        b = b @ P if t else b\n        b = b * likelihood(o)\n        b = b / b.sum()\n']],
check:r`
import numpy as np
from itertools import product
_rng = np.random.default_rng(5); _X, _V, _O = tunnel_run(_rng)
_B = np.asarray(history(_O), float)
assert _B.shape == (len(_O), 60), "history should return one row of 60 numbers for each reading."
assert np.all(np.isfinite(_B)), "At some reading the belief is 0 everywhere, so dividing by the sum gives nan. Push b through the dynamics, b @ P, before every reading after the first."
assert np.allclose(_B.sum(1), 1), "Every belief has to add up to 1. Divide by the sum after each reading."
assert np.allclose(_B[0], single(_O)[0]), "After the first reading there is no history yet, so the belief equals the one from a single reading."
_a = likelihood(3) / 60; _a = (_a @ P) * likelihood(4); _a = (_a @ P) * likelihood(6); _a /= _a.sum()
_h = np.asarray(history([3, 4, 6]))[-1]
assert np.allclose(_h, _a), "For the readings 3, 4, 6 the last belief is wrong. Push b through P between two readings, then multiply by the likelihood."
_c = np.asarray(history([10, 11, None, None, None]))[-1]
assert _c[PLACE < 12].sum() < 1e-9 and np.ptp(_c[(PLACE >= 12) & (PLACE < 20)]) > 0.01, "In the tunnel the belief should keep moving with the block. Yours forgets where the block went in."
print("Correct. The memory finds the speed, and it follows the block through the tunnel.")
`,
after:'With a single reading the speed error stays at 0.5, which is a coin flip. The history finds the speed from the way the readings move. A learned encoder, for example an LSTM, has to discover this kind of bookkeeping from data.'}};
