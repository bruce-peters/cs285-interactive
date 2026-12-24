// Python exercises for Lecture 11.
const r=String.raw;
export const labs={
loop:{wrong:[[['X.T @ (S2 - S)','X.T @ S2']],[['plan(f, s, T - t)[0]','plan(f, s, T)[0]']],[['np.vstack([data[i], new[i]])','new[i]']]],
title:'Learn a model, plan, run, repeat',task:'The block must reach the ring, and a belt that the model has never seen drags it sideways. Fill in three pieces. `fit`: ridge regression from `features(S, A)` to the **change** `S2 - S`, which is $W=(X^\\top X+\\text{REG})^{-1}X^\\top(S_2-S)$. `run`: when `replan` is on, make a new plan before every move, for the moves that are left. `learn`: add the moves of each run to the data.',
hint:['np.linalg.solve(M, Y) gives the W with M W = Y. The model returned by fit adds the predicted change to the state.','At step t there are T - t moves left, and a plan is made with plan(f, s, T - t). Only its first row is used before the next plan.','W = np.linalg.solve(X.T @ X + REG, X.T @ (S2 - S)); a = plan(f, s, T - t)[0]; data = [np.vstack([data[i], new[i]]) for i in range(3)]'],
starter:r`import numpy as np
import lab
from lab11 import CM, START, GOAL, T, REG, SEEN, real, features, random_moves, plan

def fit(S, A, S2):
    """Learn a model from moves S -> S2 made with actions A. Returns f(s, a), the predicted next state."""
    X = features(S, A)                          # shape (N, 63)
    W = np.zeros((63, 2))                       # TODO 1: ridge regression to the change S2 - S
    return lambda s, a: np.asarray(s) + (features(s, a) @ W)[0]

def run(f, replan, rng):
    """One real run of T moves with plans from the model f. Returns S, A, S2 of this run."""
    s, S, A, S2 = START.copy(), [], [], []
    moves = plan(f, s, T)
    for t in range(T):
        if replan:
            a = moves[t]        # TODO 2: plan again from s for the moves that are left. Use the first move
        else:
            a = moves[t]
        q = real(s, a) + SEEN * rng.normal(size=2)
        S.append(s); A.append(a); S2.append(q)
        s = q
    return np.array(S), np.array(A), np.array(S2)

def learn(replan, rounds, seed=0):
    """Returns the miss in cm of every round, and the last run."""
    rng, data, miss = np.random.default_rng(seed), list(random_moves()), []
    for _ in range(rounds):
        new = run(fit(*data), replan, rng)
        miss.append(CM * np.linalg.norm(new[2][-1] - GOAL))
        # TODO 3: add the moves of this run to data

    return miss, new

for replan in (False, True):
    miss, last = learn(replan, 5)
    print("replan every move:" if replan else "plan once:        ", "miss per round (cm):", np.round(miss, 1))
    lab.show(np.vstack([last[0], last[2][-1:]]), "red" if replan else "black")
`,
solution:[['W = np.zeros((63, 2))                       # TODO 1: ridge regression to the change S2 - S','W = np.linalg.solve(X.T @ X + REG, X.T @ (S2 - S))'],['            a = moves[t]        # TODO 2: plan again from s for the moves that are left. Use the first move','            a = plan(f, s, T - t)[0]'],['        # TODO 3: add the moves of this run to data\n','        data = [np.vstack([data[i], new[i]]) for i in range(3)]\n']],
check:r`
import numpy as np
_S, _A, _Q = random_moves(120, seed=3)
_f = fit(_S, _A, _Q)
_e = np.mean([np.linalg.norm(_f(s, a) - q) for s, a, q in zip(_S, _A, _Q)]) * CM
assert np.shape(_f(_S[0], _A[0])) == (2,), "fit should return a function that gives a next state with 2 numbers."
assert _e < 0.15, f"On its own data the model should be off by less than 0.15 cm per move, yours by {_e:.2f} cm. Do you regress the change S2 - S?"
_g = random_moves(60, seed=5); _X = features(_S, _A); _W = np.linalg.solve(_X.T @ _X + REG, _X.T @ (_Q - _S))
_e = max(np.abs(_f(s, a) - s - (features(s, a) @ _W)[0]).max() for s, a in zip(_g[0], _g[1])) * CM
assert _e < 0.01, f"On new moves your model differs from the ridge regression in the task by up to {_e:.2f} cm. Add REG, as it is, to X.T @ X."
_calls, _first, _plan = [], [], plan
def plan(f, s, n, *a):
    p = _plan(f, s, n, *a) * np.where(np.arange(n) == 0, 1, 1.2)[:, None]      # the first move differs from the rest
    _calls.append((np.array(s, float), n)); _first.append(p[0]); return p
_r = run(_f, True, np.random.default_rng(0)); _n = [c[1] for c in _calls]; _c = list(_calls); _calls.clear(); _p = np.array(_first[-T:])
_o = run(_f, False, np.random.default_rng(0)); _m = len(_calls)
plan = _plan
assert len(_n) >= T, f"With replan on, there should be a new plan before every one of the {T} moves. I counted {len(_n)}."
assert _n[-1] == 1 and _n[-2] == 2, "The last plan should cover the 1 move that is left, the one before it 2 moves. Use T - t."
assert np.allclose(_c[-1][0], _r[0][-1]), "Each new plan must start from the state where the block really is."
assert np.allclose(_r[1], _p), "With replan on, every action should be the first move of the newest plan. The other moves of the plan are thrown away."
assert _m == 1, "With replan off, the first plan must be used until the end."
a, _ = learn(False, 5); b, _ = learn(True, 2)
assert a[0] > 5, "The very first run with a single plan should miss by several cm, because the belt is unknown."
assert a[-1] < 1.5, f"After 5 rounds of adding data, planning once should miss by less than 1.5 cm. Yours misses by {a[-1]:.1f} cm. Is the new data added to the old data?"
assert b[0] < 1.0, f"With replanning, even the first run should end within 1 cm. Yours: {b[0]:.1f} cm."
_seen, _fit = [], fit
def fit(S, A, S2):
    _seen.append(len(S)); return _fit(S, A, S2)
learn(False, 3); fit = _fit
assert _seen[:3] == [80, 80 + T, 80 + 2 * T], f"The data should grow by {T} moves per round: 80, {80 + T}, {80 + 2 * T}. Yours: {_seen[:3]}. Keep the old data, and append S, A and S2."
`,after:'Planning once needs a model that is right along the whole path, so it takes a few rounds of data. Replanning hides most of the model error in the first round already. Adding data and replanning fix different things, and version 1.5 uses both.'},

edge:{wrong:[[['w = rng.normal(m, s, n)','w = np.full(n, m)']],[['+ SLIDE * rng.normal(size=n)','']],[['return np.where(x < EDGE, x, -PRICE).mean()','return np.where(x.mean() < EDGE, x.mean(), -PRICE)']]],
title:'Expected reward next to an edge',task:'A pushed block slides `w * a` cm plus noise, and the arm knows `w` only as "`m` give or take `s`". Write `expected_reward`: draw `n` possible worlds (a gain from $\\mathcal N(m,s^2)$ and a slide noise with std `SLIDE`), work out where the block stops in each, score each stop with `x` on the table and `-PRICE` if `x` reaches `EDGE`, and return the average **reward**.',
hint:['Two things are unknown: the gain w, which is one number per world, and the noise of this slide. Draw n values of each.','x = w * a + SLIDE * noise is an array with n stops. Turn it into n rewards with np.where, then average.','w = rng.normal(m, s, n); x = w * a + SLIDE * rng.normal(size=n); return np.where(x < EDGE, x, -PRICE).mean()'],
starter:r`import numpy as np
import lab

EDGE, PRICE, SLIDE = 53.0, 100.0, 2.0          # cm to the edge, price of a fall, noise of one slide in cm

def posterior(a, x):
    """Best guess and spread of the gain w after pushes a with slides x (prior: 1 give or take 0.5)."""
    p = 4 + np.sum(np.square(a)) / SLIDE ** 2
    return (4 + np.dot(a, x) / SLIDE ** 2) / p, p ** -0.5

def expected_reward(a, m, s, rng, n=4000):
    # TODO: average reward of push a over n possible worlds
    return m * a

def best_push(m, s):
    pushes = np.arange(20, 65, 0.5)
    return max(pushes, key=lambda a: expected_reward(a, m, s, np.random.default_rng(0)))

rng = np.random.default_rng(1)                  # the real world: w = 1
a = [10.0, 14.0, 18.0]
x = [q + SLIDE * rng.normal() for q in a]
for i in range(8):
    m, s = posterior(a, x)
    push = best_push(m, s)
    stop = push + SLIDE * rng.normal()
    print(f"run {i + 1}:  w = {m:.3f} +- {s:.3f}   aim {EDGE - m * push:5.1f} cm before the edge   " + ("fell" if stop >= EDGE else f"stopped {EDGE - stop:.1f} cm before it"))
    a.append(push); x.append(stop)
`,
solution:[['    # TODO: average reward of push a over n possible worlds\n    return m * a','    w = rng.normal(m, s, n)\n    x = w * a + SLIDE * rng.normal(size=n)\n    return np.where(x < EDGE, x, -PRICE).mean()']],
check:r`
import numpy as np
from math import erf, exp, pi, sqrt
def _true(a, m, s):
    d = sqrt((s * a) ** 2 + SLIDE ** 2); z = (EDGE - m * a) / d; P = 0.5 * (1 + erf(z / sqrt(2)))
    return m * a * P - d * exp(-z * z / 2) / sqrt(2 * pi) - PRICE * (1 - P)
g = lambda a, m, s: float(expected_reward(a, m, s, np.random.default_rng(2), 60000))
assert abs(g(20, 1.0, 0.05) - 20) < 0.3, f"A gentle push of 20 never falls, so its expected reward is 20. Yours is {g(20, 1.0, 0.05):.1f}."
v, w = g(51, 1.0, 0.0), _true(51, 1.0, 0.0)
assert abs(v - w) < 2, f"With a known gain (s = 0), a push of 51 should score {w:.1f} because of the slide noise. Yours scores {v:.1f}."
v, w = g(45, 1.0, 0.08), _true(45, 1.0, 0.08)
assert abs(v - w) < 1.5, f"With m = 1 and s = 0.08, a push of 45 should score {w:.1f}. Yours scores {v:.1f}. Does every world get its own gain?"
v, w = g(60, 1.0, 0.2), _true(60, 1.0, 0.2)
assert abs(v - w) < 2, f"With s = 0.2, a push of 60 should score {w:.1f}, because in some worlds the block stops early. Yours: {v:.1f}. Give each world its own reward, and average only at the end."
assert 40 < best_push(1.0, 0.08) < 47 and 46 < best_push(1.0, 0.01) < 49, "The best push should be careful with an uncertain gain (about 44) and closer to the edge with a known one (about 48)."
`,after:'The reward of the average stop would be 51 for a push of 51. The average of the rewards is far lower, because the falls are in the average. Uncertainty about the gain shrinks with data. The 2 cm of slide noise stays, and so does a part of the safety margin.'},

ens:{wrong:[[['i = rng.integers(len(x), size=len(x))','i = rng.permutation(len(x))']],[['noise = np.sqrt((sd ** 2).mean(0))','noise = np.sqrt((sd ** 2).mean(0) + mu.var(0))']],[['doubt = mu.std(0)','doubt = sd.std(0)']]],
title:'Bootstrap ensemble',task:'Fill in two pieces. `ensemble`: train every model on its own resampled data set, `len(x)` examples drawn **with replacement**. `split`: from the predicted means `mu` and noise levels `sd` of all models, both of shape (models, points), return the noise, $\\sqrt{\\frac1N\\sum_i\\sigma_i^2}$, and the disagreement, the standard deviation of the means over the models.',
hint:['With replacement means that the same example can be drawn twice and others are left out. rng.integers(n, size=n) gives n random positions.','Both results have one number per point, so average over axis 0, the models.','i = rng.integers(len(x), size=len(x)); models.append(train(x[i], y[i])), and noise = np.sqrt((sd ** 2).mean(0)); doubt = mu.std(0)'],
starter:r`import numpy as np
import lab

truth = lambda x: 0.75 * np.sin(2.6 * x) + 0.25 * x     # how far a block slides for push speed x
CENTERS = np.linspace(-1.3, 1.3, 12)
phi = lambda x: np.hstack([np.ones((len(x), 1)), np.exp(-((x[:, None] - CENTERS) ** 2) / (2 * 0.25 ** 2))])

def train(x, y):
    """One small model, almost without regularization. Returns weights and its own noise level."""
    P = phi(x)
    w = np.linalg.solve(P.T @ P + 1e-3 * np.eye(13), P.T @ y)
    return w, np.sqrt(np.mean((P @ w - y) ** 2) * len(x) / max(1, len(x) - 7))

def ensemble(x, y, n, rng):
    models = []
    for _ in range(n):
        # TODO 1: draw a new data set of the same size, with replacement
        models.append(train(x, y))
    return models

def predict(models, q):
    P = phi(q)
    return np.array([P @ w for w, _ in models]), np.array([np.full(len(q), s) for _, s in models])

def split(mu, sd):
    """mu, sd: shape (models, points). Returns noise and disagreement, one number per point."""
    noise = np.zeros(mu.shape[1])                       # TODO 2
    doubt = np.zeros(mu.shape[1])                       # TODO 3
    return noise, doubt

rng, q = np.random.default_rng(0), np.array([-0.7, 0.35, -0.15, 0.95])
for n in (20, 80, 320):
    x = np.where(np.arange(n) % 2, rng.uniform(-0.95, -0.45, n), rng.uniform(0.15, 0.55, n))
    y = truth(x) + 0.1 * rng.normal(size=n)
    noise, doubt = split(*predict(ensemble(x, y, 10, rng), q))
    print(f"{n:4d} pushes   " + "   ".join(f"x={v:5.2f}: noise {a:.2f} doubt {b:.2f}" for v, a, b in zip(q, noise, doubt)))
print("data was collected around -0.7 and 0.35 only")
`,
solution:[['        models.append(train(x, y))','        i = rng.integers(len(x), size=len(x))\n        models.append(train(x[i], y[i]))'],['noise = np.zeros(mu.shape[1])                       # TODO 2','noise = np.sqrt((sd ** 2).mean(0))'],['doubt = np.zeros(mu.shape[1])                       # TODO 3','doubt = mu.std(0)']],
check:r`
import numpy as np
g = np.random.default_rng(1)
_mu, _sd = g.normal(size=(6, 4)), g.uniform(0.1, 0.9, size=(6, 4))
a, b = split(_mu, _sd)
assert np.shape(a) == (4,) and np.shape(b) == (4,), "split should return one noise and one disagreement for each point."
assert np.allclose(b, _mu.std(0)), "The disagreement is the standard deviation of the means over the models (axis 0)."
assert np.allclose(a, np.sqrt((_sd ** 2).mean(0))), "The noise averages the variances sd ** 2 of the models and then takes the root. It does not contain the disagreement."
_x, _seen, _train = np.linspace(-0.9, 0.5, 60), [], train
def train(x, y):
    _seen.append((np.array(x), np.array(y))); return _train(x, y)
_m = ensemble(_x, 2 * _x, 12, g); train = _train
assert len(_m) == 12 and len(_seen) == 12, "Train one model per member of the ensemble."
assert all(len(x) == 60 for x, _ in _seen), "Each resampled data set should have as many examples as the original."
_u = np.mean([len(np.unique(x)) for x, _ in _seen]) / 60
assert _u < 0.75, f"On average {_u:.0%} of the examples appear in each data set. When you draw with replacement it is about 63%, because some are drawn twice."
assert _u > 0.5, f"On average only {_u:.0%} of the examples appear in each data set. It should be about 63%."
assert all(np.allclose(y, 2 * x) for x, y in _seen), "Pick the same positions from x and from y, so that each push keeps its own slide."
assert len({tuple(x) for x, _ in _seen}) == 12, "Draw a new data set for every model."
assert any(_x[-1] in x for x, _ in _seen), "The last example was never drawn. rng.integers(n) already stops at n - 1, so give it len(x)."
_y = truth(_x) + 0.1 * g.normal(size=60)
_, d = split(*predict(ensemble(_x, _y, 10, g), np.array([-0.4, 1.0])))
assert d[1] > 3 * d[0], "Far from the data the models should disagree much more than on the data."
`,after:'More pushes at the two known places shrink the doubt there and leave the noise at about 0.10. In the gap and on the right, the doubt stays large. A planner can use it: noise has to be lived with, and doubt can be removed by collecting data in that place.'},

plan:{wrong:[[['return np.mean([reward(rollout(d, A)) for d in models])','return reward(rollout(lambda x: np.mean([d(x) for d in models]), A))']],[['return np.mean([reward(rollout(d, A)) for d in models])','return max(reward(rollout(d, A)) for d in models)']],[['np.array([0, drag(s[0] + a[0] / 2)])','0']],[['s = s + a + np','s += a + np']]],
title:'Plan with all the models',task:'An unknown drag pushes the block sideways, and two mugs are in the way. Write `rollout`: each move changes the state to `s + a + [0, drag(x)]` with `x` halfway through the move, `s[0] + a[0] / 2`. Then write `score`: play the whole sequence `A` through **each** model on its own, and average the rewards, $J=\\frac1N\\sum_i\\sum_t r(s_{t,i},a_t)$.',
hint:['rollout starts at GO, makes one step per row of A, and returns all 13 states, the first one included.','Every model carries its own state from start to end. Never mix the states of different models. Only the final rewards are averaged.','s = s + a + np.array([0, drag(s[0] + a[0] / 2)]); path.append(s), and: return np.mean([reward(rollout(d, A)) for d in models])'],
starter:r`import numpy as np
import lab
from lab11 import GO, true_drag, drag_models, candidates, reward     # reward(path): -8 for touching a mug

def rollout(drag, A):
    """Play the moves A, shape (12, 2), through one model. Returns the 13 states."""
    s, path = GO.copy(), [GO.copy()]
    for a in A:
        # TODO 1: the next state under this model
        path.append(s)
    return np.array(path)

def score(models, A):
    # TODO 2: average reward of A over the models, each with its own rollout
    return 0.0

def best(models, options):
    return options[int(np.argmax([score(models, A) for A in options]))]

options = candidates()
for n in (1, 8):
    real = []
    for seed in range(10):                                # ten ensembles with different random starts
        A = best(drag_models(n, seed), options)
        real.append(reward(rollout(true_drag, A)))
        if seed == 0:
            lab.show(rollout(true_drag, A), "black" if n == 1 else "red")
    print(f"{n} model{'s' if n > 1 else ' '}:  average real reward {np.mean(real):5.1f}   runs that touch a mug: {sum(np.array(real) < -8)} of 10")
`,
solution:[['        # TODO 1: the next state under this model\n','        s = s + a + np.array([0, drag(s[0] + a[0] / 2)])\n'],['    # TODO 2: average reward of A over the models, each with its own rollout\n    return 0.0','    return np.mean([reward(rollout(d, A)) for d in models])']],
check:r`
import numpy as np
_A = np.tile([0.25, 0.0], (12, 1))
_p = rollout(lambda x: 0.0, _A)
assert np.shape(_p) == (13, 2) and np.allclose(_p[0], GO) and np.allclose(_p[-1], GO + [3.0, 0]), "Without drag, 12 moves of 0.25 should move the block by 3.0. Return all 13 states."
assert np.allclose(_p, GO + np.arange(13)[:, None] * [0.25, 0]), "The last state is right and the states before it are not. s += ... changes the array that is already in path. Write s = s + ..."
_p = rollout(lambda x: 0.1 * (x + 2), _A)
assert np.allclose(_p[-1][0], GO[0] + 3.0), "The drag pushes sideways only. Add it to the second number of the state: [0, drag(x)]."
assert np.allclose(_p[-1][1], GO[1] + 2.34), f"With drag(x) = 0.1 * (x + 2), this path should end 2.34 further to the front, yours {_p[-1][1] - GO[1]:.2f}. Ask the model halfway through the move, at s[0] + a[0] / 2."
_up, _dn = (lambda x: 0.05), (lambda x: -0.05)
_want = (reward(rollout(_up, _A)) + reward(rollout(_dn, _A))) / 2
_got = score([_up, _dn], _A)
assert abs(_got - _want) < 1e-9, f"For two models that drag in opposite directions, the score should be {_want:.2f}. Yours is {_got:.2f}. Give each model its own rollout, then average the rewards."
assert abs(score([_up], _A) - reward(rollout(_up, _A))) < 1e-9, "With one model, the score is the reward of its rollout."
_m = drag_models(6, 3)
assert abs(score(_m, options[60]) - np.mean([reward(rollout(d, options[60])) for d in _m])) < 1e-9, "The score should be the mean over all models."
`,after:'Averaging the predictions of the models at each step looks like the same idea, and it fails: the average path can run cleanly through the gap while the paths of the single models hit a mug on either side. The reward has to be computed inside each possible world, and averaged after that.'},

latent:{wrong:[[['dynamics = ((f(s, a) - g(o2)) ** 2).sum(1).mean()','dynamics = ((f(s, a) - s) ** 2).sum(1).mean()']],[['        s = f(s, a)\n','        s = f(g(first), a)\n']],[['s = g(first)\n    out = [h(s)]','s = g(first)\n    out = [h(f(s, moves[0]))]']]],
title:'Imagine in two numbers',task:'You get an encoder `g`, a decoder `h` and a transition `f`. Write `terms`: the picture error $\\|h(s)-o\\|^2$ and the dynamics error $\\|f(s,a)-g(o\')\\|^2$ with $s=g(o)$, each summed over the entries of one example and averaged over the batch. Then write `imagine`: encode the **first** picture only, apply `f` once per move, and decode every state.',
hint:['For a batch, arrays have shape (N, 64) and (N, 2). Square, sum over axis 1, then take the mean.','imagine never looks at later pictures. It keeps one state s and replaces it by f(s, a) for each move.','s = g(o); picture = ((h(s) - o) ** 2).sum(1).mean(); dynamics = ((f(s, a) - g(o2)) ** 2).sum(1).mean(), and: for a in moves: s = f(s, a); out.append(h(s))'],
starter:r`import numpy as np
import lab
import lab11
from lab11 import CM, picture, where        # picture(p): 64 pixels for a block at p. where(o): position seen in a picture

def terms(g, h, f, o, a, o2):
    """o, o2: pictures (N, 64) before and after the moves a (N, 2). Returns (picture error, dynamics error)."""
    # TODO 1
    return 0.0, 0.0

def imagine(g, h, f, first, moves):
    """first: one picture (1, 64). moves: (T, 2). Returns T + 1 imagined pictures, shape (T + 1, 64)."""
    s = g(first)
    out = [h(s)]
    for a in moves:
        # TODO 2: move on inside the latent space, without looking at a new picture
        out.append(h(s))
    return np.vstack(out)

g, h, f = lab11.train()                     # encoder, decoder and transition, trained together (about a second)
rng = np.random.default_rng(1)
p = rng.uniform(-0.6, 0.6, (200, 2)); a = rng.uniform(-0.3, 0.3, (200, 2))
print("picture error %.3f   dynamics error %.4f" % terms(g, h, f, picture(p), a, picture(p + a)))
miss = []
for start in rng.uniform(-0.2, 0.2, (60, 2)):
    turn = rng.uniform(0, 6.28) + 0.25 * np.arange(8)
    moves = 0.15 * np.stack([np.cos(turn), np.sin(turn)], 1)
    real = np.vstack([start, start + np.cumsum(moves, 0)])
    seen = where(imagine(g, h, f, picture(real[:1]), moves))
    miss.append(CM * np.linalg.norm(seen - where(picture(real)), axis=1))
print("average error after 0, 1, 2, ... 8 imagined moves (cm):", np.mean(miss, 0).round(1))
lab.show(real, "black")
lab.show(seen, "red")
`,
solution:[['    # TODO 1\n    return 0.0, 0.0','    s = g(o)\n    picture = ((h(s) - o) ** 2).sum(1).mean()\n    dynamics = ((f(s, a) - g(o2)) ** 2).sum(1).mean()\n    return picture, dynamics'],['        # TODO 2: move on inside the latent space, without looking at a new picture\n','        s = f(s, a)\n']],
check:r`
import numpy as np
_g = lambda o: np.atleast_2d(o)[:, :2] * 2.0
_h = lambda s: np.hstack([np.atleast_2d(s) / 2, np.zeros((len(np.atleast_2d(s)), 1))])
_f = lambda s, a: np.atleast_2d(s) + 2 * np.atleast_2d(a) + 1
_o, _a, _o2 = np.array([[1.0, 2, 3], [0, 1, 1]]), np.array([[0.5, 0], [0, 0.5]]), np.array([[1.0, 2, 0], [3, 1, 0]])
_p, _d = terms(_g, _h, _f, _o, _a, _o2)
assert abs(_p - 5.0) < 1e-9, f"For the small test model the picture error should be 5.0, yours is {_p:.2f}. Sum over the pixels, then average over the examples."
assert abs(_d - 17.0) < 1e-9, f"For the small test model the dynamics error should be 17.0, yours is {_d:.2f}. Compare f(s, a) with the encoded next picture g(o2)."
_m = np.array([[0.5, 0], [0, 1.0], [-0.5, 0.5]])
_h1 = lambda s: _h(np.atleast_2d(s) + 2)
_i = imagine(_g, _h1, _f, np.array([[1.0, 2, 3]]), _m)
assert np.shape(_i) == (4, 3), f"3 moves should give 4 pictures, yours gives shape {np.shape(_i)}."
assert np.allclose(_i[0], [2, 3, 0]), "The first imagined picture is the decoded code of the first real picture, before any move."
assert np.allclose(_i[:, :2], [[2, 3], [3, 3.5], [3.5, 5], [3.5, 6]]), "Apply f to the state from the step before, one move at a time. Stay in the latent space: do not encode a painted picture again."
`,after:'The model looked once and then ran eight moves in two numbers. The error grows with every move, as for any model that is fed its own predictions. A controller would look again after each move and encode the new picture, which is replanning in the latent space.'},

step:{wrong:[[['(SPEEDS - at) ** 2 / (2 * SD ** 2)','abs(SPEEDS - at) / SD']],[['score[kl > eps] = -np.inf','']],[['score = mean - lam * spread','score = mean + lam * spread']]],
title:'How far to trust the model',task:'The policy is a Gaussian with center `at` and fixed width `SD`. Write `next_center`: score every entry of `SPEEDS` by the predicted mean minus `lam` times the spread, rule out all centers whose KL divergence from the current policy is above `eps`, and return the best one that is left. For two Gaussians of equal width, $D_{KL}=(\\mu_1-\\mu_0)^2/(2\\sigma^2)$.',
hint:['Compute kl for the whole array SPEEDS at once.','Set the score of forbidden centers to minus infinity. Then np.argmax can only pick an allowed one.','kl = (SPEEDS - at) ** 2 / (2 * SD ** 2); score = mean - lam * spread; score[kl > eps] = -np.inf; return SPEEDS[np.argmax(score)]'],
starter:r`import numpy as np
import lab11
from lab11 import SPEEDS, speed_model          # speed_model(x, y): predicted mean and spread for all SPEEDS

SD = 0.1

def next_center(at, mean, spread, eps, lam):
    # TODO: the best center within the trust region
    return SPEEDS[np.argmax(mean)]

def learn(eps, lam, rounds=12, seed=0):
    """Real score of the policy after each round."""
    rng, at, X, Y, out = np.random.default_rng(seed), -0.72, [], [], []
    for _ in range(rounds):
        x = np.clip(at + SD * rng.normal(size=8), -1, 1)          # try the current policy
        X.extend(x); Y.extend(lab11.score(x) + 0.04 * rng.normal(size=8))
        at = next_center(at, *speed_model(np.array(X), np.array(Y)), eps, lam)
        out.append(float(lab11.score(at + SD * np.linspace(-2, 2, 21)).mean()))
    return np.array(out)

print("   eps   lam   score after round 1, 4, 8, 12       rounds with tipped parts")
for eps, lam in [(1e9, 0), (0.1, 0), (1, 0), (4, 0), (1e9, 1), (1e9, 3)]:
    R = np.array([learn(eps, lam, seed=s) for s in range(10)])
    print(f"{eps:6.3g} {lam:5.1f}   {R.mean(0)[[0, 3, 7, 11]].round(2)}     {(R < 0.3).sum(1).mean():.1f}")
`,
solution:[['    # TODO: the best center within the trust region\n    return SPEEDS[np.argmax(mean)]','    kl = (SPEEDS - at) ** 2 / (2 * SD ** 2)\n    score = mean - lam * spread\n    score[kl > eps] = -np.inf\n    return SPEEDS[np.argmax(score)]']],
check:r`
import numpy as np
_m = SPEEDS.copy(); _z = np.zeros(101)
v = next_center(0.0, _m.copy(), _z.copy(), 1e9, 0)
assert abs(v - 1.0) < 1e-9, "Without a limit and without doubt, the center with the highest mean should win."
v = next_center(0.0, _m.copy(), _z.copy(), 2.05, 0)
assert abs(v - 0.2) < 1e-9, f"With SD = 0.1 and eps = 2, the center may move by about 0.2. Yours moved by {v:.2f}. The KL is the squared distance over 2 SD ** 2."
v = next_center(0.4, -_m, _z.copy(), 0.55, 0)
assert abs(v - 0.3) < 1e-9, f"From 0.4 with eps = 0.55 the best allowed center is 0.3. Yours is {v:.2f}. The limit holds in both directions."
v = next_center(0.0, _m.copy(), 2 * np.abs(SPEEDS), 1e9, 1)
assert abs(v) < 1e-9, f"When the spread grows twice as fast as the mean, doubt with lam = 1 should keep the center at 0. Yours is {v:.2f}. Subtract lam times the spread."
v = next_center(0.0, _m.copy(), 2 * np.abs(SPEEDS), 1e9, 0.25)
assert abs(v - 1.0) < 1e-9, f"With lam = 0.25 the same doubt costs only half of what the mean gains, so 1.0 should win. Yours is {v:.2f}. Multiply the spread by lam."
v = next_center(0.0, np.where(SPEEDS > 0.5, 5.0, SPEEDS), _z.copy(), 0.55, 0)
assert abs(v - 0.1) < 1e-9, f"A high peak outside the trust region must be ignored. Yours went to {v:.2f}."
`,after:'Without a limit the first round jumps to the fastest speed and tips the part over. A tiny trust region never does, and it is still climbing after twelve rounds. The useful values lie in between, and they depend on how far the model can be trusted, which is why the penalty on doubt is attractive: it measures that.'},
};
