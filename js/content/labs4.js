// Python exercises for Lecture 4. Each has: task, starter, solution, hint, check.
const r=String.raw;
export const labs={
tau:{title:'The chance of a run, and the goal',task:'Fill in two functions for the mug task. `prob` multiplies the chances of one run: $p(s_1)\\prod_t \\pi(a_t\\mid s_t)\\,p(s_{t+1}\\mid s_t,a_t)$. After the last action the run is over, so leave out the last $p$. `expected_return` never looks at whole runs. It keeps the chance of each state, adds the expected reward of the step, and moves the chances one step on. Both must give the same $J$.',
hint:['prob: start with p1 of the first state. Multiply by pi[s, a] at every step, and by P[s, a, next state] at every step except the last.','expected_return: mu[:, None] * pi is the chance of every pair (s, a). Multiply it by R and add up.','pair = mu[:, None] * pi, then J += (pair * R).sum(), then mu = (pair[:, :, None] * P).sum(axis=(0, 1)).'],
starter:r`import numpy as np
from itertools import product

# states: 0 steady, 1 wobbling, 2 spilled.  actions: 0 slow, 1 fast
p1 = np.array([1.0, 0, 0])
P = np.zeros((3, 2, 3))                      # P[s, a, next s]
P[0, 0] = [1, 0, 0];  P[0, 1] = [.5, .5, 0]
P[1, 0] = [1, 0, 0];  P[1, 1] = [0, .5, .5]
P[2, :] = [0, 0, 1]
R = np.array([[1.0, 2], [1, 2], [-3, -3]])   # R[s, a]
T = 4

def prob(run, p1, P, pi):
    """run = [(s1, a1), (s2, a2), ...]. Return the chance of exactly this run."""
    # TODO
    return 1.0

def expected_return(p1, P, pi, R, T):
    """The average total reward, one step at a time."""
    mu, J = p1, 0.0
    for t in range(T):
        # TODO: add the expected reward of this step, then move mu one step on
        pass
    return J

for name, fast in [("always slow", [0, 0]), ("always fast", [1, 1]),
                   ("fast when steady only", [1, 0]), ("half and half", [.5, .5])]:
    pi = np.array([[1 - f, f] for f in fast] + [[1.0, 0]])   # pi[s, a]
    runs = list(product(product(range(3), range(2)), repeat=T))
    p = np.array([prob(run, p1, P, pi) for run in runs])
    total = np.array([sum(R[s, a] for s, a in run) for run in runs])
    print(f"{name:22s} all chances: {p.sum():.2f}   J from runs: {p @ total:.3f}"
          f"   from steps: {expected_return(p1, P, pi, R, T):.3f}")
`,
solution:[['    # TODO\n    return 1.0','    p = p1[run[0][0]]\n    for t, (s, a) in enumerate(run):\n        p *= pi[s, a]\n        if t + 1 < len(run):\n            p *= P[s, a, run[t + 1][0]]\n    return p'],['        # TODO: add the expected reward of this step, then move mu one step on\n        pass','        pair = mu[:, None] * pi\n        J += (pair * R).sum()\n        mu = (pair[:, :, None] * P).sum(axis=(0, 1))']],
wrong:[[['    p = p1[run[0][0]]','    p = 1.0']],[['        p *= pi[s, a]\n','']],[['        J += (pair * R).sum()\n        mu = (pair[:, :, None] * P).sum(axis=(0, 1))','        mu = (pair[:, :, None] * P).sum(axis=(0, 1))\n        J += (mu[:, None] * pi * R).sum()']],[['pair = mu[:, None] * pi','pair = p1[:, None] * pi']]],
check:r`
import numpy as np
_r = np.random.default_rng(3); _P = _r.dirichlet(np.ones(4), size=(4, 3)); _pi = _r.dirichlet(np.ones(3), size=4); _p1 = _r.dirichlet(np.ones(4)); _R = _r.normal(size=(4, 3))
_a = prob([(2, 1)], _p1, _P, _pi)
assert abs(_a - _p1[2] * _pi[2, 1]) < 1e-9, f"For a run of one step, the chance is p1[s1] * pi[s1, a1] = {_p1[2] * _pi[2, 1]:.4f}. Yours: {_a:.4f}."
_run = [(2, 1), (0, 2), (3, 0)]; _w = _p1[2] * _pi[2, 1] * _P[2, 1, 0] * _pi[0, 2] * _P[0, 2, 3] * _pi[3, 0]
_b = prob(_run, _p1, _P, _pi)
assert abs(_b - _w) < 1e-9, f"For a run of three steps you need 1 start, 3 policy and 2 world factors: {_w:.6f}. Yours: {_b:.6f}."
_c = expected_return(_p1, _P, _pi, _R, 1); _d = (_p1[:, None] * _pi * _R).sum()
assert abs(_c - _d) < 1e-9, f"With T=1 only the first step counts: {_d:.4f}. Yours: {_c:.4f}. Add the reward before you move mu."
_m, _e = _p1.copy(), 0.0
for _ in range(6):
    _e += sum(_m[s] * _pi[s, a] * _R[s, a] for s in range(4) for a in range(3)); _m = np.array([sum(_m[s] * _pi[s, a] * _P[s, a, k] for s in range(4) for a in range(3)) for k in range(4)])
_f = expected_return(_p1, _P, _pi, _R, 6)
assert abs(_f - _e) < 1e-9, f"With T=6 the return should be {_e:.4f}. Yours: {_f:.4f}. Does mu move one step in every loop?"
`,after:'There are 1,296 ways to fill in 4 steps, and most of them are impossible (chance 0). The second function needs only 4 small steps and gives the same number. That is why the lecture rewrites the goal as a sum over steps. With 100 steps, listing runs is hopeless, and going step by step is still easy.'},

backprop:{title:'Train a policy through a learned model',task:'The robot must push a part to a goal `g`. The policy is linear: `a = W @ [g1, g2, 1]`. A model of the table is already fitted: $s\' = A a + c$. The reward is $-\\lVert s\'-g\\rVert^2$. Write `improve`: one gradient step on `W` that raises the average reward over all goals, by the chain rule **through the model**.',
hint:['Go forward first: actions from W, predicted spots from A and c, errors e = spot - goal. All goals at once: a = X @ W.T, s = a @ A.T + c.','Go back: the gradient of the reward in s is -2 * e. In a it is -2 * e @ A.','The gradient in W is dr_da.T @ X / len(G), with shape (2, 3). To raise the reward, add lr times that.'],
starter:r`import numpy as np

def table(a, rng):
    """The real table. The robot can only try it."""
    s = a @ np.array([[.85, -.25], [.3, .9]]) + [.15, .2] + .08 * np.sin(2 * a)
    return s + .02 * rng.normal(size=a.shape)

def fit_model(a, s):
    """Least squares: s = A a + c. Returns A (2, 2) and c (2,)."""
    B = np.linalg.lstsq(np.c_[a, np.ones(len(a))], s, rcond=None)[0]
    return B[:2].T, B[2]

def improve(W, A, c, G, lr):
    """W (2, 3), goals G (n, 2). Return the new W."""
    X = np.c_[G, np.ones(len(G))]            # (n, 3)
    # TODO: forward through the policy and the model,
    #       then back to the gradient of the average reward in W
    return W

rng = np.random.default_rng(0)
G = rng.uniform(-1, 1, size=(64, 2))         # goals to train on
W = np.array([[0.0, 0, -1], [0, 0, -.5]])    # it always pushes to the same place
As, Ss, tries = [], [], 0
for k in range(5):
    X = np.c_[G, np.ones(len(G))]
    real = 18.5 * np.linalg.norm(table(X @ W.T, rng) - G, axis=1).mean()
    print(f"round {k}: {tries:3d} real tries, average miss {real:5.1f} cm")
    a = X[:15] @ W.T + .3 * rng.normal(size=(15, 2))         # box 1: 15 real tries
    As.append(a); Ss.append(table(a, rng)); tries += 15
    A, c = fit_model(np.concatenate(As), np.concatenate(Ss)) # box 2: fit the model
    for _ in range(300):                                     # box 3: only computing
        W = improve(W, A, c, G, .1)
    if not np.abs(W).max() < 1e6:
        print("W ran away. Look at the sign and the size of your step.")
        break
`,
solution:[['    # TODO: forward through the policy and the model,\n    #       then back to the gradient of the average reward in W\n    return W','    e = X @ W.T @ A.T + c - G\n    dr_da = -2 * e @ A\n    return W + lr * dr_da.T @ X / len(G)']],
wrong:[[['W + lr','W - lr']],[[' / len(G)','']],[['return W + lr * dr_da.T @ X / len(G)','return dr_da.T @ X / len(G)']],[['-2 * e @ A\n','-2 * e\n']],[['-2 * e @ A\n','-2 * e @ A.T\n']],[['e = X @ W.T @ A.T + c - G','e = X @ W.T - G']]],
check:r`
import numpy as np
_r = np.random.default_rng(4); _W, _A, _c, _G = _r.normal(size=(2, 3)), np.array([[.9, .5], [-.3, 1.1]]), np.array([.2, -.4]), _r.uniform(-1, 1, size=(20, 2))
_X = np.c_[_G, np.ones(20)]; _J = lambda W: -np.mean(np.sum((_X @ W.T @ _A.T + _c - _G) ** 2, 1))
_g = np.zeros((2, 3))
for _i in range(2):
    for _j in range(3):
        _h = np.zeros((2, 3)); _h[_i, _j] = 1e-5; _g[_i, _j] = (_J(_W + _h) - _J(_W - _h)) / 2e-5
_n = np.asarray(improve(_W.copy(), _A, _c, _G, 1e-3), float)
assert _n.shape == (2, 3), f"Return a new W with shape (2, 3). Yours has shape {_n.shape}."
_d = (_n - _W) / 1e-3
assert np.abs(_d).max() > 1e-6, "W did not change."
assert not np.allclose(_n, _g, rtol=.02), "You returned the gradient. Return the new weights: W + lr * gradient."
assert _J(_n) > _J(_W), "The average reward went down. Check the sign: you want to climb."
assert not np.allclose(_d, _g * 20, rtol=.02), "Your gradient is the sum over the goals. Divide by len(G) to get the average."
assert np.allclose(_d, _g, atol=1e-3), "The reward goes up, but this is not lr times the gradient. Check four things: the 2 from the square, A on the way back, c on the way forward, and lr."
`,after:'The robot tried each round only 15 times, and all the learning happened inside the model. After one round the miss drops from 23 cm to about 2 cm. The small rest is noise, and the real table is slightly curved while the model is linear. That is the weak point of this approach: the policy is only as good as the model where it matters.'},

values:{title:'Q and V, from the last step to the first',task:'Write the backward pass in `values`. At step `t`: Q is the reward plus the average V of the next state, and V is the average of Q under the policy. After the last step, V is 0. Then write `greedy`: chance 1 for the best action in every state and at every step.',
hint:['Go from t = T-1 down to 0. The V of the next step is already there, because you filled it in the round before.','Q[t] = R + P @ V[t + 1]. P has shape (states, moves, states), so P @ V gives one number per state and move.','V[t] = (pi[t] * Q[t]).sum(axis=1). For greedy: np.eye(Q.shape[2])[Q.argmax(axis=2)].'],
starter:r`import numpy as np
from lab4 import grid, show, START      # the grid from the demo

def values(P, R, pi, T):
    """P (S, A, S), R (S, A), pi (T, S, A).
    Return Q (T, S, A) and V (T + 1, S). V[T] is all zeros."""
    S, A = R.shape
    Q, V = np.zeros((T, S, A)), np.zeros((T + 1, S))
    # TODO: fill Q[t] and V[t], from the last step back to the first
    return Q, V

def greedy(Q):
    """Return a policy (T, S, A) that always takes the best action."""
    # TODO
    return np.full(Q.shape, 1 / Q.shape[2])

T = 30
for slip in [0.1, 0.4]:
    P, R = grid(slip)
    pi = np.full((T, 24, 4), .25)        # start with random moves
    print(f"slip {slip:.0%}")
    for k in range(4):
        Q, V = values(P, R, pi, T)
        print(f"  after {k} improvements, V at the start = {V[0, START]:6.3f}")
        pi = greedy(Q)
    show(pi[0])
`,
solution:[['    # TODO: fill Q[t] and V[t], from the last step back to the first\n','    for t in reversed(range(T)):\n        Q[t] = R + P @ V[t + 1]\n        V[t] = (pi[t] * Q[t]).sum(axis=1)\n'],['    # TODO\n    return np.full(Q.shape, 1 / Q.shape[2])','    return np.eye(Q.shape[2])[Q.argmax(axis=2)]']],
wrong:[[['(pi[t] * Q[t]).sum(axis=1)','Q[t].max(axis=1)']],[['for t in reversed(range(T))','for t in range(T)']],[['R + P @ V[t + 1]','P @ V[t + 1]']],[['Q.argmax(axis=2)','Q.argmin(axis=2)']]],
check:r`
import numpy as np
_r = np.random.default_rng(6); _P = _r.dirichlet(np.ones(5), size=(5, 3)); _R = _r.normal(size=(5, 3)); _pi = _r.dirichlet(np.ones(3), size=(4, 5))
_Q, _V = values(_P, _R, _pi, 4)
assert np.allclose(_Q[3], _R), "At the last step nothing comes after, so Q should be just the reward R."
assert np.allclose(_V[3], (_pi[3] * _R).sum(1)), "V at the last step should be the average of Q under the policy, not the best Q."
_v = np.zeros(5)
for _t in reversed(range(4)):
    _q = np.array([[_R[s, a] + sum(_P[s, a, k] * _v[k] for k in range(5)) for a in range(3)] for s in range(5)]); _v = (_pi[_t] * _q).sum(1)
assert np.allclose(_Q[0], _q) and np.allclose(_V[0], _v), "The first step does not match. Q[t] needs V[t + 1], so start at the last step and go back."
_g = np.asarray(greedy(_Q), float)
assert _g.shape == _Q.shape and np.allclose(_g.sum(2), 1), "greedy should return chances with the same shape as Q that add up to 1 in every state."
assert np.allclose((_g * _Q).sum(2), _Q.max(2)), "greedy should put all the chance on the action with the highest Q."
`,after:'These are the same numbers as in the demo: −1.318 for random moves, and 0.635 after a single improvement. On the slippery table one improvement is not enough, because the first Q-values assumed that you go on at random. The value never goes down. This loop is called policy iteration, and Lecture 7 comes back to it.'},

model:{title:'Learn how the world moves, then plan',task:'The robot recorded 4,000 random moves as `(s, a, s2)`. In `fit_model`, count them and turn the counts into chances. A pair `(s, a)` that was never tried stays where it is (chance 1 for `s`). In `plan`, fill in the backup: Q of a move is the step cost plus the average over next cells of what that cell pays plus its value.',
hint:['Make a table of zeros with shape (S, A, S) and add 1 at [s, a, s2] for every recorded move. np.add.at(C, (s, a, s2), 1) does it for all of them at once.','Divide each row by its sum. For rows with sum 0, put a 1 at position s instead.','In plan: Q = -0.04 + P @ (pay + V). V must be 0 in cells that end the run, and the code after the TODO does that.'],
starter:r`import numpy as np
from lab4 import grid, pay, show, reach, START, GOAL, NEW_GOAL

def fit_model(s, a, s2, S, A):
    """Three arrays of the same length. Return P of shape (S, A, S)."""
    # TODO: count, then divide. Never tried: stay in s
    return np.full((S, A, S), 1 / S)

def plan(P, pay, T=30):
    """Best move per cell in the model P. pay[s2]: reward for arriving in s2."""
    V = np.zeros(len(pay))
    for _ in range(T):
        Q = np.zeros(P.shape[:2])        # TODO: step cost 0.04, then pay and V
        V = np.where(pay != 0, 0.0, Q.max(axis=1))
    return np.eye(P.shape[1])[Q.argmax(axis=1)]

rng = np.random.default_rng(1)
real, _ = grid(slip=0.1)                 # hidden from the robot
free = [c for c in range(24) if pay()[c] == 0 and c != 8]
s, a = rng.choice(free, 4000), rng.integers(4, size=4000)
s2 = np.array([rng.choice(24, p=real[i, j]) for i, j in zip(s, a)])

for n in [100, 400, 4000]:
    P = fit_model(s[:n], a[:n], s2[:n], 24, 4)
    pi = plan(P, pay())
    print(f"{n:5d} moves: reaches the goal {reach(real, pi):.0%} of the time")
print("Same model, goal in the other corner, no new data:")
new, _ = grid(slip=0.1, goal=NEW_GOAL)
pi2 = plan(P, pay(NEW_GOAL))
print(f"  reaches the new goal {reach(new, pi2, NEW_GOAL):.0%}"
      f", the old policy {reach(new, pi, NEW_GOAL):.0%}")
show(pi2, NEW_GOAL)
`,
solution:[['    # TODO: count, then divide. Never tried: stay in s\n    return np.full((S, A, S), 1 / S)','    C = np.zeros((S, A, S))\n    np.add.at(C, (s, a, s2), 1)\n    n = C.sum(axis=2, keepdims=True)\n    stay = np.repeat(np.eye(S)[:, None], A, axis=1)\n    return np.where(n > 0, C / np.maximum(n, 1), stay)'],['        Q = np.zeros(P.shape[:2])        # TODO: step cost 0.04, then pay and V','        Q = -0.04 + P @ (pay + V)']],
wrong:[[['np.where(n > 0, C / np.maximum(n, 1), stay)','C / np.maximum(n, 1)']],[['    np.add.at(C, (s, a, s2), 1)','    C[s, a, s2] = 1']],[['P @ (pay + V)','P @ V']],[['-0.04 + P @ (pay + V)','-0.04 + P @ pay']],[['-0.04 + P @ (pay + V)','-0.04 + (pay + V)[P.argmax(axis=2)]']]],
check:r`
import numpy as np
_s, _a, _k = np.array([0, 0, 0, 0, 1, 2]), np.array([1, 1, 1, 0, 0, 1]), np.array([1, 1, 2, 0, 2, 2])
_P = np.asarray(fit_model(_s, _a, _k, 3, 2), float)
assert _P.shape == (3, 2, 3), f"Return a table of shape (S, A, S) = (3, 2, 3). Yours: {_P.shape}."
assert np.allclose(_P[0, 1], [0, 2 / 3, 1 / 3]), f"Pair (0, 1) went to state 1 twice and to state 2 once, so its row is [0, 0.67, 0.33]. Yours: {_P[0, 1].round(2)}."
assert np.allclose(_P[1, 1], [0, 1, 0]), f"Pair (1, 1) was never tried, so it should stay in state 1: [0, 1, 0]. Yours: {_P[1, 1].round(2)}."
_M = np.zeros((4, 2, 4)); _M[0, 0, 0] = 1; _M[0, 1, 1] = 1; _M[1, 0, 3] = 1; _M[1, 1, 2] = .9; _M[1, 1, 1] = .1; _M[2, :, 2] = 1; _M[3, :, 3] = 1
_q = plan(_M, np.array([0, 0, 1., -1]))
assert _q[1].argmax() == 1, "In a small test world, plan does not pick the goal over the pit when it stands next to both. Is pay in the backup?"
assert _q[0].argmax() == 1, "In a small test world, plan does not take the short way to a goal two moves away. Is V of the next cell in the backup, and the step cost of 0.04?"
_N = np.zeros((4, 2, 4)); _N[0, 0, 1] = .55; _N[0, 0, 2] = .45; _N[0, 1, 3] = 1; _N[1, :, 1] = _N[2, :, 2] = _N[3, :, 3] = 1
assert plan(_N, np.array([0, 1., -1, .5]))[0].argmax() == 1, "Move A leads to +1 with chance 0.55 and to -1 with chance 0.45. Move B always gives 0.5. plan should pick B: average over all next cells, not only the most likely one."
`,after:'With 100 recorded moves the model has holes, and the plan often fails. With 400 it is close to perfect. When the goal moves, the model stays right, so a new plan costs only computing. The old policy walks to the old corner. A method that stored only the policy or Q would have to learn again.'},

diverge:{title:'A perfect fit that runs away',task:'Write one round of fitted value iteration. The value function is linear: `V = Phi @ w`, with one row of features per state. Make the targets $y = r + \\gamma V(s\')$ with the **old** `w`. Then return the `w` with the smallest squared error to those targets.',
hint:['There are two lines: targets, then least squares.','V of the next states is Phi[nxt] @ w, because nxt[i] is the state that follows state i.','return np.linalg.lstsq(Phi, r + gamma * Phi[nxt] @ w, rcond=None)[0]'],
starter:r`import numpy as np

def fit_round(w, Phi, nxt, r, gamma):
    """Phi (S, d): features. nxt (S,): the next state. r (S,): rewards."""
    # TODO
    return w

nxt = np.array([1, 1])                   # state 0 leads to 1, and 1 leads to itself
r = np.array([0.0, 0.0])                 # no rewards, so every value should be 0
tests = [("one weight, k = 2, gamma 0.95", [[1.0], [2.0]], .95),
         ("one weight, k = 2, gamma 0.80", [[1.0], [2.0]], .80),
         ("one weight, k = 1, gamma 0.95", [[1.0], [1.0]], .95),
         ("one weight per state,    0.95", [[1.0, 0], [0, 1.0]], .95)]
print("largest value after rounds:       0       10       20       30       40")
for name, Phi, gamma in tests:
    Phi = np.array(Phi)
    w, out = np.ones(Phi.shape[1]), []
    for k in range(41):
        if k % 10 == 0:
            out.append(np.abs(Phi @ w).max())
        w = fit_round(w, Phi, nxt, r, gamma)
    print(name, "".join(f"{v:9.2f}" for v in out))
`,
solution:[['    # TODO\n    return w','    y = r + gamma * Phi[nxt] @ w\n    return np.linalg.lstsq(Phi, y, rcond=None)[0]']],
wrong:[[['gamma * Phi[nxt] @ w','gamma * Phi @ w']],[['r + gamma','gamma']],[['r + gamma * Phi[nxt]','r + Phi[nxt]']]],
check:r`
import numpy as np
_r = np.random.default_rng(8); _F = _r.normal(size=(6, 3)); _n = np.array([3, 0, 5, 1, 2, 2]); _R = _r.normal(size=6); _w = _r.normal(size=3)
_got = np.asarray(fit_round(_w.copy(), _F, _n, _R, .9), float)
assert _got.shape == (3,), f"Return the new weights, shape (3,). Yours has shape {_got.shape}."
_y = _R + .9 * np.array([_F[k] @ _w for k in _n]); _t = np.linalg.solve(_F.T @ _F, _F.T @ _y)
assert np.linalg.norm(_got - _w) > 1e-9, "The weights did not change."
_e = lambda v: np.sum((_F @ v - _y) ** 2)
assert np.allclose(_got, _t), f"Squared error to the targets r + gamma * V(next state): {_e(_got):.3f}. The best possible is {_e(_t):.3f}. Check the targets first: reward, gamma, and Phi[nxt] with the old w."
_a = fit_round(np.array([1.0]), np.array([[1.0], [2.0]]), np.array([1, 1]), np.zeros(2), .95)
assert abs(_a[0] - 1.14) < 1e-9, f"For the two-state example, one round should give w = 1.14. Yours: {_a[0]:.3f}."
`,after:'Every round is a perfect least squares fit, and in the first test the values still run away. The error of each fit does not warn you. With one weight per state the same rounds always shrink. This is what the slide means when it says that value fitting is not gradient descent on the goal. Lectures 7 and 8 explain why, and what people do about it.'},

cem:{title:'Argmax over continuous actions',task:'Write `cem`. In each round: draw `n` actions from a bell curve with center `mu` and width `sig` (one per action number), clip them to −1 to 1, score all of them with **one** call to `Q`, and fit `mu` and `sig` to the best `keep`. Return the best action you ever scored.',
hint:['Draw with a = np.clip(rng.normal(mu, sig, size=(n, d)), -1, 1), then q = Q(a).','The best few are top = a[np.argsort(q)[-keep:]]. Then mu, sig = top.mean(0), top.std(0) + 1e-3.','Keep best_a and best_q across the rounds. If q.max() > best_q, store a[q.argmax()] and q.max().'],
starter:r`import numpy as np

def make_Q(d, seed):
    """A hidden score with one good grasp and three worse ones."""
    r = np.random.default_rng(seed)
    peaks, h = r.uniform(-.8, .8, size=(4, d)), np.array([1, .6, .5, .5])
    def Q(a):
        Q.calls += len(a)
        d2 = ((a[:, None] - peaks) ** 2).mean(axis=2)
        return (h * np.exp(-d2 / .18)).max(axis=1)
    Q.calls = 0
    return Q

def bins(Q, d, b):
    """Score every combination of b values per number."""
    v = (np.arange(b) + .5) / b * 2 - 1
    A = np.stack(np.meshgrid(*[v] * d), -1).reshape(-1, d)
    return A[Q(A).argmax()]

def cem(Q, d, n, keep, rounds, rng):
    mu, sig = np.zeros(d), np.full(d, .7)
    best_a, best_q = mu, -np.inf
    for _ in range(rounds):
        # TODO: draw, clip, score, fit mu and sig to the best, remember the best
        pass
    return best_a

print("best possible score: 1.00")
for d in [2, 4, 6]:
    rows = {"5 bins per number": lambda Q, r: bins(Q, d, 5),
            "CEM 64 x 2": lambda Q, r: cem(Q, d, 64, 6, 2, r),
            "CEM 64 x 5": lambda Q, r: cem(Q, d, 64, 6, 5, r)}
    for name, f in rows.items():
        score, calls = [], 0
        for seed in range(20):
            Q = make_Q(d, seed)
            a = f(Q, np.random.default_rng(seed))
            calls = Q.calls
            score.append(Q(a[None])[0])
        print(f"{d} numbers, {name:18s} {calls:6d} scores"
              f"   average Q {np.mean(score):.2f}")
`,
solution:[['        # TODO: draw, clip, score, fit mu and sig to the best, remember the best\n        pass','        a = np.clip(rng.normal(mu, sig, size=(n, d)), -1, 1)\n        q = Q(a)\n        top = a[np.argsort(q)[-keep:]]\n        mu, sig = top.mean(axis=0), top.std(axis=0) + 1e-3\n        if q.max() > best_q:\n            best_a, best_q = a[q.argmax()], q.max()']],
wrong:[[['np.argsort(q)[-keep:]','np.argsort(q)[:keep]']],[['        mu, sig = top.mean(axis=0), top.std(axis=0) + 1e-3\n','']],[['        if q.max() > best_q:\n            best_a, best_q = a[q.argmax()], q.max()','        best_a = mu']],[['if q.max() > best_q','if True']],[[', -1, 1)\n        q = Q(a)',', -9, 9)\n        q = Q(a)']]],
check:r`
import numpy as np
_c, _log = np.array([.5, -.4, .3]), []
def _Q(a):
    a = np.asarray(a, float); _log.append(a.copy()); return -((a - _c) ** 2).sum(1)
_a = np.asarray(cem(_Q, 3, 200, 20, 4, np.random.default_rng(0)), float)
assert len(_log) == 4 and all(x.shape == (200, 3) for x in _log), f"Call Q once per round with all n actions, shape (200, 3). You called it {len(_log)} times with shapes {[x.shape for x in _log][:3]}."
assert max(np.abs(x).max() for x in _log) <= 1, "Some actions are outside -1 to 1. Clip them before you score them."
_s = [x.std(0).mean() for x in _log]; _m = [np.linalg.norm(x.mean(0) - _c) for x in _log]
assert _s[-1] < .4 * _s[0], "The samples do not get narrower from round to round. Fit sig to the best few."
assert _m[-1] < .15, "The samples do not move toward the high scores. Fit mu to the best few (the highest q)."
_all = np.concatenate(_log); _b = _all[(-((_all - _c) ** 2).sum(1)).argmax()]
assert _a.shape == (3,) and np.allclose(_a, _b), "Return the single best action you scored in any round, not the mean of the last ones."
for _k in range(30):
    _log.clear(); _a = np.asarray(cem(_Q, 3, 10, 4, 4, np.random.default_rng(_k)), float); _all = np.concatenate(_log)
    assert np.allclose(_a, _all[(-((_all - _c) ** 2).sum(1)).argmax()]), "Sometimes an early round has the best action. Keep the best one over all rounds, not only the best of the last round."
`,after:'With 2 numbers, a few bins per number are fine. With 6 numbers, 5 bins already cost 15,625 scores. CEM decides itself how many it uses. With 6 numbers, 2 rounds miss the top more often and 5 rounds get close again, for 320 scores. It can still end on a lower peak. QT-Opt used 64 samples and 2 rounds for every single action.'},

matrix:{title:'The RL goal as matrix products',task:'Write `chain_matrix`. Number the pairs (s, a) as `s * A + a`. Entry $T_{ij}$ is the chance that pair $j$ is followed by pair $i$: $p(s\'\\mid s,a)\\,\\pi(a\'\\mid s\')$. Then write `long_run`: the average reward per step for ever, from the $\\bar\\mu$ with $T\\bar\\mu=\\bar\\mu$ that adds up to 1.',
hint:['Four loops are fine: for s, a, s2, a2 set T[s2 * A + a2, s * A + a] = P[s, a, s2] * pi[s2, a2]. Mind the order: next pair first.','For the stationary distribution: vals, vecs = np.linalg.eig(T). Take the column of vecs whose eigenvalue is closest to 1.','k = np.argmin(abs(vals - 1)); mu = np.real(vecs[:, k]); mu = mu / mu.sum(); return mu @ r'],
starter:r`import numpy as np

# a packing robot. states: 0 ok, 1 jam
# actions when ok: 0 fast, 1 careful. In a jam: 0 push on, 1 clear it
P = np.array([[[.70, .30], [.95, .05]],      # P[s, a, next s]
              [[.20, .80], [.80, .20]]])
R = np.array([[2.0, 1.0], [0, 0]])           # R[s, a]

def chain_matrix(P, pi):
    """P (S, A, S), pi (S, A). Return T of shape (S*A, S*A)."""
    S, A = pi.shape
    # TODO
    return np.eye(S * A)

def long_run(T, r):
    """Average reward per step for ever. r (S*A,): reward of every pair."""
    # TODO: find mu with T @ mu = mu, scale it to sum 1, return mu @ r
    return 0.0

print("fast  push on   avg reward: 10 steps,  1000 steps,  for ever")
for f, g in [(1, 1), (0, 0), (.5, .5), (1, 0)]:
    pi = np.array([[f, 1 - f], [g, 1 - g]])
    T, r = chain_matrix(P, pi), R.ravel()
    mu, total = np.array([f, 1 - f, 0, 0]), 0.0      # start in "ok"
    avg = {}
    for t in range(1, 1001):
        total += mu @ r
        mu = T @ mu
        avg[t] = total / t
    print(f"{f:4.0%} {g:8.0%} {avg[10]:12.3f} {avg[1000]:12.3f}"
          f" {long_run(T, r):12.3f}")
`,
solution:[['    # TODO\n    return np.eye(S * A)','    T = np.zeros((S * A, S * A))\n    for s in range(S):\n        for a in range(A):\n            for s2 in range(S):\n                for a2 in range(A):\n                    T[s2 * A + a2, s * A + a] = P[s, a, s2] * pi[s2, a2]\n    return T'],['    # TODO: find mu with T @ mu = mu, scale it to sum 1, return mu @ r\n    return 0.0','    vals, vecs = np.linalg.eig(T)\n    mu = np.real(vecs[:, np.argmin(abs(vals - 1))])\n    return mu / mu.sum() @ r']],
wrong:[[['T[s2 * A + a2, s * A + a]','T[s * A + a, s2 * A + a2]']],[['P[s, a, s2] * pi[s2, a2]','P[s, a, s2] * pi[s, a2]']],[['np.argmin(abs(vals - 1))','np.argmin(abs(vals))']],[['return mu / mu.sum() @ r','return mu @ r']],[['np.argmin(abs(vals - 1))','0']]],
check:r`
import numpy as np
_r = np.random.default_rng(9); _P = _r.dirichlet(np.ones(4), size=(4, 3)); _pi = _r.dirichlet(np.ones(3), size=4)
_T = np.asarray(chain_matrix(_P, _pi), float)
assert _T.shape == (12, 12), f"With 4 states and 3 actions there are 12 pairs, so T is (12, 12). Yours: {_T.shape}."
assert np.allclose(_T.sum(0), 1), "Each column should add up to 1: from any pair, the chain goes somewhere. Is the next pair in the row index?"
assert abs(_T[2 * 3 + 1, 1 * 3 + 0] - _P[1, 0, 2] * _pi[2, 1]) < 1e-12, "T[pair (2,1), pair (1,0)] should be P[1, 0, 2] * pi[2, 1]. The policy acts in the next state."
_R = _r.normal(size=12) + 1; _m = np.ones(12) / 12
_G = np.einsum("sak,kb->kbsa", _P, _pi).reshape(12, 12)
assert np.allclose(_T, _G), "Some entries of T do not match p(s'|s,a) * pi(a'|s')."
for _ in range(3000): _m = _G @ _m
_j = float(np.real(long_run(_G, _R)))
assert abs(_j - _m @ _R) < 1e-6, f"long_run gives {_j:.4f}, but running the chain for a long time gives {_m @ _R:.4f}. Use the eigenvector with eigenvalue 1, scaled to add up to 1."
_j = float(np.real(long_run(np.array([[.5, .2], [.5, .8]]), np.array([1., 0]))))
assert abs(_j - 2 / 7) < 1e-6, f"For the chain [[.5, .2], [.5, .8]] with rewards 1 and 0, long_run should give 0.286. Yours: {_j:.3f}. eig does not sort the eigenvalues, so search for the one closest to 1."
`,after:'Four numbers in a policy, one matrix, one eigenvector, and you know the reward per step for ever without running the robot. After 1,000 steps the average is already within 0.002 of it. Real tasks have far too many states for this matrix, so RL estimates these averages from samples instead.'}
};
