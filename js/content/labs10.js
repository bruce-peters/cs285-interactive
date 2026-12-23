// Python exercises for Lecture 10.
const r=String.raw;
export const labs={
looks:{wrong:[[['if t % look == 0:','if t == 0:']],[['(GOAL - s) / (T - t)','(GOAL - s) / T']],[['(GOAL - s) / (T - t)','(GOAL - s) / look']]],
title:'Look once, or look again',task:'Write the planning part of `run`. The arm must reach `GOAL` in exactly `T` steps. Every `look` steps (at t = 0, look, 2·look, …) it sees where it really is and makes a new plan: the constant step that reaches the goal in the steps that are **left**. Between looks it repeats the same step without checking.',
hint:['A constant step that reaches the goal is the distance still to go, divided by the number of steps still to take.','At step t there are T - t steps left. Use t % look == 0 to find the steps where the arm looks.','if t % look == 0: plan = (GOAL - s) / (T - t)'],
starter:r`import numpy as np
import lab

START, GOAL, T = np.array([-1.7, 0.3]), np.array([1.7, -0.3]), 36

def run(look, noise, bias, rng):
    """One reach. Returns the visited points, shape (T + 1, 2).
    noise: size of the random error per step. bias: the same small error on every step (a wrong model)."""
    s, plan, path = START.copy(), np.zeros(2), [START.copy()]
    for t in range(T):
        # TODO: every "look" steps, make a new plan from the current position s

        s = s + plan + bias + noise * rng.normal(size=2)
        path.append(s.copy())
    return np.array(path)

rng = np.random.default_rng(0)
print("look every   miss from noise   miss from a wrong model   (cm)")
for look in [36, 18, 9, 4, 1]:
    a = [np.linalg.norm(run(look, 0.03, 0.0, rng)[-1] - GOAL) for _ in range(500)]
    b = np.linalg.norm(run(look, 0.0, 0.01, rng)[-1] - GOAL)
    print(f"{look:6d}       {18.5 * np.mean(a):8.2f}        {18.5 * b:12.2f}")
lab.show(run(36, 0.03, 0.0, np.random.default_rng(4)), "black")  # planned once
lab.show(run(4, 0.03, 0.0, np.random.default_rng(4)), "red")     # planned every 4 steps
`,
solution:[['every "look" steps, make a new plan from the current position s\n','every "look" steps, make a new plan from the current position s\n        if t % look == 0:\n            plan = (GOAL - s) / (T - t)\n']],
check:r`
import numpy as np
q = np.random.default_rng(1)
p = np.asarray(run(36, 0.0, 0.0, q))
assert p.shape == (37, 2), f"run should return 37 points, yours returned shape {p.shape}."
assert np.allclose(p[-1], GOAL), "With no noise and no bias, a single plan must land exactly on the goal."
assert np.allclose(run(5, 0.0, 0.0, q)[-1], GOAL), "With no noise, looking every 5 steps must also land on the goal. Do you divide by the steps that are left?"
h = np.asarray(run(4, 0.0, 0.0, q))[18]
assert np.allclose(h, (START + GOAL) / 2), "With no noise the arm should be exactly halfway at half time. It arrives too early or too late. How many steps are left when you plan?"
for k in (1, 4, 9, 36):
    m = run(k, 0.0, 0.01, q)[-1] - GOAL
    assert np.allclose(m, 0.01 * k), f"With a constant error of 0.01 per step and a look every {k} steps, the miss should be {0.01 * k:.2f}. Yours is {m[0]:.3f}. Check when you plan again."
z = np.array([run(4, 0.03, 0.0, q)[-1] - GOAL for _ in range(800)])
assert abs(z.std() / (0.03 * 4 ** 0.5) - 1) < 0.1, "With random noise the miss should only contain the errors since the last look."
`,after:'Only the errors after the last look survive. Random errors partly cancel, so their miss grows with the square root of the steps since the last look. A wrong model pushes the same way every time, so that miss grows in proportion. Here 9 times more looks cut the first by about 3 and the second by 9.'},

tree:{wrong:[[['np.sqrt(2 * np.log(parent.N) / child.N)','np.sqrt(2 * np.log(child.N) / parent.N)']],[['return child.Q / child.N +','return child.Q +']],[['for n in path:\n            n.N += 1\n            n.Q += R','for n in path[-1:]:\n            n.N += 1\n            n.Q += R\n        path[0].N += 1']],[['            n.Q += R','            n.Q = R']]],
title:'Tree search: score and update',task:'The arm makes 8 picks from two feeders, as in the demo. Fill in two pieces. `uct`: the score of a child, $\\frac{Q}{N}+2C\\sqrt{\\frac{2\\ln N_{\\text{parent}}}{N}}$. And step 3 of the search: add the result $R$ to **every** node on the path. $Q$ is a sum, so the average is $Q/N$.',
hint:['The score is the average result plus a bonus. The bonus uses the visits of the parent inside the logarithm and the visits of the child below it.','Every node on the path took part in this simulation, so each one gets one more visit and R more points.','return child.Q / child.N + 2 * C * np.sqrt(2 * np.log(parent.N) / child.N), and: for n in path: n.N += 1; n.Q += R'],
starter:r`import numpy as np
from lab10 import DEPTH, points      # points(picks) = total score of a list of 0s and 1s

class Node:
    def __init__(self):
        self.Q, self.N, self.kids = 0.0, 0, {}

def uct(child, parent, C):
    # TODO 1: average result plus exploration bonus
    return 0.0

def search(sims, C, rng):
    """Returns the root node and the best list of picks seen."""
    root, best = Node(), []
    for _ in range(sims):
        node, path, picks = root, [root], []
        while len(picks) < DEPTH:                      # 1. tree policy
            new = [a for a in (0, 1) if a not in node.kids]
            a = new[0] if new else max((0, 1), key=lambda a: uct(node.kids[a], node, C))
            if new:
                node.kids[a] = Node()
            node = node.kids[a]
            path.append(node)
            picks.append(a)
            if new:
                break
        while len(picks) < DEPTH:                      # 2. default policy: random picks
            picks.append(int(rng.integers(2)))
        R = points(picks)
        if not best or R > points(best):
            best = picks
        # TODO 3: update Q and N of every node on the path

    return root, best

for C in [0, 1, 4, 30]:
    found = [points(search(100, C, np.random.default_rng(s))[1]) for s in range(30)]
    print(f"C={C:3d}   average best score after 100 simulations: {np.mean(found):5.1f}   found the 41: {np.mean(np.array(found) == 41):4.0%}")
root, best = search(100, 4, np.random.default_rng(0))
print("best picks:", best, "=", points(best), "points")
print("visits after the first pick:", {("left", "right")[a]: n.N for a, n in root.kids.items()})
`,
solution:[['    return 0.0','    return child.Q / child.N + 2 * C * np.sqrt(2 * np.log(parent.N) / child.N)'],['every node on the path\n','every node on the path\n        for n in path:\n            n.N += 1\n            n.Q += R\n']],
check:r`
import numpy as np
def _n(Q, N):
    m = Node(); m.Q, m.N = Q, N; return m
g = uct(_n(22.0, 2), _n(32.0, 3), 1.0)
assert abs(g - 13.0963) < 1e-3, f"For Q = 22, N = 2, a parent with 3 visits and C = 1 the score should be 13.10. Yours is {g:.2f}."
g = uct(_n(10.0, 1), _n(32.0, 3), 1.5)
assert abs(g - 14.4469) < 1e-3, f"For Q = 10, N = 1, a parent with 3 visits and C = 1.5 the score should be 14.45. Yours is {g:.2f}."
_r, _b = search(60, 4, np.random.default_rng(5))
assert _r.N == 60, f"After 60 simulations the root should have 60 visits, yours has {_r.N}."
assert sum(k.N for k in _r.kids.values()) == 60, "Every simulation passes through one child of the root, so their visits must add up to 60."
assert abs(sum(k.Q for k in _r.kids.values()) - _r.Q) < 1e-6 and _r.Q > 60 * 10, "Q should be the sum of all results that passed through a node."
_deep = [k for c in _r.kids.values() for k in c.kids.values()]
assert _deep and all(k.N > 0 and k.Q / k.N < 42 for k in _deep), "The nodes further down need their updates too."
assert np.mean([points(search(100, 4, np.random.default_rng(s))[1]) == 41 for s in range(20)]) >= 0.8, "With C = 4 and 100 simulations, the search should nearly always find the 41."
`,after:'With C = 0 the search commits to whatever looked good first, and it finds the best ending in fewer than half of the runs. With a huge C it spreads its visits almost evenly. The value that works is about the size of the differences between scores, so rescaling the reward means retuning C.'},

lqr:{wrong:[[['F.T @ V @ f + F.T @ v','F.T @ v']],[['K = -np.linalg.solve(Quu, Qux)','K = np.linalg.solve(Quu, Qux)']],[['V = Qxx + Qxu @ K + K.T @ Qux + K.T @ Quu @ K','V = Qxx']],[['v = qx + Qxu @ k + K.T @ qu + K.T @ Quu @ k','v = qx']]],
title:'The LQR backward pass',task:'Write `backward`: go from the last step to the first and return the gains $K_t$ and $k_t$. The dynamics are $x_{t+1}=F\\begin{bmatrix}x\\\\u\\end{bmatrix}+f$ and the cost is $\\frac12\\begin{bmatrix}x\\\\u\\end{bmatrix}^\\top C\\begin{bmatrix}x\\\\u\\end{bmatrix}+\\begin{bmatrix}x\\\\u\\end{bmatrix}^\\top c$. After the last step no cost is left, so start with $V=0$ and $v=0$. Then the same four lines work for every step.',
hint:['Each round has three parts: build Q and q from the V and v of the next step, solve for K and k, then build the new V and v.','Q = C + F.T @ V @ F and q = c + F.T @ V @ f + F.T @ v. The blocks are cut out for you. Then K solves Quu K = -Qux, and k solves Quu k = -qu.','K = -np.linalg.solve(Quu, Qux); k = -np.linalg.solve(Quu, qu); V = Qxx + Qxu @ K + K.T @ Qux + K.T @ Quu @ K; v = qx + Qxu @ k + K.T @ qu + K.T @ Quu @ k'],
starter:r`import numpy as np
import lab

def backward(F, f, C, c, T):
    """Returns two lists of length T: K[t] with shape (m, n) and k[t] with shape (m,)."""
    n, m = F.shape[0], F.shape[1] - F.shape[0]
    V, v = np.zeros((n, n)), np.zeros(n)
    Ks, ks = [None] * T, [None] * T
    for t in reversed(range(T)):
        # TODO 1: Q and q from this step's cost and the next step's V and v
        Q, q = C, c
        Qxx, Qxu, Qux, Quu, qx, qu = Q[:n, :n], Q[:n, n:], Q[n:, :n], Q[n:, n:], q[:n], q[n:]
        # TODO 2: the gains
        K, k = np.zeros((m, n)), np.zeros(m)
        # TODO 3: the new V and v
        V, v = V, v
        Ks[t], ks[t] = K, k
    return Ks, ks

# The gripper over the table. x = [px, pz, vx, vz], u = [ax, az], 20 steps per second.
h, T, goal, r = 0.05, 60, np.array([1.4, -0.2]), 0.01
F = np.block([[np.eye(2), h * np.eye(2), h * h / 2 * np.eye(2)], [np.zeros((2, 2)), np.eye(2), h * np.eye(2)]])
f = np.zeros(4)
C = np.diag([1, 1, 0.02, 0.02, r, r])                # distance to the goal, speed, effort
c = np.concatenate([-goal, np.zeros(4)])             # the goal only appears here

K, k = backward(F, f, C, c, T)
x, path = np.array([-1.5, 0.2, 0.0, -2.0]), []       # the arm starts with sideways speed
for t in range(T):                                   # forward pass
    path.append(x[:2])
    x = F @ np.concatenate([x, K[t] @ x + k[t]]) + f
print("K at the first step:\n", K[0].round(2))
print("K at the last step:\n", K[-1].round(2))
print("k at the first step:", k[0].round(2))
print("distance to the goal at the end:", round(18.5 * float(np.linalg.norm(x[:2] - goal)), 2), "cm")
lab.show(np.array(path), "red")
`,
solution:[['Q, q = C, c\n','Q = C + F.T @ V @ F\n        q = c + F.T @ V @ f + F.T @ v\n'],['K, k = np.zeros((m, n)), np.zeros(m)','K = -np.linalg.solve(Quu, Qux)\n        k = -np.linalg.solve(Quu, qu)'],['        V, v = V, v\n','        V = Qxx + Qxu @ K + K.T @ Qux + K.T @ Quu @ K\n        v = qx + Qxu @ k + K.T @ qu + K.T @ Quu @ k\n']],
check:r`
import numpy as np
g = np.random.default_rng(3); n_, m_, T_ = 3, 2, 5
F_ = np.hstack([np.eye(3) + 0.3 * g.normal(size=(3, 3)), g.normal(size=(3, 2))]); f_ = g.normal(size=3)
A_ = g.normal(size=(5, 5)); C_ = A_ @ A_.T + 0.5 * np.eye(5); c_ = g.normal(size=5)
def _J(x, U):
    s = 0.0
    for u in U:
        z = np.concatenate([x, u]); s += 0.5 * z @ C_ @ z + z @ c_; x = F_ @ z + f_
    return s
def _best(x, h):  # first action of the exact optimum with h steps left, from the quadratic itself
    d = h * m_; E = np.eye(d); J = lambda w: _J(x, w.reshape(h, m_)); J0 = J(np.zeros(d)); e = np.array([J(E[i]) for i in range(d)]); b = np.array([J(-E[i]) for i in range(d)])
    H = np.array([[J(E[i] + E[j]) - e[i] - e[j] + J0 for j in range(d)] for i in range(d)])
    return np.linalg.solve(H, -(e - b) / 2)[:m_]
Kt, kt = backward(F_, f_, C_, c_, T_)
assert len(Kt) == T_ and np.shape(Kt[0]) == (m_, n_) and np.shape(kt[0]) == (m_,), "Return T gains: K[t] with shape (m, n) and k[t] with shape (m,)."
xs = [np.zeros(n_), g.normal(size=n_), g.normal(size=n_)]
for h_ in (1, 2, T_):
    for x_ in xs:
        got = Kt[T_ - h_] @ x_ + kt[T_ - h_]; want = _best(x_, h_)
        why = {1: "At the last step the best action is not right yet. There Q = C and q = c, so check the signs of K and k.", 2: "The last step is right, but the step before it is not. Check V, v, and how they enter Q and q.", T_: "The last two steps are right, but the first one is not. Check that V and v are rebuilt at every step."}[h_]
        assert np.allclose(got, want, atol=1e-5), why
`,after:'Look at the gains. At the last step they are zero, because a push there cannot change any cost that is still to come. At the first step they are a proportional and a derivative gain, the same for both axes. The goal shows up in k only.'},

ilqr:{wrong:[[['U[t] + alpha * k[t] + K[t] @ (x - X[t])','U[t] + alpha * (k[t] + K[t] @ (x - X[t]))']],[['+ K[t] @ (x - X[t])','']],[['if cost(newX, newU) < J:','if True:']],[['K[t] @ (x - X[t])','K[t] @ x']]],
title:'iLQR: forward pass with line search',task:'The backward pass is given. Write `improve`. For each step size `alpha` in 1, 1/2, 1/4, …: run the **real** dynamics from `X[0]` with $u_t=\\hat u_t+\\alpha k_t+K_t(x_t-\\hat x_t)$. Return the first trajectory whose real cost is lower than the old one. If none is, return the old one and 0.',
hint:['Two loops: one over alpha, one over time. Inside the second, compute u from the current x, store both, then step the real dynamics.','x starts at X[0]. The feedback term compares the new state x with the old state X[t]. Only k is multiplied by alpha.','u = U[t] + alpha * k[t] + K[t] @ (x - X[t]); newX.append(x); newU.append(u); x = step(x, u). After the time loop: if cost(newX, newU) < J: return np.array(newX), np.array(newU), alpha'],
starter:r`import numpy as np
from lab10 import T, step, cost, rollout, backward   # the pole on the gripper, hanging down at the start

def improve(X, U, K, k):
    """One forward pass with line search. X: (T,4), U: (T,1), K: (T,1,4), k: (T,1). Returns X, U, alpha."""
    J = cost(X, U)
    for alpha in [1, 1/2, 1/4, 1/8, 1/16, 1/32, 1/64]:
        newX, newU, x = [], [], X[0]
        # TODO: run the real dynamics with the new actions, and return this trajectory if its cost is below J

    return X, U, 0

U = np.zeros((T, 1))            # first guess: do nothing
X = rollout(U)
print(f"start          cost {cost(X, U):7.1f}")
for i in range(1, 26):
    K, k = backward(X, U)
    X, U, alpha = improve(X, U, K, k)
    if i in (1, 2, 3, 5, 8, 12, 18, 25):
        print(f"iteration {i:2d}   cost {cost(X, U):7.1f}   alpha {alpha:<7g} final angle {np.degrees(X[-1][2]):6.1f} deg")
`,
solution:[['return this trajectory if its cost is below J\n','return this trajectory if its cost is below J\n        for t in range(T):\n            u = U[t] + alpha * k[t] + K[t] @ (x - X[t])\n            newX.append(x)\n            newU.append(u)\n            x = step(x, u)\n        if cost(newX, newU) < J:\n            return np.array(newX), np.array(newU), alpha\n']],
check:r`
import numpy as np
U0 = 0.3 * np.sin(np.arange(T) / 9.0)[:, None]; X0 = rollout(U0); K0, k0 = backward(X0, U0)
Xn, Un, al = improve(X0, U0, K0, k0)
assert al > 0, "improve never accepted a step. Is the new cost compared with the old one?"
assert np.shape(Xn) == (T, 4) and np.shape(Un) == (T, 1), f"X should be ({T}, 4) and U ({T}, 1). Yours are {np.shape(Xn)} and {np.shape(Un)}."
assert np.allclose(Xn[0], X0[0]) and np.allclose(Xn, rollout(np.asarray(Un)), atol=1e-8), "The new states must come from running the real dynamics with the new actions."
assert cost(Xn, Un) < cost(X0, U0), "The accepted trajectory costs more than the old one. The line search should have rejected it."
assert np.allclose(np.asarray(Un)[0], U0[0] + al * k0[0]), "At the first step x equals the old state, so u should be the old action plus alpha times k."
fb = np.array([Un[t] - U0[t] - al * k0[t] - K0[t] @ (Xn[t] - X0[t]) for t in range(T)])
assert np.abs(fb).max() < 1e-6, "The actions do not follow u = U + alpha k + K (x - X). Alpha belongs to k only."
def _try(a):
    x, A, B = X0[0], [], []
    for t in range(T):
        u = U0[t] + a * k0[t] + K0[t] @ (x - X0[t]); A.append(x); B.append(u); x = step(x, u)
    return cost(A, B)
assert al == 1 or _try(2 * al) >= cost(X0, U0), "A larger alpha would already have worked. Try them from large to small and stop at the first that helps."
Xs, Us, a0 = improve(X0, U0, K0, 0 * k0)
assert a0 == 0 and np.allclose(Us, U0), "If no step size lowers the cost, return the old trajectory and 0."
`,after:'The first steps are cut down a lot, because the model built around a hanging pole says little about a swinging one. Later the full step often works. Without the line search the cost jumps up instead, which you can see in the second demo of this clip.'},

cem:{wrong:[[['np.argsort(scores)[-M:]','np.argsort(scores)[:M]']],[['sd = elites.std(axis=0)','sd = sd']],[['mu = elites.mean(axis=0)','mu = A.mean(axis=0)']],[['sd = elites.std(axis=0)','sd = elites.std()']]],
title:'CEM as the planner inside MPC',task:'Write `cem`. In each round: draw `N` plans from a Gaussian with mean `mu` and standard deviation `sd` (one per number in the plan), score them with `J`, keep the `M` with the **highest** scores, and refit `mu` and `sd` to those. Return the final `mu`. The MPC loop below calls it at every control step and starts from the last plan, shifted by one.',
hint:['mu and sd have shape (T, 2), and the batch of plans has shape (N, T, 2). J takes the whole batch and returns N scores.','np.argsort sorts from low to high, so the best M are the last M. Take the mean and standard deviation over axis 0, the axis of the plans.','A = mu + sd * rng.normal(size=(N,) + mu.shape); scores = J(A); elites = A[np.argsort(scores)[-M:]]; mu = elites.mean(axis=0); sd = elites.std(axis=0)'],
starter:r`import numpy as np
import lab
from lab10 import move, gap, score    # move(x, u): one real step.  score(x, plans, goal): J for many plans at once

def cem(J, mu, sd, N, M, rounds, rng):
    """Cross-entropy method. mu, sd: shape (T, 2). J maps plans (N, T, 2) to scores (N,)."""
    for _ in range(rounds):
        # TODO: sample N plans, score them, pick the M best, refit mu and sd
        pass
    return mu

def mpc(x, goal, horizon, rng, steps=45, push=None):
    path, mu = [x[:2]], np.zeros((horizon, 2))
    for t in range(steps):
        mu = cem(lambda A: score(x, A, goal), mu, np.full(mu.shape, 2.0), 100, 10, 3, rng)
        x = move(x, mu[0])                                # run only the first action
        if t == push:
            x = x + np.array([0, 0, 0, 1.2])              # someone shoves the arm
        mu = np.vstack([mu[1:], np.zeros((1, 2))])        # shift the plan: warm start for the next step
        path.append(x[:2])
    return np.array(path)

start, goal = np.array([-1.6, -0.2, 0, 0]), np.array([1.6, 0.2])
for horizon in [2, 5, 10]:
    p = mpc(start, goal, horizon, np.random.default_rng(0))
    d = np.linalg.norm(p - goal, axis=1)
    there = np.argmax(d < 0.15) if (d < 0.15).any() else None
    print(f"horizon {horizon / 10:.1f} s: reached the goal after {'never' if there is None else f'{there / 10:.1f} s'},  closest gap to a mug {18.5 * gap(p).min():.1f} cm")
p = mpc(start, goal, 10, np.random.default_rng(0), push=8)
print(f"with a shove: ends {18.5 * np.linalg.norm(p[-1] - goal):.1f} cm from the goal")
lab.show(p, "red")
`,
solution:[['pick the M best, refit mu and sd\n        pass\n','pick the M best, refit mu and sd\n        A = mu + sd * rng.normal(size=(N,) + mu.shape)\n        scores = J(A)\n        elites = A[np.argsort(scores)[-M:]]\n        mu = elites.mean(axis=0)\n        sd = elites.std(axis=0)\n']],
check:r`
import numpy as np
best = np.array([[1.0, -2.0], [0.5, 3.0], [-1.5, 0.0]]); w = np.array([[1.0, 9.0], [4.0, 1.0], [1.0, 25.0]]); seen = []
def _J(A):
    A = np.asarray(A); assert A.shape == (200, 3, 2), f"J should get all N plans at once, shape (200, 3, 2). It got {A.shape}."
    seen.append(A.copy()); return -(w * (A - best) ** 2).sum((1, 2))
out = np.asarray(cem(_J, np.zeros((3, 2)), np.full((3, 2), 2.0), 200, 20, 12, np.random.default_rng(0)))
assert len(seen) == 12, f"With rounds = 12, J should be called 12 times. It was called {len(seen)} times."
assert out.shape == (3, 2), f"cem should return a plan of shape (3, 2), yours is {out.shape}."
assert abs(seen[0].std() - 2) < 0.15 and abs(seen[0].mean()) < 0.25, "The first round should sample from the mu and sd that were passed in."
e = seen[0][np.argsort(-(w * (seen[0] - best) ** 2).sum((1, 2)))[-20:]]
assert np.abs(seen[1].mean(0) - e.mean(0)).max() < 0.5, "The second round is not centred on the mean of the best 20 plans. Did you keep the highest scores?"
q = seen[1].std(0) / e.std(0)
assert np.abs(q - 1).max() < 0.25, "The spread of the second round should be the standard deviation of the elites, one value per number in the plan."
assert np.abs(out - best).max() < 0.05, f"After 12 rounds the plan should sit on the best one. The largest error is {np.abs(out - best).max():.2f}."
`,after:'With a horizon of 0.2 s the arm creeps, because inside such a short plan extra speed costs effort and gains little. With 1 s it arrives in less than half the time. It also recovers from the shove, because every plan starts from where the arm really is. CEM needed no derivatives for this. The price is 300 simulated plans per control step.'}
};
