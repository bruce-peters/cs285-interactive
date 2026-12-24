// Python exercises for Lecture 15.
const r=String.raw;
export const labs={
phantom:{title:'A target that only trusts the log',task:'Write `target`, the number that $Q(s,a)$ is pulled toward: $r+0.9\\max_{a\'}Q(s\',a\')$. With `trust=True`, take the max only over actions that were logged in $s\'$. If the run ended with this move (`done`), there is no next state, so the target is just $r$. The table `Q` starts with small random guesses, like a fresh network. Logged entries get corrected. The others never do.',
hint:['There are three cases: the run is over, any action may be used, or only the logged ones.','logged[s2] is a list of action numbers. Q[s2] is an array of 4 numbers, so Q[s2][logged[s2]] picks the logged entries.','if done: return r. Otherwise: q = Q[s2][logged[s2]] if trust else Q[s2], and return r + GAMMA * q.max()'],
starter:r`import numpy as np
import lab

GAMMA = 0.9
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]      # right, left, front, back

def target(Q, logged, r, s2, done, trust):
    """Q[s] holds 4 values. logged[s] lists the actions seen in s. Return the target."""
    # TODO
    return 0.0

def walk(*pts):
    out = [pts[0]]
    for b in pts[1:]:
        while out[-1] != b:
            (i, j), (I, J) = out[-1], b
            out.append((i + (I > i) - (I < i), j) if i != I else (i, j + (J > j) - (J < j)))
    return out

start, goal = (0, 4), (8, 4)
# two bad runs: a good first half that then dawdles, and a slow first half with a good finish
runs = [walk(start, (4, 4), (4, 0), (6, 0), (6, 2), (8, 2), goal),
        walk(start, (0, 0), (2, 0), (2, 2), (4, 2), (4, 4), goal)]
log = []
for run in runs:
    for s, n in zip(run, run[1:]):
        log.append((s, MOVES.index((n[0] - s[0], n[1] - s[1])), 1.0 * (n == goal), n, n == goal))

def learn(trust, sweeps=60, seed=1):
    rng = np.random.default_rng(seed)
    Q = {(i, j): rng.random(4) for i in range(9) for j in range(6)}
    logged = {}
    for s, a, *_ in log:
        logged.setdefault(s, []).append(a)
    for _ in range(sweeps):
        for s, a, r, s2, done in log:
            Q[s][a] = target(Q, logged, r, s2, done, trust)
    s, route = start, [start]
    while s != goal and len(route) < 40:
        acts = logged[s] if trust and s in logged else [0, 1, 2, 3]
        a = max(acts, key=lambda a: Q[s][a])
        s = (min(8, max(0, s[0] + MOVES[a][0])), min(5, max(0, s[1] + MOVES[a][1])))
        route.append(s)
    return Q, route

print("logged runs take", [len(run) - 1 for run in runs], "moves")
at = lambda cells: np.array([[(i - 4) * 0.4, (j - 2.5) * 0.4] for i, j in cells])
for run in runs:
    lab.show(at(run), "black")
for trust, color in [(False, "grey"), (True, "red")]:
    Q, route = learn(trust)
    print("only logged actions:" if trust else "any action:         ", "reaches the tray:", route[-1] == goal, "  moves:", len(route) - 1)
    lab.show(at(route), color)
`,
solution:[['    # TODO\n    return 0.0','    if done:\n        return r\n    q = Q[s2][logged[s2]] if trust else Q[s2]\n    return r + GAMMA * q.max()']],
wrong:[[['Q[s2][logged[s2]] if trust else Q[s2]','Q[s2]']],[['Q[s2][logged[s2]] if trust else Q[s2]','np.where(np.isin(np.arange(4), logged[s2]), Q[s2], 0) if trust else Q[s2]']],[['    if done:\n        return r\n','    if done:\n        return r + GAMMA * Q[s2].max()\n']],[['q.max()','q.mean()']],[['r + GAMMA * q.max()','r + q.max()']]],
check:r`
import numpy as np
_Q = {0: np.array([.2, .9, .4, .1]), 1: np.array([5., 1., 2., 3.])}; _L = {0: [0, 2], 1: [1]}
_t = lambda *a: float(target(_Q, _L, *a))
assert abs(_t(.5, 0, True, True) - .5) < 1e-9 and abs(_t(.5, 0, True, False) - .5) < 1e-9, "When done is True the run is over. The target is the reward and nothing else."
assert abs(_t(.5, 0, False, False) - (.5 + .9 * .9)) < 1e-9, f"With trust=False, use the largest of all 4 values, times 0.9. Expected {.5 + .81:.2f}, got {_t(.5, 0, False, False):.2f}."
assert abs(_t(0., 0, False, True) - .36) < 1e-9, f"With trust=True, actions 0 and 2 were logged here, with values 0.2 and 0.4. The target should be 0.36, yours is {_t(0., 0, False, True):.2f}."
assert abs(_t(1., 1, False, True) - 1.9) < 1e-9, "Only action 1 was logged in this state, so its value is the one to use."
assert abs(float(target({0: np.array([-3., -1., -2., -4.])}, {0: [0, 2]}, 0., 0, False, True)) + 1.8) < 1e-9, "With negative values, an action without data must not count as 0. Leave it out of the max."
_route = learn(True)[1]
assert _route[-1] == goal and len(_route) - 1 == 8, "The red route should reach the tray in 8 moves."
`,after:'Each logged run takes 16 moves. With the safe target the route takes 8: it joins the good half of each. With the plain max, the arm follows a random guess that no data ever corrected. That is why a good fit on the log is not enough.'},

doubly:{title:'Doubly robust, from the last step to the first',task:'Write `doubly_robust`. For each logged run, go backward: $\\bar V=\\hat V(s_t)+\\rho_t\\,(r_t+\\gamma\\bar V_{next}-\\hat Q(s_t,a_t))$, starting from $\\bar V=0$ after the last step. All inputs have one row per run and one column per step. Return one number per run.',
hint:['Keep one array with N numbers, start it at zero, and update it once per step.','Loop t from T-1 down to 0 and use column t of each input.','for t in reversed(range(T)): est = v[:, t] + rho[:, t] * (r[:, t] + gamma * est - q[:, t])'],
starter:r`import numpy as np
import lab15

def doubly_robust(rho, r, q, v, gamma=1.0):
    """rho = new chance / old chance of the logged action, r = reward,
    q = learned Q(s,a), v = learned V(s). All (N, T). Return (N,)."""
    N, T = r.shape
    est = np.zeros(N)
    # TODO: go backward over the steps
    return est

new, old = 0.8, 0.5          # chance to go fast
print(" T    truth   per decision       doubly robust      learned Q alone")
for T in [5, 10, 20]:
    S, A, R = lab15.bin_runs(100 * 50, T, old, seed=2)
    rho = np.where(A == 1, new / old, (1 - new) / (1 - old))
    Q, V = lab15.bin_values(new, T)
    truth = V[0, 0]
    wrong = np.array([0.8, 1.2])                       # the learned Q is 20% off
    t = np.arange(T)
    q = Q[t, S, A] * wrong[A]
    v = ((1 - new) * Q[..., 0] * wrong[0] + new * Q[..., 1] * wrong[1])[t, S]
    is_, dr = doubly_robust(rho, R, 0 * q, 0 * v), doubly_robust(rho, R, q, v)
    err = lambda x: 100 * np.sqrt(np.mean((x.reshape(50, 100).mean(1) - truth)**2)) / truth
    print(f"{T:2d}   {truth:6.2f}   error {err(is_):4.0f}%        error {err(dr):4.0f}%        error {100 * abs(v[0, 0] / truth - 1):4.0f}%")
`,
solution:[['    # TODO: go backward over the steps\n','    for t in reversed(range(T)):\n        est = v[:, t] + rho[:, t] * (r[:, t] + gamma * est - q[:, t])\n']],
wrong:[[['reversed(range(T))','range(T)']],[['v[:, t] + rho[:, t] * (r[:, t] + gamma * est - q[:, t])','v[:, t] + rho[:, t] * (r[:, t] - q[:, t]) + gamma * est']],[['r[:, t] + gamma * est - q[:, t]','r[:, t] + est - q[:, t]']],[['v[:, t] + rho[:, t] * (r[:, t] + gamma * est - q[:, t])','rho[:, t] * (r[:, t] + gamma * est - q[:, t] + v[:, t])']]],
check:r`
import numpy as np
_g = np.random.default_rng(3); _r, _q, _v = _g.normal(size=(3, 4, 6)); _p = _g.uniform(.3, 2, size=(4, 6))
def _ref(p, r, q, v, g):
    out = []
    for i in range(len(r)):
        e = 0.0
        for t in range(r.shape[1] - 1, -1, -1):
            e = v[i, t] + p[i, t] * (r[i, t] + g * e - q[i, t])
        out.append(e)
    return np.array(out)
_got = np.asarray(doubly_robust(_p, _r, _q, _v, .9), float)
assert _got.shape == (4,), f"Return one number per run, shape (4,). Yours is {_got.shape}."
_z = np.zeros((4, 6)); _o = np.ones((4, 6))
assert np.allclose(doubly_robust(_o, _r, _z, _z, 1.0), _r.sum(1)), "With all ratios 1 and a learned Q of zero, the answer is the plain sum of rewards."
_w = np.cumprod(_p, 1) * .9 ** np.arange(6)
assert np.allclose(doubly_robust(_p, _r, _z, _z, .9), (_w * _r).sum(1)), "With a learned Q of zero this should be per-decision importance sampling: each reward times the ratios up to that step, and gamma. Check the order of the loop, where rho multiplies, and gamma."
assert np.allclose(_got, _ref(_p, _r, _q, _v, .9)), "The part with the learned Q and V does not match. V is added on its own, outside the ratio. Q is subtracted inside it."
`,after:'Set both learned values to 0 and the formula turns back into per-decision importance sampling. A learned Q that is 20% off is a biased answer by itself. Inside this formula it lowers the noise and adds no bias. The error still grows with the number of picks. At 20 picks the slightly wrong Q alone is closer to the truth than either weighted estimate.'},

lstdq:{title:'LSTD for Q, with the right next action',task:'Write `lstdq`: $w=(\\Phi^\\top\\Phi-\\gamma\\,\\Phi^\\top\\Phi\')^{-1}\\Phi^\\top\\vec r$. Row $i$ of $\\Phi$ is `phi(s, a)` for the logged pair. Row $i$ of $\\Phi\'$ is `phi(s2, policy[s2])`: the action the policy would take, which nobody logged. The rest of the code runs policy iteration with it.',
hint:['Build two matrices with one row per logged move. phi takes arrays, so no loop is needed.','P = phi(S, A) and P2 = phi(S2, policy[S2]). Then A_ = P.T @ P - GAMMA * P.T @ P2 and b = P.T @ R.','return np.linalg.solve(P.T @ P - GAMMA * P.T @ P2 + 1e-6 * np.eye(P.shape[1]), P.T @ R)'],
starter:r`import numpy as np
import lab15

GAMMA = 0.97

def phi(s, a):
    """One feature per (stop, action), 40 in total. The tray has none: its value is 0."""
    s, a = np.asarray(s), np.asarray(a)
    F = np.zeros((len(s), 2 * lab15.STOPS))
    F[np.arange(len(s)), a * lab15.STOPS + s] = s != lab15.TRAY
    return F

def lstdq(S, A, R, S2, policy):
    """Return the weights w, so that Q(s,a) = phi(s,a) @ w for this policy."""
    # TODO. Add 1e-6 to the diagonal of the matrix, so that it can always be inverted.
    return np.zeros(2 * lab15.STOPS)

def improve(S, A, R, S2, rounds=20):
    stops = np.arange(lab15.STOPS)
    policy = 0 * stops                     # start with: always left
    for _ in range(rounds):
        w = lstdq(S, A, R, S2, policy)
        q = np.stack([phi(stops, 0 * stops) @ w, phi(stops, 0 * stops + 1) @ w], 1)
        policy = q.argmax(1)
    return policy, q

for p_left in [0.3, 0.02]:
    S, A, R, S2 = lab15.rail_log(1000, p_left, seed=1)
    policy, q = improve(S, A, R, S2)
    tried = len(np.unique(S[A == 0]))
    print(f"{p_left:.0%} left moves in the log, tried at {tried} of 19 stops")
    print("   policy:", "".join("<>"[a] for a in policy[:19]) + "T", f"  expects cost {-q[:19].max(1).mean():.1f}, really {lab15.rail_cost(policy):.1f}")
`,
solution:[['    # TODO. Add 1e-6 to the diagonal of the matrix, so that it can always be inverted.\n    return np.zeros(2 * lab15.STOPS)','    P, P2 = phi(S, A), phi(S2, policy[S2])\n    M = P.T @ P - GAMMA * P.T @ P2 + 1e-6 * np.eye(P.shape[1])\n    return np.linalg.solve(M, P.T @ R)']],
wrong:[[['phi(S2, policy[S2])','phi(S2, A)']],[['P.T @ P - GAMMA * P.T @ P2','P.T @ P - P.T @ P2']],[['    M = P.T @ P - GAMMA * P.T @ P2 + 1e-6 * np.eye(P.shape[1])\n    return np.linalg.solve(M, P.T @ R)','    D = P - GAMMA * P2\n    return np.linalg.lstsq(D, R, rcond=None)[0]']]],
check:r`
import numpy as np
_g = np.random.default_rng(5); _n = 6000
_S = _g.integers(0, 19, _n); _A = _g.integers(0, 2, _n); _R = _g.normal(size=_n) - 1
_S2 = np.where(_g.random(_n) < .3, _S, np.clip(_S + 2 * _A - 1, 0, 19)); _pi = _g.integers(0, 2, 20)
_w = np.asarray(lstdq(_S, _A, _R, _S2, _pi), float)
assert _w.shape == (40,), f"w should have 40 numbers, yours has shape {_w.shape}."
_c = np.zeros((40, 40)); _rr = np.zeros(40); _k = np.zeros(40)
for s, a, r_, s2 in zip(_S, _A, _R, _S2):
    i = a * 20 + s; _k[i] += 1; _rr[i] += r_
    if s2 != 19: _c[i, _pi[s2] * 20 + s2] += 1
_ok = _k > 0; _k[~_ok] = 1; _I = np.eye(40)
_q = np.linalg.solve(_I - GAMMA * _c / _k[:, None], _rr / _k)
_e = np.abs(_w[_ok] - _q[_ok]).max()
_cd = np.zeros((40, 40))
for s, a, s2 in zip(_S, _A, _S2):
    if s2 != 19: _cd[a * 20 + s, a * 20 + s2] += 1
_qd = np.linalg.solve(_I - GAMMA * _cd / _k[:, None], _rr / _k)
assert np.abs(_w).max() > 0, "The weights are still all zero."
assert np.abs(_w[_ok] - _qd[_ok]).max() > .05, "You used the logged action again for the next state. The next action must come from the policy: policy[S2]."
assert _e < .05, f"The values are off by up to {_e:.2f}. Check gamma, the next action policy[S2], the 1e-6 on the diagonal, and that you solve (P.T @ P - gamma P.T @ P2) w = P.T @ R. Minimizing |(P - gamma P2) w - R|^2 is a different problem and gives another answer."
`,after:'With 30% left moves in the log the policy is right at every stop. With 2% it goes left wherever nobody tried it, because no data means a weight of 0, and 0 beats every real cost. The policy expects a tiny cost and gets the worst one.'},

kl:{title:'Forward and reverse KL',task:'Write `kls`. Both inputs are histograms over the same bins. Return two numbers: the forward KL $D(\\pi_\\beta\\|\\pi)$ and the reverse KL $D(\\pi\\|\\pi_\\beta)$. The code then fits one Gaussian bump to data with two bumps, once with each.',
hint:['A KL is an average of a log ratio. The distribution on the left does the averaging and sits on top of the ratio.','Forward: sum of beta * log(beta / pi). For the reverse, swap the two.','return (beta * np.log(beta / pi)).sum(), (pi * np.log(pi / beta)).sum()'],
starter:r`import numpy as np

x = np.linspace(-2, 2, 81)
def bump(center, width):
    p = np.exp(-0.5 * ((x - center) / width)**2) + 1e-12
    return p / p.sum()

def kls(beta, pi):
    """Return (forward, reverse) = (D(beta || pi), D(pi || beta))."""
    # TODO
    return 0.0, 0.0

beta = 0.65 * bump(-1.0, 0.17) + 0.35 * bump(0.75, 0.17)   # the log
q = np.where(x > 0, 0.55, 0.35)                            # right is better
fits = [(c, w) for c in np.linspace(-1.5, 1.5, 61) for w in [0.1, 0.17, 0.3, 0.5, 0.8]]

for name, k in [("forward", 0), ("reverse", 1)]:
    for lam in [1.0, 0.1]:
        c, w = max(fits, key=lambda f: bump(*f) @ q - lam * kls(beta, bump(*f))[k])
        inside = bump(c, w)[beta > 0.002].sum()
        print(f"{name}, lambda {lam:.1f}:  center {c:5.2f}  width {w:.2f}   {inside:4.0%} of grips where the data is")
`,
solution:[['    # TODO\n    return 0.0, 0.0','    return (beta * np.log(beta / pi)).sum(), (pi * np.log(pi / beta)).sum()']],
wrong:[[['(beta * np.log(beta / pi)).sum(), (pi * np.log(pi / beta)).sum()','(pi * np.log(pi / beta)).sum(), (beta * np.log(beta / pi)).sum()']],[['(pi * np.log(pi / beta)).sum()','-(pi * np.log(beta)).sum()']],[['(beta * np.log(beta / pi)).sum()','(beta * np.log(pi / beta)).sum()']]],
check:r`
import numpy as np
_a, _b = np.array([.5, .3, .2]), np.array([.1, .3, .6])
_F, _R = .5 * np.log(5) + .2 * np.log(1 / 3), .1 * np.log(.2) + .6 * np.log(3)
_f, _r = kls(_a, _b)
assert abs(_f) + abs(_r) > 0, "Both are still 0."
assert not (abs(_f - _R) < 1e-9 and abs(_r - _F) < 1e-9), "The two are swapped. Forward averages over the data, beta. Reverse averages over the policy, pi."
assert abs(_f - _F) < 1e-9, f"The forward KL should be {_F:.3f} here, yours is {_f:.3f}. Weight each log ratio by beta, use the natural log, and add up."
assert abs(_r - _R) < 1e-9, f"The reverse KL should be {_R:.3f} here, yours is {_r:.3f}. Weight each log(pi / beta) by pi, and add up. Did you keep the pi * log(pi) part?"
assert np.allclose(kls(_a, _a), 0), "The KL of a distribution with itself is 0."
`,after:'Forward KL must give every logged grip some chance, so the single bump goes wide and much of it lands between the two spots. Reverse KL picks one spot. With a strong constraint it takes the spot with more data, with a weaker one the spot that pays more.'}};
