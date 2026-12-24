// Python exercises for Lecture 6. Each has: task, starter, solution, hint, check, wrong answers the check must catch.
const r=String.raw;
export const labs={
critic:{title:'Fit a critic by bootstrapping',task:'Write `fit_round`: one round of policy evaluation with bootstrapped targets. The target of a step is its reward plus the old guess for the next state, and no future at all if the run ended there. A table is the simplest critic, so "fit" just means: the new value of a state is the average of its targets.',
hint:['Two parts. First build one target per recorded step from the old V. Then average the targets that belong to the same state.','V[s2] gives the old guess for every next state at once. Multiply it by (1 - done) so that finished runs get no future.','y = r + (1 - done) * V[s2], then return mean_per_state(s, y, V)'],
starter:r`import numpy as np
N = 13                                   # positions on a rail; leaving at the right end pays 10

def collect(runs, rng):
    """Recorded steps of a policy that moves right 52% of the time."""
    S, R, S2, D = [], [], [], []
    for _ in range(runs):
        s = rng.integers(N)
        while True:
            n = s + (1 if rng.random() < 0.52 else -1)
            end = n < 0 or n == N
            S.append(s); R.append(10.0 if n == N else 0.0); S2.append(0 if end else n); D.append(float(end))
            if end: break
            s = n
    return np.array(S, dtype=int), np.array(R), np.array(S2, dtype=int), np.array(D)

def mean_per_state(s, y, old):
    """Average of the targets of each state. States without data keep their old value."""
    total = np.bincount(s, y, minlength=len(old)); count = np.bincount(s, minlength=len(old))
    return np.where(count > 0, total / np.maximum(count, 1), old)

def fit_round(V, s, r, s2, done):
    """One round: targets from the old V, then the fit. Return the new V."""
    # TODO: y = reward + old value of the next state (0 if the run ended), then average per state
    return V.copy()

# the exact values, to compare with
P = np.zeros((N, N)); b = np.zeros(N); b[-1] = 0.52 * 10
for i in range(N):
    if i + 1 < N: P[i, i + 1] = 0.52
    if i > 0: P[i, i - 1] = 0.48
truth = np.linalg.solve(np.eye(N) - P, b)

s, r, s2, done = collect(20, np.random.default_rng(3))
V = np.zeros(N)
for k in range(1, 401):
    V = fit_round(V, s, r, s2, done)
    if k in (1, 10, 50, 200, 400): print(f"round {k:3d}   average error {np.sqrt(np.mean((V - truth) ** 2)):.2f}")

ends = np.flatnonzero(done); start = np.r_[0, ends[:-1] + 1]          # Monte Carlo: every step gets the total of its run
total = np.concatenate([np.full(e - b0 + 1, r[b0:e + 1].sum()) for b0, e in zip(start, ends)])
print(f"Monte Carlo on the same 20 runs: {np.sqrt(np.mean((mean_per_state(s, total, V) - truth) ** 2)):.2f}")
`,
solution:[['    return V.copy()','    y = r + (1 - done) * V[s2]\n    return mean_per_state(s, y, V)']],
wrong:[[['r + (1 - done) * V[s2]','r + V[s2]']],[['V[s2]','V[s]']],[['mean_per_state(s, y, V)','mean_per_state(s2, y, V)']]],
check:r`
import numpy as np
g = np.random.default_rng(1); V_ = g.normal(size=6); s_ = np.array([0, 0, 1, 3, 3, 3, 4]); r_ = g.normal(size=7)
n_ = np.array([1, 2, 3, 4, 0, 1, 5]); d_ = np.array([0, 0, 0, 1, 0, 0, 0.])
out = np.asarray(fit_round(V_.copy(), s_, r_, n_, d_))
assert out.shape == (6,), "Return one value per state."
assert not np.allclose(out, V_), "V did not change. Build the targets and average them."
assert np.isclose(out[4], r_[6] + V_[5]), "State 4 has one step, so its value should be exactly r + V[next state]."
assert np.isclose(out[0], (r_[0] + V_[1] + r_[1] + V_[2]) / 2), "State 0 has two steps, so its value should be the average of their two targets."
assert not np.isclose(out[3], (r_[3] + r_[4] + out[0] + r_[5] + out[1]) / 3), "Build all targets from the old V first. Yours already use values that this round has changed."
assert np.isclose(out[3], (r_[3] + r_[4] + V_[0] + r_[5] + V_[1]) / 3), "State 3 is off. One of its steps ended the run, and that one adds its reward but no next value."
assert np.isclose(out[2], V_[2]), "State 2 has no data, so its value should stay as it was."
`,after:'Round 1 only knows about the last step before a reward. The error drops slowly, round by round, and ends below Monte Carlo on the same runs. With a neural network you do not wait for each fit to finish. You take a few gradient steps on the targets and then make new ones.'},

online:{title:'One online actor-critic step',task:'Write `update`: learn from a single step `(s, a, r, s2, done)`. First compute the advantage estimate. Move `V[s]` by `lr_v` times that number. Then move the policy numbers `H[s]` by `lr_pi` times the advantage times the gradient of $\\log\\pi(a|s)$. For a softmax policy that gradient is 1 for the chosen action and 0 for the others, minus the probabilities. (The slide computes the advantage again after the critic has moved. That only makes the actor\'s step smaller. Both ways pass.)',
hint:['Three lines: the advantage, the critic, the actor. All three use the same single step.','adv = r + gamma * V[s2] - V[s], but without the V[s2] part when done is True. The gradient is np.eye(4)[a] - probs(H, s).','V[s] += lr_v * adv and H[s] += lr_pi * adv * (np.eye(4)[a] - probs(H, s))'],
starter:r`import numpy as np
W, D = 6, 4; START, TRAY = 18, 5          # a 6 x 4 table, numbered row by row
MOVES = [(1, 0), (-1, 0), (0, -1), (0, 1)]

def step(s, a):
    x, z = s % W + MOVES[a][0], s // W + MOVES[a][1]
    s2 = s if not (0 <= x < W and 0 <= z < D) else z * W + x
    return s2, float(s2 == TRAY), s2 == TRAY      # next state, reward, done

def probs(H, s):
    e = np.exp(H[s] - H[s].max()); return e / e.sum()

def update(H, V, s, a, r, s2, done, gamma=0.95, lr_v=0.3, lr_pi=1.0):
    """Change H and V in place, using this one step."""
    # TODO: 1. advantage  2. critic  3. actor
    pass

rng = np.random.default_rng(0)
H, V = np.zeros((W * D, 4)), np.zeros(W * D)
s, t, lengths = START, 0, []
for k in range(8000):
    a = rng.choice(4, p=probs(H, s))
    s2, r, done = step(s, a)
    update(H, V, s, a, r, s2, done)
    s, t = s2, t + 1
    if done or t == 200: lengths.append(t); s, t = START, 0
print("moves per run, first 10:", np.mean(lengths[:10]).round(1), "  last 10:", np.mean(lengths[-10:]).round(1), "  best possible: 8")
print("critic, one row per row of the table:"); print(V.reshape(D, W).round(2))
`,
solution:[['    pass','    adv = r + gamma * V[s2] * (not done) - V[s]\n    V[s] += lr_v * adv\n    H[s] += lr_pi * adv * (np.eye(4)[a] - probs(H, s))']],
wrong:[[[' * (not done)','']],[['adv * (np.eye(4)[a] - probs(H, s))','r * (np.eye(4)[a] - probs(H, s))']],[['(np.eye(4)[a] - probs(H, s))','np.eye(4)[a]']],[['H[s] += lr_pi * adv','H[s] -= lr_pi * adv']]],
check:r`
import numpy as np
g = np.random.default_rng(2)
def ref(H, V, s, a, r, s2, done, gamma, lv, lp):
    H, V = H.copy(), V.copy(); d = r + (0 if done else gamma * V[s2]) - V[s]; p = np.exp(H[s]) / np.exp(H[s]).sum(); e = np.zeros(4); e[a] = 1
    V[s] += lv * d; late = r + (0 if done else gamma * V[s2]) - V[s]      # the slide's order: advantage from the new critic
    return H[s] + lp * d * (e - p), H[s] + lp * late * (e - p), H, V
for done in [False, True]:
    H0, V0 = g.normal(size=(24, 4)), g.normal(size=24); H1, V1 = H0.copy(), V0.copy()
    update(H1, V1, 3, 2, 0.7, 9, done, gamma=0.9, lr_v=0.2, lr_pi=0.5); row, row2, H2, V2 = ref(H0, V0, 3, 2, 0.7, 9, done, 0.9, 0.2, 0.5)
    assert not (np.allclose(H1, H0) and np.allclose(V1, V0)), "Nothing changed. Update H and V in place."
    assert np.allclose(V1, V2), ("The critic is off for a step that ended the run. There is no future after done." if done else "The critic should move by lr_v * (r + gamma * V[s2] - V[s]).")
    assert not np.allclose(H1, H0), "The critic is right, but H did not change. The actor has to move too."
    assert np.allclose(H1[3], row) or np.allclose(H1[3], row2), "The critic is right, the actor is not. H[s] should move by lr_pi * advantage * (one-hot of a, minus the probabilities)."
    H1[3] = H0[3]; assert np.allclose(H1, H0), "Only the row H[s] should change."
`,after:'The arm gets close to the best route, one step at a time, without ever storing a whole run. With networks this exact loop is shaky, because one step makes a very noisy gradient. That is what parallel workers and replay buffers are for, in the next clip.'},

offpolicy:{title:'Fix the critic for old data',task:'Write `targets` for a critic $Q(s,a)$ trained from a replay buffer. The stored next action was picked by an old policy, so do not use it. Average $Q(s\',\\cdot)$ with the chances of the policy you have <b>now</b>: `pi[s2]` holds one row of probabilities per step. No future after `done`.',
hint:['You need one number per recorded step: the expected Q at the next state, if the current policy picks the action.','pi[s2] and Q[s2] both have shape (steps, 2). Multiply them and sum over the actions.','return r + gamma * (1 - done) * (pi[s2] * Q[s2]).sum(axis=1)'],
starter:r`import numpy as np
N, GAMMA = 9, 0.95                       # 9 positions on a rail; action 1 is right, 0 is left
def policy(p): return np.tile([1 - p, p], (N, 1))      # moves right with chance p

def collect(n, p, rng):
    """A buffer filled by a policy that moved right with chance p."""
    s = rng.integers(N, size=n).astype(int); a = (rng.random(n) < p).astype(int)
    d = np.where((rng.random(n) < 0.9) == (a == 1), 1, -1)          # 10% of the moves go the wrong way
    s2 = s + d; done = ((s2 < 0) | (s2 == N)).astype(float)
    a2 = (rng.random(n) < p).astype(int)                            # what the OLD policy did next
    return s, a, 10.0 * (s2 == N), np.clip(s2, 0, N - 1), done, a2

def targets(Q, pi, r, s2, done, a2, gamma=GAMMA):
    """One target per step, for the policy pi that we have now."""
    # TODO: a2 is what the old policy did. You want the average over what pi would do.
    return r + gamma * (1 - done) * Q[s2, a2]

def fit(data, pi, rounds=300):
    s, a, r, s2, done, a2 = data; Q = np.zeros((N, 2)); i = 2 * s + a; n = np.maximum(np.bincount(i, minlength=2 * N), 1)
    for _ in range(rounds): Q = (np.bincount(i, targets(Q, pi, r, s2, done, a2), 2 * N) / n).reshape(N, 2)
    return (pi * Q).sum(1)

def truth(p):                            # exact values of a policy, by solving the linear equations
    up = 0.9 * p + 0.1 * (1 - p); P = np.diag(np.full(N - 1, up), 1) + np.diag(np.full(N - 1, 1 - up), -1); b = np.zeros(N); b[-1] = 10 * up
    return np.linalg.solve(np.eye(N) - GAMMA * P, b)

data = collect(4000, 0.5, np.random.default_rng(0))      # all of it from an old policy, right half of the time
print("fitted, for the policy now:", fit(data, policy(0.9)).round(1))
print("true value, policy now:    ", truth(0.9).round(1))
print("true value, old policy:    ", truth(0.5).round(1))
`,
solution:[['    return r + gamma * (1 - done) * Q[s2, a2]','    return r + gamma * (1 - done) * (pi[s2] * Q[s2]).sum(axis=1)']],
wrong:[[['(pi[s2] * Q[s2]).sum(axis=1)','Q[s2].max(axis=1)']],[['(pi[s2] * Q[s2]).sum(axis=1)','Q[s2].mean(axis=1)']],[[' * (1 - done) * (pi',' * (pi']]],
check:r`
import numpy as np
g = np.random.default_rng(5); Q_ = g.normal(size=(9, 2)); pi_ = g.dirichlet([1, 1], size=9); s_ = np.array([1, 4, 7, 2]); r_ = g.normal(size=4); d_ = np.array([0, 0, 1, 0.])
want = np.array([r_[i] + 0.8 * (1 - d_[i]) * sum(pi_[s_[i], b] * Q_[s_[i], b] for b in range(2)) for i in range(4)])
got = np.asarray(targets(Q_, pi_, r_, s_, d_, np.array([0, 1, 0, 1]), gamma=0.8)); got2 = np.asarray(targets(Q_, pi_, r_, s_, d_, np.array([1, 0, 1, 0]), gamma=0.8))
assert got.shape == (4,), f"One target per step, so shape (4,). Yours is {got.shape}."
assert np.allclose(got, got2), "Your targets change when the stored next action changes. That action belongs to the old policy."
assert np.isclose(got[2], r_[2]), "Step 3 ended the run, so its target is only the reward."
assert np.allclose(got, want), "Weight Q[s2] with the probabilities pi[s2] and sum over the actions. It is not the max and not the plain mean."
`,after:'With the stored action you get values that belong mostly to the old policy. With your fix the critic matches the policy you have now, from data it never collected. In a continuous action space you cannot sum over all actions, so you draw one or a few from the current policy instead.'},

nstep:{title:'n-step advantages, and what n costs',task:'Write `n_step`: advantage estimates for every step of one run. Add up `n` discounted rewards, then add the critic\'s value of the state you got to, discounted `n` times, and subtract `V[t]`. If fewer than `n` steps are left, stop at the end of the run. `V` has one more entry than `r`, and `V[T]` is 0.',
hint:['For step t, use m = min(n, T - t) real rewards. Everything is discounted relative to step t, not to step 0.','The rewards are r[t:t+m] and their weights are gamma ** np.arange(m). The critic term is gamma**m * V[t+m].','adv[t] = (gamma ** np.arange(m) * r[t:t+m]).sum() + gamma**m * V[t+m] - V[t]'],
starter:r`import numpy as np
GAMMA = 0.95

def n_step(r, V, n, gamma=GAMMA):
    """r: (T,) rewards, V: (T+1,) critic values. Return (T,) advantages."""
    T = len(r); adv = np.zeros(T)
    for t in range(T):
        pass  # TODO
    return adv

# A grip slowly gets better or worse. Reward = quality / 10 + noise. At step 0 we may re-grip: costs 0.5, adds 2 to the quality.
def runs(K, rng, T=60):
    a = np.arange(K) % 2; q = np.full(K, 5); R, S = [], []             # every other run re-grips
    for t in range(T):
        S.append(q); R.append(q / 10 + 0.15 * rng.normal(size=K) - 0.5 * a * (t == 0))
        if t == 0: q = q + 2 * a
        u = rng.random(K); q = q + np.where(u < 0.05 * (10 - q), 1, np.where(u < 0.5, -1, 0))   # drifts back toward 5
    return a, np.array(R).T, np.array(S).T

def critic(q, skill):                     # skill 1: a good critic. Less: too flat, as when half trained
    return 10 + skill * 0.69 * (q - 5)

rng = np.random.default_rng(0)
a, R, S = runs(1000, rng)
for skill in [1.0, 0.4]:
    print("good critic:" if skill == 1 else "half trained critic:")
    for n in [1, 5, 60]:
        g = np.array([n_step(r[:n], np.append(critic(q, skill), 0)[:n + 1], n)[0] for r, q in zip(R, S)])
        print(f"   n = {n:2d}   re-gripping looks better by {g[a == 1].mean() - g[a == 0].mean():5.2f}   spread of one estimate: {g[a == 1].std():.2f}")
`,
solution:[['        pass  # TODO','        m = min(n, T - t)\n        adv[t] = (gamma ** np.arange(m) * r[t:t+m]).sum() + gamma ** m * V[t + m] - V[t]']],
wrong:[[['gamma ** m * V[t + m]','V[t + m]']],[['m = min(n, T - t)','m = min(n + 1, T - t)']],[[' - V[t]','']],[['gamma ** np.arange(m) *','gamma ** np.arange(t, t + m) *']]],
check:r`
import numpy as np
g = np.random.default_rng(3); r_ = g.normal(size=7); V_ = np.append(g.normal(size=7), 0.0); gm = 0.8
def ref(n):
    out = []
    for t in range(7):
        x, k = 0.0, 0
        while k < n and t + k < 7: x += gm ** k * r_[t + k]; k += 1
        out.append(x + gm ** k * V_[t + k] - V_[t])
    return np.array(out)
one = np.asarray(n_step(r_, V_, 1, gamma=gm)); assert one.shape == (7,), "Return one advantage per step."
assert np.allclose(one, ref(1)), "n = 1 should give r[t] + gamma * V[t+1] - V[t]. Check how many rewards you add, and the discount on V."
assert np.allclose(n_step(r_, V_, 3, gamma=gm), ref(3)), "n = 3 is off. Count the discount from step t, and discount V[t+m] m times."
assert np.allclose(n_step(r_, V_, 50, gamma=gm), ref(50)), "With a large n you should get the full sum of rewards minus V[t]. Stop at the end of the run."
`,after:'The exact answer is 0.68. With a good critic every n gets close, and n = 1 has the smallest spread. With the half trained critic n = 1 says re-gripping is hardly worth it or even a loss, which is wrong. n = 60 is still right on average, at the price of spread. GAE averages over all n instead of picking one. You will write its recursion in homework 2.'},

parallel:{title:'Update from many workers at once',task:'Write `update` for a batch with one step from each of `W` parallel robots. Compute all advantages first, from the old `V`. Then change `V` and `H` by the <b>average</b> over the workers: each worker adds `lr / W` times its own change. Watch out: several workers can be in the same state, and all of them must count.',
hint:['The formulas are the ones from clip 2, with arrays instead of numbers. The trap is the last step, adding to H and V.','V[s] += x keeps only one of the changes when s has repeats. np.add.at(V, s, x) adds all of them.','np.add.at(V, s, lr_v / W * adv) and np.add.at(H, s, lr_pi / W * adv[:, None] * (np.eye(4)[a] - P[s])) with P = probs(H)'],
starter:r`import numpy as np
NX, NZ = 6, 4; START, TRAY = 18, 5
def step(s, a):
    """Many robots at once: s and a are arrays."""
    x = s % NX + np.array([1, -1, 0, 0])[a]; z = s // NX + np.array([0, 0, -1, 1])[a]
    s2 = np.where((x >= 0) & (x < NX) & (z >= 0) & (z < NZ), z * NX + x, s)
    return s2, (s2 == TRAY) * 1.0, s2 == TRAY

def probs(H):
    e = np.exp(H - H.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def update(H, V, s, a, r, s2, done, gamma=0.95, lr_v=0.3, lr_pi=1.0):
    """s, a, r, s2, done: arrays with one entry per worker. Change H and V in place."""
    W = len(s)
    # TODO: advantages from the old V, then add lr / W times every worker's change
    pass

for W in [1, 16]:
    late = []
    for seed in range(4):
        rng = np.random.default_rng(seed); H, V = np.zeros((NX * NZ, 4)), np.zeros(NX * NZ)
        s, t, n = np.full(W, START), np.zeros(W, int), []
        for k in range(2000):
            a = (rng.random((W, 1)) > probs(H)[s].cumsum(1)).sum(1).clip(0, 3)
            s2, r, done = step(s, a); update(H, V, s, a, r, s2, done, lr_v=0.3 * W ** 0.5, lr_pi=W ** 0.5)
            t += 1; over = done | (t == 200); n += list(t[over]); s = np.where(over, START, s2); t = np.where(over, 0, t)
        late.append(np.mean(n[-30:]))
    print(f"{W:2d} workers, 2000 updates: moves per run at the end, 4 trainings:", np.round(late, 1), "  (best is 8)")
`,
solution:[['    pass','    adv = r + gamma * V[s2] * (1 - done) - V[s]\n    G = adv[:, None] * (np.eye(4)[a] - probs(H)[s])\n    np.add.at(V, s, lr_v / W * adv)\n    np.add.at(H, s, lr_pi / W * G)']],
wrong:[[['np.add.at(V, s, lr_v / W * adv)','V[s] += lr_v / W * adv'],['np.add.at(H, s, lr_pi / W * G)','H[s] += lr_pi / W * G']],[['lr_v / W','lr_v'],['lr_pi / W','lr_pi']],[[' * (1 - done)','']]],
check:r`
import numpy as np
g = np.random.default_rng(4); H0, V0 = g.normal(size=(24, 4)), g.normal(size=24)
s_, a_, r_, n_, d_ = np.array([3, 3, 7, 3]), np.array([0, 2, 1, 0]), g.normal(size=4), np.array([4, 9, 6, 2]), np.array([False, False, True, False])
V1, H1 = V0.copy(), H0.copy()
for i in range(4):
    d = r_[i] + (0 if d_[i] else 0.9 * V0[n_[i]]) - V0[s_[i]]; p = np.exp(H0[s_[i]]) / np.exp(H0[s_[i]]).sum(); e = np.zeros(4); e[a_[i]] = 1
    V1[s_[i]] += 0.2 / 4 * d; H1[s_[i]] += 0.5 / 4 * d * (e - p)
H2, V2 = H0.copy(), V0.copy(); update(H2, V2, s_, a_, r_, n_, d_, gamma=0.9, lr_v=0.2, lr_pi=0.5)
assert not np.allclose(V2, V0), "V did not change. Update H and V in place."
assert np.isclose(V2[7], V1[7]), "State 7 has one worker, and its run ended. Its change should be lr_v / W * (r - V[s])."
assert np.isclose(V2[3], V1[3]), "Three workers are in state 3. All three must count (V[s] += ... keeps only one), and all three use the old V."
late, new = H0.copy(), r_ + 0.9 * V1[n_] * (1 - d_) - V1[s_]
for i in range(4): p = np.exp(H0[s_[i]]) / np.exp(H0[s_[i]]).sum(); e = np.zeros(4); e[a_[i]] = 1; late[s_[i]] += 0.5 / 4 * new[i] * (e - p)
assert not np.allclose(H2, late), "Your actor uses advantages from the new V. That can work too, but here compute them once, before V changes."
assert np.allclose(H2, H1), "V is right, H is not. Every worker adds lr_pi / W * advantage * (one-hot of a, minus the probabilities) to its row H[s], and repeats must count here too."
`,after:'One worker takes 2,000 steps and 16 workers take 32,000, so this is not a comparison per step. It is per update, which is what counts when the simulator is cheap. The average over 16 steps is a steadier gradient, so it can stand the 4 times larger step size used here.'},

reparam:{title:'Two gradients through the noise',task:'Write `reparam_grads`. The action is $a=\\mu+\\sigma\\epsilon$ with $\\epsilon$ drawn from a standard normal. Return the gradient estimates of $E[Q(a)]$ for $\\mu$ and for $\\sigma$, both averaged over the given `eps`. You have the slope `dQ(a)`. Use the chain rule: how much does $a$ move when $\\mu$ moves, and when $\\sigma$ moves?',
hint:['First turn the noise into actions. Then ask dQ for the slope at every action.','a moves by 1 when mu moves by 1, and by eps when sigma moves by 1. So the sigma gradient has an extra factor.','a = mu + sigma * eps; return dQ(a).mean(), (dQ(a) * eps).mean()'],
starter:r`import numpy as np
def Q(a):  return 3 * np.exp(-(a - 1.2) ** 2 / 1.6)              # what the critic says about each action
def dQ(a): return -3 * (a - 1.2) / 0.8 * np.exp(-(a - 1.2) ** 2 / 1.6)     # its slope

def reparam_grads(mu, sigma, eps, dQ):
    """Return (gradient for mu, gradient for sigma), averaged over eps."""
    # TODO
    return 0.0, 0.0

def score_grad(mu, sigma, eps, Q):       # the other way, for comparison (mu only)
    a = mu + sigma * eps; q = Q(a)
    return ((a - mu) / sigma ** 2 * (q - q.mean())).sum() / (len(a) - 1)      # n - 1, since q.mean() uses the same samples

rng = np.random.default_rng(0); mu, sigma = 0.0, 0.4
rp = np.array([reparam_grads(mu, sigma, rng.normal(size=12), dQ)[0] for _ in range(2000)])
sf = np.array([score_grad(mu, sigma, rng.normal(size=12), Q) for _ in range(2000)])
print(f"gradient for mu from 12 actions, 2000 tries:  slope {rp.mean():.2f} +- {rp.std():.2f}    scoring {sf.mean():.2f} +- {sf.std():.2f}")

for k in range(300):                     # follow the gradient, with Q fixed
    gm, gs = reparam_grads(mu, sigma, rng.normal(size=12), dQ)
    mu += 0.03 * gm; sigma = max(0.05, sigma + 0.03 * gs)
print(f"after 300 updates: mu = {mu:.2f} (best action 1.20), sigma = {sigma:.2f}")
`,
solution:[['    return 0.0, 0.0','    a = mu + sigma * eps\n    return dQ(a).mean(), (dQ(a) * eps).mean()']],
wrong:[[['(dQ(a) * eps).mean()','dQ(a).mean()']],[['a = mu + sigma * eps','a = mu + eps']],[['dQ(a).mean(), ','dQ(np.array([mu])).mean(), ']]],
check:r`
import numpy as np
g = np.random.default_rng(8); e_ = g.normal(size=50); f = lambda a: np.sin(a) + 0.3 * a ** 2; df = lambda a: np.cos(a) + 0.6 * a
h = 1e-5; m_, s_ = 0.7, 1.3; J = lambda m, s: f(m + s * e_).mean()
wm, ws = (J(m_ + h, s_) - J(m_ - h, s_)) / (2 * h), (J(m_, s_ + h) - J(m_, s_ - h)) / (2 * h); out = reparam_grads(m_, s_, e_, df)
assert np.ndim(out[0]) == 0 and np.ndim(out[1]) == 0, "Return two single numbers, averaged over eps."
assert np.isclose(out[0], wm, atol=1e-4), "The mu gradient is off. It is the average slope at the actions mu + sigma * eps."
assert np.isclose(out[1], ws, atol=1e-4), "The sigma gradient is off. When sigma moves by 1, the action moves by eps, so each slope gets that factor."
`,after:'Both methods agree on the average, and the slope version is several times tighter. Left alone, the policy also turns its own noise down to the floor of 0.05, because a noisy action is never better than the best one. SAC adds a bonus for staying random (entropy) to stop that.'}};
