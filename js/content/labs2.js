// Python exercises for Lecture 2. Each has: task, starter, solution, hint, check.
const r=String.raw;
export const labs={
clone:{wrong:[[['np.linalg.lstsq(X, A','np.linalg.lstsq(X[:3], A[:3]']]],
title:'Clone an expert with plain regression',task:'Write `fit_bc`. Given expert states and actions, find the weights $W$ so that $a \\approx W^\\top \\text{features}(s)$, by least squares. Minimizing squared error is the same as maximizing $\\log \\pi_\\theta(a|s)$ for a Gaussian policy with fixed variance.',
hint:['This is ordinary linear regression. X is known, A is known, and you want the W that makes X @ W closest to A.','NumPy solves this in one call: np.linalg.lstsq. Pass rcond=None.','W = np.linalg.lstsq(X, A, rcond=None)[0]'],
starter:r`import numpy as np
import lab

def features(S):
    """x, z, their squares and cubes, and a constant. Enough to fit a curved path."""
    S = np.atleast_2d(S)
    return np.column_stack([S, S**2, S**3, np.ones(len(S))])

def fit_bc(S, A):
    """S: (N,2) states, A: (N,2) expert actions. Return W with shape (7,2)."""
    X = features(S)
    # TODO: solve for the W that makes X @ W closest to A
    W = np.zeros((7, 2))
    return W

S, A = lab.demos()
W = fit_bc(S, A)
policy = lambda s: (features(s) @ W)[0]

print("average error on the demos:", np.abs(features(S) @ W - A).mean().round(4), " (one step is", lab.SPEED, "long)")
print("distance from path, no pushes:   ", lab.distance(lab.rollout(policy, nudge=0)).mean().round(3))
print("distance from path, small pushes:", round(lab.score(policy), 3), "  expert:", round(lab.score(lab.expert), 3))
lab.show(S, "black")                 # expert
lab.show(lab.rollout(policy), "red") # your cloned policy, with small pushes
`,
solution:[['W = np.zeros((7, 2))','W = np.linalg.lstsq(X, A, rcond=None)[0]']],
check:r`
import numpy as np
r = np.random.default_rng(0); S_ = r.normal(size=(200, 2)); X_ = features(S_)
A_ = X_ @ r.normal(size=(7, 2)) + 0.3 * r.normal(size=(200, 2)); best = np.linalg.lstsq(X_, A_, rcond=None)[0]
got = np.asarray(fit_bc(S_, A_))
assert got.shape == (7, 2), f"W should have shape (7, 2), yours is {got.shape}."
assert np.allclose(got, best, atol=1e-3), "W does not match the least squares answer yet. Did you use all the rows?"
`,after:'Look at the three numbers. Your fit is nearly perfect on the demos, and fine when nothing pushes the arm. Small pushes knock it off the path, and the demos never showed how to get back. That is clip 2.'},
mistakes:{title:'Simulate the tightrope',task:'Write `run_once`: one rollout of length `T`. Each step on the rope has chance `eps` of a mistake. After the first mistake, every step (including that one) costs 1. Return the total cost.',
hint:['Each step has two parts: maybe fall, then count the step if you have fallen.','rng.random() < eps is True with chance eps. Only check it while not fallen.','if not fallen and rng.random() < eps: fallen = True. Then, if fallen: cost += 1.'],
starter:r`import numpy as np

def run_once(eps, T, rng):
    """Return how many mistakes one rollout makes."""
    cost = 0
    fallen = False
    for t in range(T):
        # TODO: maybe fall, then count the step if we have fallen
        pass
    return cost

rng = np.random.default_rng(0)
eps = 0.001
for T in [50, 100, 200, 400]:
    avg = np.mean([run_once(eps, T, rng) for _ in range(4000)])
    print(f"T={T:3d}   if independent: {eps*T:5.2f}   measured: {avg:6.1f}   ratio: {avg/(eps*T):5.1f}")
`,
solution:[['        pass','        if not fallen and rng.random() < eps:\n            fallen = True\n        if fallen:\n            cost += 1']],
check:r`
import numpy as np
r = np.random.default_rng(1)
assert run_once(0.0, 50, r) == 0, "With eps=0 the cost should be 0."
assert run_once(1.0, 50, r) == 50, "With eps=1 every step is a mistake, so the cost should be 50."
m = np.mean([run_once(0.02, 60, r) for _ in range(6000)]); want = sum(1 - 0.98 ** t for t in range(1, 61))
assert abs(m - want) < 1.2, f"For eps=0.02 and T=60 the average should be about {want:.1f}, yours is {m:.1f}."
`,after:'Read the ratio column. Independent errors would keep it at 1. Here it roughly doubles each time T doubles, which is the extra factor of T in O(εT²). Now set eps to 0.01 and the doubling fades, because a run cannot make more than T mistakes.'},
bins:{wrong:[[['bins=n_bins, range','bins=24, range'],['rng.choice(n_bins,','rng.choice(24,']]],
title:'Give the policy more than one mode',task:'Demos go around the mug at −0.75 or +0.75. The mug covers −0.32 to 0.32. Write `sample_bins`: build a histogram of the demo actions, then sample from it.',
hint:['A histogram policy picks a bin with the chance the data gives it, then a random spot inside that bin.','np.histogram(actions, bins=n_bins, range=(-1.2, 1.2)) gives counts and edges. rng.choice(n_bins, size=n, p=...) picks bins.','p is counts / counts.sum(). A sample is edges[i] + (edges[1] - edges[0]) * rng.random(n).'],
starter:r`import numpy as np
rng = np.random.default_rng(0)

side = rng.choice([-0.75, 0.75], size=500)
actions = side + 0.13 * rng.normal(size=500)      # demo actions
hits = lambda a: np.mean(np.abs(a) < 0.32)        # fraction that hit the mug

def sample_gaussian(actions, n, rng):
    return actions.mean() + actions.std() * rng.normal(size=n)

def sample_bins(actions, n_bins, n, rng):
    """Fit a histogram on [-1.2, 1.2] and draw n samples from it."""
    # TODO: replace this with a real histogram policy
    return np.zeros(n)

print("MSE policy (always the mean): action", actions.mean().round(2), " hits", hits(np.full(1000, actions.mean())))
print("Gaussian samples hit:", hits(sample_gaussian(actions, 1000, rng)))
for b in [2, 5, 12, 24]:
    print(f"{b:2d} bins hit:", hits(sample_bins(actions, b, 1000, rng)))
`,
solution:[['    # TODO: replace this with a real histogram policy\n    return np.zeros(n)','    counts, edges = np.histogram(actions, bins=n_bins, range=(-1.2, 1.2))\n    i = rng.choice(n_bins, size=n, p=counts / counts.sum())\n    width = edges[1] - edges[0]\n    return edges[i] + width * rng.random(n)']],
check:r`
import numpy as np
r = np.random.default_rng(2); x = np.asarray(sample_bins(actions, 24, 4000, r))
assert x.shape == (4000,), f"Return n samples in a flat array. Yours has shape {x.shape}."
assert np.mean(np.abs(x) < 0.32) < 0.05, "Too many samples hit the mug."
assert (x > 0.4).mean() > 0.35 and (x < -0.4).mean() > 0.35, "Both routes should show up about half the time."
h2 = np.mean(np.abs(np.asarray(sample_bins(actions, 2, 4000, r))) < 0.32)
assert 0.2 < h2 < 0.35, f"With only 2 bins, about 27% of samples should still hit the mug. Yours: {h2:.0%}. Does your histogram use n_bins?"
assert len(np.unique(x.round(3))) > 100, "Samples should spread out inside each bin, not sit on the bin edge."
`,after:'With 2 or 5 bins, some bins overlap the mug, so samples still hit it. With enough bins both routes come out cleanly. Now picture doing this for 7 joints at once, and you see why the lecture predicts one dimension at a time.'},
relabel:{title:'Turn play data into goal-reaching data',task:'Write `relabel`. For one trajectory, return every tuple (state, goal, action) where the goal is a state that came later in the same trajectory.',
hint:['Any state that comes later in the same run was reached, so it is a goal for every step before it.','Use two loops: t over the actions, and h over the states after t.','for h in range(t + 1, len(states)): data.append((states[t], states[h], actions[t]))'],
starter:r`import numpy as np
import lab
rng = np.random.default_rng(3)

def play(T=50):
    """A person moving the arm around with no goal in mind."""
    ang, s, S, A = rng.uniform(0, 6.28), rng.uniform([-1.8, -1.1], [1.8, 1.1]), [], []
    for _ in range(T):
        S.append(s); ang += 0.2 * rng.normal()
        a = 0.09 * np.array([np.cos(ang), np.sin(ang)])
        if np.any(np.abs(s + a) > [1.9, 1.2]): ang += 1.9; a = np.zeros(2)
        A.append(a); s = s + a
    return np.array(S + [s]), np.array(A)

def relabel(states, actions):
    """states: (T+1,2), actions: (T,2). Return a list of (state, goal, action)."""
    data = []
    # TODO: every later state is a valid goal for every earlier step
    return data

data = [d for _ in range(60) for d in relabel(*play())]
print("training examples:", len(data), "from 60 trajectories")
if data:
    S, G, A = (np.array(x) for x in zip(*data))
    goal, s, path = np.array([1.2, 0.8]), np.array([-1.5, -0.6]), []
    for _ in range(80):
        path.append(s)
        if np.linalg.norm(s - goal) < 0.12: break
        d = ((S - s) ** 2).sum(1) + ((G - goal) ** 2).sum(1)
        a = A[np.argsort(d)[:15]].mean(0)
        s = s + 0.09 * a / (np.linalg.norm(a) + 1e-9)
    print("ended", np.linalg.norm(s - goal).round(2), "from the goal")
    lab.show(path, "red"); lab.show([goal - [.1, 0], goal + [.1, 0]], "yellow"); lab.show([goal - [0, .1], goal + [0, .1]], "yellow")
`,
solution:[['    # TODO: every later state is a valid goal for every earlier step\n','    for t in range(len(actions)):\n        for h in range(t + 1, len(states)):\n            data.append((states[t], states[h], actions[t]))\n']],
check:r`
import numpy as np
S_ = np.arange(8).reshape(4, 2).astype(float); A_ = np.diff(S_, axis=0) * 10
D = relabel(S_, A_)
assert len(D) == 6, f"4 states and 3 actions should give 6 examples, you made {len(D)}."
want = {(t, h) for t in range(3) for h in range(t + 1, 4)}
got = {(int(s[0] // 2), int(g[0] // 2)) for s, g, a in D}
assert got == want, "Each goal must come after its state in the trajectory."
assert all(np.allclose(a, 20) for _, _, a in D), "The action should be the one taken at the earlier state."
`,after:'60 trajectories became about 76,000 examples and nobody labeled anything. The same relabeling trick comes back in the RL lectures as hindsight experience replay.'},
dagger:{wrong:[[['lab.rollout(policy, seed=i)','lab.rollout(lab.expert, seed=i)']],[['        policy = lab.fit(S, A)\n    return','    policy = lab.fit(S, A)\n    return']],[['lab.rollout(policy, seed=i)','np.random.default_rng(i).uniform(-1.4, 1.4, (100, 2))']],[['lab.expert(visited)','np.array([policy(s) for s in visited])']]],
title:'Write DAgger',task:'Fill in the loop from the slide. You have `lab.fit(S, A)`, which trains a policy, `lab.rollout(policy, seed=i)`, which returns visited states, and `lab.expert(states)`, which returns the right actions.',
hint:['Which states does the new data come from, and who picks the actions for them?','Three helpers do the work: lab.rollout for the states, lab.expert for the labels, lab.fit to train. Stack arrays with np.vstack.','visited = lab.rollout(policy, seed=i). labels = lab.expert(visited). Then stack both onto S and A, and fit again.'],
starter:r`import numpy as np
import lab

def dagger(S, A, rounds):
    """Start from demos (S, A). Return the final policy and the final dataset."""
    policy = lab.fit(S, A)                  # 1. train on human data
    for i in range(rounds):
        # TODO
        # 2. run the policy to get visited states   (use seed=i)
        # 3. ask the expert to label those states
        # 4. add them to S and A, then train again
        pass
    return policy, S, A

S0, A0 = lab.demos()
cloned = lab.fit(S0, A0)
print("behavioral cloning:", round(lab.score(cloned), 3))
for n in [1, 3, 5, 10]:
    policy, S, A = dagger(S0, A0, n)
    print(f"DAgger, {n:2d} rounds: {lab.score(policy):.3f}   ({len(S)} labels)")

lab.show(S0, "black")                      # glue path
lab.show(lab.rollout(cloned, seed=5), "grey")  # cloned policy
lab.show(lab.rollout(policy, seed=5), "red")   # your DAgger policy
`,
solution:[['        pass\n','        visited = lab.rollout(policy, seed=i)\n        labels = lab.expert(visited)\n        S = np.vstack([S, visited])\n        A = np.vstack([A, labels])\n        policy = lab.fit(S, A)\n']],
check:r`
import numpy as np, lab
S_, A_ = lab.demos(); n0 = len(S_); keep = S_.copy(); probe = np.array([[-1.0, 0.2], [0.0, 0.6], [0.5, -0.4], [1.2, -0.2]])
runs = []; real = lab.rollout
def spy(policy, *a, **k):
    out = real(policy, *a, **k); runs.append((np.array([policy(s) for s in probe]), out)); return out
lab.rollout = spy
try: p, S1, A1 = dagger(S_, A_, 5)
finally: lab.rollout = real
assert len(S1) > n0, "The dataset did not grow. Step 4 should add the new states and labels."
assert len(S1) == len(A1), "S and A need the same number of rows."
assert np.allclose(S1[:n0], keep), "Keep the old data. DAgger aggregates, it does not replace."
assert np.allclose(A1[n0:], lab.expert(S1[n0:]), atol=1e-6), "New labels must come from the expert, not from the policy."
assert runs, "Step 2 should call lab.rollout(policy, seed=i) to get the visited states."
assert not any(np.allclose(q, lab.expert(probe)) for q, _ in runs), "Step 2 runs your learned policy. You ran the expert, so you only got states the expert visits."
seen = np.vstack([o for _, o in runs])
assert all(np.abs(seen - s).sum(1).min() < 1e-9 for s in S1[n0:]), "The new states should be the ones your policy visited."
assert not np.allclose(runs[0][0], runs[-1][0]), "Every round ran the same policy. Retrain inside the loop, so the next round visits new states."
assert lab.score(p) < 0.6 * lab.score(lab.fit(*lab.demos())), "The final policy is not much better than cloning. Did you retrain after adding data?"
`,after:'Try this next: change `lab.expert(visited)` to `policy(s)` for each visited state. The data still grows, but nothing improves. The expert label is what matters, not the volume.'},
flow:{title:'Sample from a flow matching policy',task:'The training half is done: `fit_velocity` learns $v(x,\\tau)$ from straight lines between noise and demo actions. Write `sample`: start at noise, then take `n_steps` Euler steps from $\\tau=0$ to $1$.',
hint:['You have a point and a velocity. Move a little in that direction, look up the new velocity, repeat.','Each step has size 1/n_steps. At step i the time is tau = i / n_steps.','for i in range(n_steps): x = x + v(x, i / n_steps) / n_steps'],
starter:r`import numpy as np
rng = np.random.default_rng(0)
demo = lambda n: rng.choice([-0.75, 0.75], size=n) + 0.13 * rng.normal(size=n)

def fit_velocity(n=60000, nt=40, nx=81):
    """Flow matching. Predict demo - noise from (a_tau, tau). A lookup table stands in for the network."""
    good, noise, tau = demo(n), rng.normal(size=n), rng.random(n)
    a_tau = tau * good + (1 - tau) * noise         # a point on the straight line
    target = good - noise                          # the slope of that line
    ti = np.minimum((tau * nt).astype(int), nt - 1)
    xi = np.clip(((a_tau + 3) / 6 * nx).astype(int), 0, nx - 1)
    total, count = np.zeros((nt, nx)), np.zeros((nt, nx))
    np.add.at(total, (ti, xi), target); np.add.at(count, (ti, xi), 1)
    table = total / np.maximum(count, 1)           # squared error is minimized by the average
    return lambda x, t: table[min(int(t * nt), nt - 1), np.clip(((x + 3) / 6 * nx).astype(int), 0, nx - 1)]

def sample(v, n, n_steps, rng):
    """Draw n actions."""
    x = rng.normal(size=n)      # tau = 0: pure noise
    # TODO: n_steps Euler steps of size 1/n_steps
    return x

v = fit_velocity()
for k in [1, 2, 4, 10, 40]:
    a = sample(v, 4000, k, rng)
    print(f"{k:2d} steps: hits the mug {np.mean(np.abs(a) < 0.32):4.0%}   average |action| {np.abs(a).mean():.2f}")
`,
solution:[['    # TODO: n_steps Euler steps of size 1/n_steps\n','    for i in range(n_steps):\n        x = x + v(x, i / n_steps) / n_steps\n']],
check:r`
import numpy as np
r = np.random.default_rng(4)
seen = []
x = sample(lambda x, t: (seen.append(t), np.full_like(x, 2.0))[1], 5000, 10, r)
assert len(seen) == 10, f"n_steps=10 should call v 10 times, you called it {len(seen)} times."
assert abs(seen[0]) < 1e-9 and abs(seen[-1] - 0.9) < 1e-9, "tau should go 0, 0.1, ..., 0.9."
assert abs(x.mean() - 2) < 0.1, "With a constant velocity of 2, samples should move by 2 in total. Check the step size."
a = sample(v, 4000, 40, r)
assert np.mean(np.abs(a) < 0.32) < 0.06, "With 40 steps, almost no samples should hit the mug."
`,after:'One step hits the mug nearly every time, for the reason you saw in the demo: the first step points at the average action. Homework 1 from 2026 has you build this with a real network for Push-T.'}};
