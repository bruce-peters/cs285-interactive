// Python exercises for Lecture 23. Each has: task, starter, solution, hint, check, wrong.
const r=String.raw;
export const labs={
paired:{title:'Is the new method really better?',task:'You trained two methods on the <b>same</b> seeds: seed 3 gives both the same start positions and the same part. Finish `paired`. Return the average difference and a 95% interval for it, by the bootstrap: draw seeds again with replacement, many times, and see how much the average moves.',
hint:['Both methods share the luck of a seed. What is left if you subtract them seed by seed?','Resample the differences, not the two lists. rng.integers(n, size=(n_boot, n)) gives n_boot rows of seed numbers, with repeats.','d = b - a; idx = rng.integers(len(d), size=(n_boot, len(d))); m = d[idx].mean(1); then return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5).'],
starter:r`import numpy as np

def paired(a, b, rng, n_boot=4000):
    """a, b: success rates of two methods, one per seed, same seeds in the same order.
    Returns: mean of b - a, and the low and high end of a 95% interval."""
    # TODO
    return b.mean() - a.mean(), -1.0, 1.0

def experiment(n, gain, rng):
    """Some seeds are easy and some are hard, for both methods.
    The new one adds a little."""
    hard = 0.16 * rng.normal(size=n)
    old = np.clip(0.60 + hard + 0.04 * rng.normal(size=n), 0, 1)
    new = np.clip(0.60 + gain + hard + 0.04 * rng.normal(size=n), 0, 1)
    return old, new

g = np.random.default_rng(3)
old, new = experiment(10, 0.06, g)
print("seed   old    new    difference")
for i in range(10):
    print(f"{i:3d}   {old[i]:.2f}   {new[i]:.2f}   {new[i] - old[i]:+.2f}")
print(f"\nold {old.mean():.2f} +- {old.std(ddof=1):.2f}   new {new.mean():.2f} +- {new.std(ddof=1):.2f}   (these two overlap)")
print("difference {:+.3f}, 95% interval {:+.3f} to {:+.3f}".format(*paired(old, new, g)))

print("\nHow often does the interval stay above 0? (200 repeated experiments)")
print("seeds    real gain 0.06    real gain 0.00")
for n in [3, 5, 10, 20]:
    hit = [np.mean([paired(*experiment(n, gain, g), g, 400)[1] > 0 for _ in range(200)]) for gain in [0.06, 0.0]]
    print(f"{n:4d} {100 * hit[0]:13.0f}% {100 * hit[1]:16.0f}%")
`,
solution:[['    # TODO\n    return b.mean() - a.mean(), -1.0, 1.0','    d = b - a\n    idx = rng.integers(len(d), size=(n_boot, len(d)))\n    m = d[idx].mean(1)\n    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)']],
check:r`
import numpy as np
g = np.random.default_rng
a = g(0).random(12)
m, lo, hi = paired(a, a + 0.1, g(1))
assert abs(m - 0.1) < 1e-9, f"b is exactly 0.1 better on every seed, so the mean difference is +0.1. You got {m:+.3f}. It is b minus a."
assert abs(lo - 0.1) < 1e-6 and abs(hi - 0.1) < 1e-6, f"Every seed shows exactly +0.1, so there is no doubt left: the interval should be 0.100 to 0.100. You got {lo:.3f} to {hi:.3f}. Resample the differences, so that each seed is compared with itself."
d = np.array([0.02, 0.0, 0.03, -0.01, 0.01, 0.02, 0.04, 0.0, 0.01, 0.03, 0.30, 0.45]); b = a + d  # two seeds gain a lot
m, lo, hi = paired(a, b, g(3), 20000)
ref = d[g(4).integers(12, size=(40000, 12))].mean(1); wl, wh = np.percentile(ref, [2.5, 97.5]); s = d.std() / np.sqrt(12)
assert lo <= hi, f"The low end comes first. You returned {lo:.3f} to {hi:.3f}."
assert hi - lo > 1e-6, "The interval has no width. Draw the seeds with replacement. Without replacement you get the same 12 seeds every time."
assert (hi - lo) < 1.3 * (wh - wl), f"The interval is too wide: {lo:.3f} to {hi:.3f} instead of {wl:.3f} to {wh:.3f}. Take one average per row of 12 drawn seeds, then the middle 95% of those averages."
assert abs(lo - wl) < 0.12 * s and abs(hi - wh) < 0.12 * s, f"The interval should be close to {wl:.3f} to {wh:.3f}. You got {lo:.3f} to {hi:.3f}. Sort the resampled averages and cut off 2.5% on each side: np.percentile with 2.5 and 97.5."
`,
wrong:[[['m = d[idx].mean(1)','m = b[idx].mean(1) - a[rng.integers(len(a), size=(n_boot, len(a)))].mean(1)']],[['m = d[idx].mean(1)','m = d[idx].ravel()']],[['idx = rng.integers(len(d), size=(n_boot, len(d)))','idx = np.array([rng.permutation(len(d)) for _ in range(n_boot)])']],[['np.percentile(m, 2.5), np.percentile(m, 97.5)','np.percentile(m, 5), np.percentile(m, 95)']],[['np.percentile(m, 2.5), np.percentile(m, 97.5)','d.mean() - 1.96 * d.std() / len(d) ** 0.5, d.mean() + 1.96 * d.std() / len(d) ** 0.5']]],
after:'The two "mean ± spread" numbers overlap, and still the new method is better on nearly every seed. Comparing seed by seed takes the shared luck out. The last table is a warning too: look at the column without any gain. A 95% interval should lie above 0 by luck in 2 or 3 of 100 experiments. With 3 or 5 seeds it happens about 10 times. The bootstrap is too sure of itself with few seeds. When runs are this noisy, use at least ten.'},

shaping:{title:'A bonus that cannot be farmed',task:'A reward only at the goal is slow to learn from. A bonus for getting closer helps, but it can be farmed. Finish `shaped`: add $\\gamma\\,\\Phi(s\')-\\Phi(s)$ to the reward. The function `phi` is given: a rough guess of the reward still to come, 0 at the start and 10 at the goal. When the episode ends, count $\\Phi(s\')$ as 0. Ng, Harada and Russell showed in 1999 that this form never changes which policy is best.',
hint:['Φ is a number for a state: closer to the goal is higher. The bonus is the change in Φ over one move.','You need phi(s, goal) and phi(s2, goal). The discount belongs to the next state only. The done flag switches the next state off.','return reward + gamma * phi(s2, goal) * (1 - done) - phi(s, goal).'],
starter:r`import numpy as np

# the part slides on a rail with 25 positions. The goal is on the right
N, GOAL, GAMMA = 25, 24, 0.99

def phi(s, goal):
    """Rough guess of the reward still to come: 0 at the start, 10 at the goal."""
    return 10 * (1 - abs(s - goal) / 24)

def shaped(reward, s, s2, done, goal, gamma):
    """One move from s to s2. done is 1.0 if the episode ended there.
    Returns the reward to learn from."""
    # TODO: add gamma * phi(next) - phi(now), with phi(end of episode) = 0
    return reward

def naive(reward, s, s2, done, goal, gamma):
    # +2 for every move that gets closer
    return reward + 2.0 * (abs(s2 - goal) < abs(s - goal))

def plain(reward, s, s2, done, goal, gamma):
    return reward

def learn(bonus, tries=150, seed=0):
    """Q-learning, two actions (left, right), start at 0.
    Returns: tries until 5 good ones in a row, final behaviour."""
    g, Q, row, solved = np.random.default_rng(seed), np.zeros((N, 2)), 0, None
    for k in range(tries):
        s = 0
        for t in range(60):
            explore = g.random() < 0.2 or Q[s, 0] == Q[s, 1]
            a = g.integers(2) if explore else int(Q[s, 1] > Q[s, 0])
            s2 = min(max(s + (1 if a else -1), 0), N - 1)
            done = float(s2 == GOAL)
            y = bonus(10.0 * done, s, s2, done, GOAL, GAMMA)
            Q[s, a] += 0.5 * (y + GAMMA * (1 - done) * Q[s2].max() - Q[s, a])
            s = s2
            if done:
                break
        row = row + 1 if done else 0
        if row == 5 and solved is None:
            solved = k + 1
    s = 0
    for t in range(60):
        s = min(max(s + (1 if Q[s, 1] > Q[s, 0] else -1), 0), N - 1)
        if s == GOAL:
            return solved, f"reaches the goal in {t + 1} moves"
    return solved, "never reaches the goal"

for name, bonus in [("goal only", plain), ("+2 for closer", naive), ("your bonus", shaped)]:
    n, end = learn(bonus)
    print(f"{name:14s}", f"good for 5 tries in a row at try {n}." if n else "never good for 5 tries in a row.", "Final policy", end)
`,
solution:[['    # TODO: add gamma * phi(next) - phi(now), with phi(end of episode) = 0\n    return reward','    return reward + gamma * phi(s2, goal) * (1 - done) - phi(s, goal)']],
check:r`
import numpy as np
assert abs(phi(6, 24) - 2.5) < 1e-9 and abs(phi(12, 24) - 5) < 1e-9, "Leave phi as it was for this check: phi(6, 24) should be 2.5 and phi(12, 24) should be 5."
v = shaped(0.0, 6, 12, 0.0, 24, 0.9)
assert abs(v) > 1e-9, "The bonus is missing. The reward for a move that gets closer should change."
assert abs(v - 2.0) < 1e-9, f"From position 6 to 12, phi goes from 2.5 to 5. With gamma 0.9 the bonus is 0.9 * 5 - 2.5 = 2.0. You got {v:.2f}. Is gamma on the next state only?"
v = shaped(5.0, 18, 24, 1.0, 24, 0.9)
assert abs(v - (5 - 7.5)) < 1e-9, f"With reward 5, phi(s) = 7.5 and done = 1, phi of the next state counts as 0: 5 + 0 - 7.5 = -2.5. You got {v:.2f}. Keep the true reward in the sum too."
# around any loop the discounted bonuses must cancel up to the start and end
path = [2, 3, 2, 3, 4, 3, 2]; g_ = 0.9
tot = sum(g_ ** i * shaped(0.0, path[i], path[i + 1], 0.0, 24, g_) for i in range(6))
assert abs(tot - (g_ ** 6 - 1) * 10 * 2 / 24) < 1e-9, "Walking back and forth should earn only what the start and the end are worth. Yours can be farmed."
`,
wrong:[[['gamma * phi(s2, goal)','phi(s2, goal)']],[['gamma * phi(s2, goal) * (1 - done)','gamma * phi(s2, goal)']],[['gamma * phi(s2, goal) * (1 - done) - phi(s, goal)','gamma * max(phi(s2, goal) - phi(s, goal), 0)']],[['gamma * phi(s2, goal) * (1 - done) - phi(s, goal)','gamma * (phi(s2, goal) * (1 - done) - phi(s, goal))']],[['reward + gamma','gamma']]],
after:'Goal only: with 25 positions, random moves rarely get to the end, so there is almost nothing to learn from. The naive bonus teaches it to step back and forth. Your bonus works from the first tries and ends on the shortest way. One warning: the promise is about the best policy. It says nothing about how fast you find it. Try it: let `phi` return `-abs(s - goal)` and set GAMMA to 0.95. The best policy is the same, but this learner never finds it. Now Φ is negative, so a move that goes nowhere also pays: $(1-\\gamma)\\cdot 24=1.2$ at the start. The first move it tries looks better than the one it has not tried, which still counts as 0, so it repeats the first one. Φ works best when it is close to the true value of a state.'},

robust:{title:'One push for many tables',task:'The simulator does not know the friction of your table, so train on many. A puck pushed at speed $v$ stops after $v^2/(2\\mu g)$. Finish `best_speed`: try every speed on every friction, and return the speed that lands within `tol` of the target most often.',
hint:['Make a table: one row per speed, one column per friction. NumPy broadcasting does it without loops.','dist = speeds[:, None] ** 2 / (2 * mus * G) has shape (speeds, frictions). A hit is abs(dist - target) <= tol.','rate = (abs(dist - target) <= tol).mean(1); return speeds[rate.argmax()].'],
starter:r`import numpy as np

# the real table has friction 0.32, but the simulator says 0.25
G, TARGET, TOL, REAL = 9.81, 0.5, 0.03, 0.32

def best_speed(speeds, mus, target, tol):
    """speeds: (S,) candidates in m/s. mus: (M,) frictions drawn for training.
    Returns one speed."""
    # TODO
    return speeds[0]

def hits(v, mus):
    """v may be one speed, or one speed per friction."""
    return np.mean(np.abs(v ** 2 / (2 * mus * G) - TARGET) <= TOL)

g = np.random.default_rng(0)
speeds = np.linspace(0.5, 3.0, 501)
real = REAL + 0.02 * g.normal(size=2000)  # a little different at every push
print("friction in training    speed    hits in simulation    hits on the real table")
for w in [0.0, 0.03, 0.06, 0.10, 0.20]:
    mus = 0.25 + w * g.uniform(-1, 1, size=2000)
    v = best_speed(speeds, mus, TARGET, TOL)
    print(f"   0.25 +- {w:.2f}         {v:.2f} {100 * hits(v, mus):17.0f}% {100 * hits(v, real):21.0f}%")

measured = real[:5].mean()  # five test pushes on the real table
v = best_speed(speeds, measured + 0.02 * g.normal(size=2000), TARGET, TOL)
print(f"\nmeasured {measured:.3f}, then trained around it: speed {v:.2f}, {100 * hits(v, real):.0f}% on the real table")
`,
solution:[['    # TODO\n    return speeds[0]','    dist = speeds[:, None] ** 2 / (2 * mus * G)\n    rate = (np.abs(dist - target) <= tol).mean(1)\n    return speeds[rate.argmax()]']],
check:r`
import numpy as np
g = np.random.default_rng(5)
sp = np.linspace(0.5, 3.0, 251)
v = best_speed(sp, np.full(50, 0.2), 0.5, 0.02)
assert np.ndim(v) == 0 and v in sp, "Return one of the given speeds, not its position in the list."
assert abs(v ** 2 / (2 * 0.2 * 9.81) - 0.5) <= 0.02, f"With friction 0.2 everywhere, a push at {v:.2f} m/s stops after {v ** 2 / (2 * 0.2 * 9.81):.2f} m. The target is 0.50."
mus = np.concatenate([np.full(60, 0.2), np.full(40, 0.6)])  # two kinds of table
v = best_speed(sp, mus, 0.5, 0.03)
hit = lambda x, m: np.mean(np.abs(x ** 2 / (2 * m * 9.81) - 0.5) <= 0.03)
assert hit(v, mus) > 0.55, f"Of these tables, 60 have friction 0.2 and 40 have 0.6. One speed can hit 60 of 100. Yours hits {100 * hit(v, mus):.0f}. Do not aim at the average friction or the average distance: count the hits."
mus = 0.3 + 0.08 * g.uniform(-1, 1, size=400)
best = max(hit(x, mus) for x in sp)
assert hit(best_speed(sp, mus, 0.5, 0.03), mus) > best - 1e-9, f"A better speed exists for friction 0.22 to 0.38: it hits {100 * best:.0f}% of the time."
`,
wrong:[[['return speeds[rate.argmax()]','return speeds[np.abs(speeds ** 2 / (2 * mus.mean() * G) - target).argmin()]']],[['return speeds[rate.argmax()]','return rate.argmax()']],[['rate = (np.abs(dist - target) <= tol).mean(1)','rate = -np.abs(dist.mean(1) - target)']]],
after:'More variation lowers the score in simulation from 100% to 13%. On the real table the result is a matter of luck: at ± 0.10 the compromise speed happens to fit, at ± 0.20 it is far too fast. One push for all tables does not exist here. Two things help: a policy that sees something from which it can work out the friction (the demo does that), or five real pushes to correct the simulator. The second one is the cheapest if you have the robot.'},
};
