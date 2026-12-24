// Python exercises for Lecture 13 (exploration). Our own small problems, NumPy only.
const r=String.raw;
export const labs={
regret:{title:'Epsilon-greedy and its regret',task:'A gripper can grasp a part in four ways. Each way works with a fixed chance the robot does not know. Write `run`: try grasps $T$ times with epsilon-greedy and return the regret, $T\\cdot\\max_a\\theta_a-\\sum_t r_t$.',
hint:['Each try has three parts: choose a grasp, draw a 0 or 1, and update the two counters for that grasp.','With chance eps take rng.integers(K). Otherwise take the grasp with the best average, wins / tries. Use np.maximum(tries, 1) so an untried grasp has average 0.','a = rng.integers(K) if rng.random() < eps else np.argmax(wins / np.maximum(tries, 1)); r = float(rng.random() < rates[a])'],
starter:r`import numpy as np

def run(rates, T, eps, rng):
    """rates: true success chance of each grasp. Return the regret after T tries."""
    K = len(rates)
    wins, tries = np.zeros(K), np.zeros(K)
    total = 0.0
    for t in range(T):
        # TODO: pick a, draw its reward r (1 or 0), update wins, tries, total
        pass
    return T * max(rates) - total

rates = [0.45, 0.80, 0.65, 0.30]
print("average regret over 40 runs")
print("  eps    T=100   T=1000")
for eps in (0.0, 0.05, 0.1, 0.3):
    rng = np.random.default_rng(0)
    R = [np.mean([run(rates, T, eps, rng) for _ in range(40)]) for T in (100, 1000)]
    print(f"  {eps:4.2f}  {R[0]:6.1f}  {R[1]:7.1f}")
`,
solution:[[`        # TODO: pick a, draw its reward r (1 or 0), update wins, tries, total
        pass`,`        if rng.random() < eps:
            a = rng.integers(K)
        else:
            a = np.argmax(wins / np.maximum(tries, 1))
        r = float(rng.random() < rates[a])
        wins[a] += r
        tries[a] += 1
        total += r`]],
check:r`_g = np.random.default_rng(5)
_a = np.mean([run([0.9, 0.5, 0.1], 200, 1.0, _g) for _ in range(60)])
assert np.isfinite(_a), "run should return one number."
assert _a < 170, "With rates 0.9, 0.5, 0.1 the regret after 200 random tries came out near the maximum. Is total growing? Add the reward of every try to it."
assert abs(_a - 80) < 6, f"With eps = 1 every try is random, so regret per try is 0.9 - 0.5 = 0.4 and 200 tries give about 80. You got {_a:.0f}. Check the random pick and the reward draw."
_d = {round(float(run([0.5], 1, 0.0, _g)), 6) for _ in range(40)}
assert _d == {0.5, -0.5}, "Each try pays 1 or 0, drawn with chance rates[a]. Do not add the rate itself: the robot never sees it."
_o = np.mean([run([0.0, 0.0, 1.0], 1, 0.0, _g) for _ in range(40)])
assert _o > 0.2, "Your very first try always hits the best grasp. The robot does not know the true rates. Choose with wins and tries only."
_b = np.mean([run([0.2, 0.9, 0.5], 400, 0.1, _g) for _ in range(100)])
assert _b < 70, f"With eps = 0.1 and 400 tries the average regret should be roughly 35. You got {_b:.0f}. The greedy pick should use the average wins / tries, not the number of wins, and it should happen when rng.random() is NOT below eps."
assert _b > 17.5, f"Average regret {_b:.0f} is too low for eps = 0.1. Random picks alone cost about 0.1 * 0.37 * 400 = 15, and early mistakes add to that. Random picks must go on until the last try."
_c = np.mean([run([0.2, 0.9, 0.5], 400, 0.5, _g) for _ in range(40)])
assert _c > _b + 25, "More random picks should cost more over 400 tries. Is eps used?"`,
wrong:[[['np.argmax(wins / np.maximum(tries, 1))','np.argmax(wins)']],[['rng.random() < eps','rng.random() > eps']],[['        tries[a] += 1\n','']],[['np.argmax(wins / np.maximum(tries, 1))','np.argmax(rates)']],[['rng.random() < eps','t < eps * T']],[['r = float(rng.random() < rates[a])','r = rates[a]']]],
after:'With eps = 0 the robot sticks with the first grasp that ever works, so its regret keeps growing at a steady rate. With eps = 0.3 it finds the best grasp quickly but goes on paying for random picks. Every fixed eps above 0 has regret that grows in a straight line in the end. The next clip has rules whose regret bends.'},

bandit:{title:'UCB and Thompson sampling',task:'Write `pick`, one step of two rules. UCB takes $\\arg\\max_a \\hat\\mu_a+\\sqrt{2\\ln t/N(a)}$ and tries every grasp once first. Thompson draws $\\theta_a\\sim\\text{Beta}(1+\\text{wins}_a,\\,1+\\text{fails}_a)$ and takes the highest draw.',
hint:['UCB is a formula on arrays. Thompson is one random draw per grasp, then argmax.','For UCB, first check if any grasp has tries == 0 and return it. For Thompson, rng.beta takes arrays, so one call draws a value for every grasp.','UCB: np.argmax(wins / tries + np.sqrt(2 * np.log(t) / tries)). Thompson: np.argmax(rng.beta(1 + wins, 1 + tries - wins))'],
starter:r`import numpy as np

def pick(rule, wins, tries, t, rng):
    """Choose the next grasp. wins, tries: one entry per grasp. t: tries so far."""
    if rule == "ucb":
        # TODO: an untried grasp first, otherwise average + bonus
        return 0
    if rule == "thompson":
        # TODO: one draw per grasp from its Beta belief, take the highest
        return 0

rates = np.array([0.45, 0.65, 0.80, 0.35, 0.60])

def regret(rule, T, rng):
    wins, tries = np.zeros(5), np.zeros(5)
    for t in range(T):
        a = pick(rule, wins, tries, t, rng)
        wins[a] += rng.random() < rates[a]
        tries[a] += 1
    return tries @ (rates.max() - rates), tries

for rule in ("ucb", "thompson"):
    rng = np.random.default_rng(1)
    runs = [regret(rule, 1000, rng) for _ in range(12)]
    reg = np.mean([r for r, _ in runs])
    per = np.mean([n for _, n in runs], 0).round().astype(int)
    print(f"{rule:9s} regret after 1000 tries: {reg:5.1f}   tries per grasp: {per}")
`,
solution:[[`        # TODO: an untried grasp first, otherwise average + bonus
        return 0`,`        if (tries == 0).any():
            return int(np.argmin(tries))
        return int(np.argmax(wins / tries + np.sqrt(2 * np.log(t) / tries)))`],[`        # TODO: one draw per grasp from its Beta belief, take the highest
        return 0`,`        return int(np.argmax(rng.beta(1 + wins, 1 + tries - wins)))`]],
check:r`_g = np.random.default_rng(3)
_w, _n = np.array([2., 0., 1.]), np.array([3., 0., 2.])
assert pick("ucb", _w, _n, 5, _g) == 1, "UCB must try a grasp that has 0 tries before it uses the formula."
_miss = 0
for _ in range(300):
    _n = _g.integers(1, 40, 4).astype(float); _w = np.floor(_g.random(4) * (_n + 1)); _t = int(_n.sum())
    _s = _w / _n + np.sqrt(2 * np.log(_t) / _n)
    _miss += pick("ucb", _w, _n, _t, _g) != _s.argmax()
assert _miss == 0, f"UCB picked a different grasp than average + sqrt(2 ln t / N) in {_miss} of 300 test cases. Check the 2, the logarithm, and that you divide by that grasp's own tries."
def _share(w, n):
    return np.bincount([pick("thompson", np.array(w, float), np.array(n, float), 50, _g) for _ in range(3000)], minlength=len(w)) / 3000
_p = _share([8, 1], [10, 2])
assert 0.05 < _p[1] < 0.95, "Thompson gave the same grasp every time. It has to draw a random value from each belief, not use the average."
_r = np.random.default_rng(9); _q = (_r.beta(2, 2, 60000) > _r.beta(9, 3, 60000)).mean()
assert abs(_p[1] - _q) < 0.035, f"With 8 of 10 and 1 of 2 wins, Thompson should pick the second grasp {_q:.0%} of the time. You got {_p[1]:.0%}. The belief is Beta(1 + wins, 1 + fails), with fails = tries - wins."
_p = _share([0, 0, 0], [0, 0, 0])
assert abs(_p - 1 / 3).max() < 0.05, "Before any try, all grasps should be equally likely under Thompson sampling."`,
wrong:[[['2 * np.log(t) / tries','2 * np.log(t) / t']],[['np.sqrt(2 * np.log(t) / tries)','np.sqrt(np.log(t) / tries)']],[['rng.beta(1 + wins, 1 + tries - wins)','(1 + wins) / (2 + tries)']],[['1 + tries - wins','1 + tries']]],
after:'Both rules put most tries on the third grasp, the best one. Thompson has much less regret here. The bonus in UCB comes from a proof that covers every bandit with rewards between 0 and 1. On an easy one it explores more than it needs to. Remember this when you copy a bonus from theory into a robot: the form is useful, the weight must be tuned.'},

pseudo:{title:'Pseudo-counts from a density model',task:'The gripper position along a rail is split into 60 cells. `density` is a model that shares each visit with nearby cells. Write `pseudo_count`: get $p$ before and $p\'$ after one more visit to $s$, solve for $\\hat n$, and return $\\hat N(s)=\\hat n\\,p$.',
hint:['You need the model at the same cell s twice: once with the old data and once with s added to the data.','np.append(data, s) gives the data after one more visit. Then the total is (1 - p2) / (p2 - p).','p = density(data, s); p2 = density(np.append(data, s), s); return (1 - p2) / (p2 - p) * p'],
starter:r`import numpy as np

CELLS = np.arange(60)

def density(data, s, width=1.0):
    """Probability of cell s, after fitting the model to the cells in data."""
    data = np.asarray(data, float)
    if width == 0:
        return np.mean(data == s)                 # a plain table: N(s) / n
    K = np.exp(-0.5 * ((CELLS[:, None] - data[None]) / width) ** 2)
    return (K / K.sum(0)).mean(1)[int(s)]   # each visit adds up to 1

def pseudo_count(data, s, width=1.0):
    """How often the model thinks cell s was visited."""
    # TODO: p before, p2 after adding s, then n_hat, then n_hat * p
    return 0.0

data = np.array([14, 15, 15, 17, 18, 20, 20, 22, 24, 45])
print("cell   real count   pseudo-count   bonus 1/sqrt(N+0.01)")
for s in (15, 16, 20, 30, 45, 46, 55):
    N = pseudo_count(data, s)
    print(f"{s:4d} {np.sum(data == s):9d} {N:14.2f} {1 / np.sqrt(N + 0.01):14.2f}")
`,
solution:[[`    # TODO: p before, p2 after adding s, then n_hat, then n_hat * p
    return 0.0`,`    p = density(data, s, width)
    p2 = density(np.append(data, s), s, width)
    n_hat = (1 - p2) / (p2 - p)
    return n_hat * p`]],
check:r`_d = np.array([5, 5, 5, 9, 9, 30, 31, 32, 33, 34])
_v = pseudo_count(_d, 5, 0)
assert abs(_v - 10) > 1e-6, "You returned n_hat, the total number of visits (10 here). The count of this one state is n_hat times p."
assert abs(_v - 3) < 1e-9, f"With width 0 the model is a plain table, so the pseudo-count of cell 5 must be its real count, 3. You got {_v:.3f}. Check n_hat = (1 - p2) / (p2 - p), and N = n_hat * p with p from before the visit."
assert abs(pseudo_count(_d, 40, 0)) < 1e-12, "A cell the table has never seen should have pseudo-count 0."
assert abs(pseudo_count(_d, 9, 0) - 2) < 1e-9, "Cell 9 was visited twice, so with width 0 its pseudo-count must be 2."
_p = density(_d, 31, 1.5); _q = density(np.append(_d, 31), 31, 1.5)
assert abs(pseudo_count(_d, 31, 1.5) - _p * (1 - _q) / (_q - _p)) < 1e-9, "Wrong value for width 1.5. Pass width on to density, and add s to the data before you compute p2."
assert len(_d) == 10, "Do not change the data that was passed in."`,
wrong:[[['return n_hat * p','return n_hat']],[['return n_hat * p','return n_hat * p2']],[['(1 - p2) / (p2 - p)','(1 - p2) / (p2 - p) * p']],[['(1 - p2)','(1 - p)']]],
after:'Cell 16 was never visited, yet its pseudo-count is well above 0, because the gripper has been at 14, 15, 17 and 18. Cells 30 and 55 stay near 0 and get a large bonus. Pseudo-counts are the opinion of the model: cell 15 was visited twice, and the model says 3.6. The wrong version that returns $\\hat n\\,p^2$ is what you get if you copy the formula for $\\hat n$ from the slide and then multiply by $p$ again.'},

hash:{title:'Count with a hash code',task:'Turn a state into a short code and count codes. Write `hash_bonus`: the code is the sign of each entry of $As$ (1 if above 0, else 0). Add 1 to its count, then return $\\beta/\\sqrt{N(\\phi(s))}$.',
hint:['A @ s gives k numbers. Only their signs matter.','A NumPy array cannot be a dictionary key. Turn the bits into a tuple first.','code = tuple((A @ s > 0).astype(int)); counts[code] += 1; return beta / np.sqrt(counts[code])'],
starter:r`import numpy as np
from collections import defaultdict

def hash_bonus(A, counts, s, beta=1.0):
    """A: random (k, D) matrix, counts: dict code -> visits, s: D numbers."""
    # TODO: code of s, add one visit, return the bonus
    return 0.0

rng = np.random.default_rng(0)
D = 8                                        # numbers that describe one state
home, away = rng.normal(size=D), rng.normal(size=D)
print("  k    bonus near home    bonus at a new place    different codes seen")
for k in (1, 4, 16, 64):
    A, counts = rng.normal(size=(k, D)), defaultdict(int)
    wobble = 0.15 * rng.normal(size=(200, D))
    near = [hash_bonus(A, counts, home + w) for w in wobble]
    new = hash_bonus(A, counts, away)
    print(f"{k:3d} {np.mean(near[-50:]):14.2f} {new:20.2f} {len(counts):22d}")
`,
solution:[[`    # TODO: code of s, add one visit, return the bonus
    return 0.0`,`    code = tuple((A @ s > 0).astype(int))
    counts[code] += 1
    return beta / np.sqrt(counts[code])`]],
check:r`_g = np.random.default_rng(4)
_A = _g.normal(size=(6, 5)); _c = defaultdict(int); _s = _g.normal(size=5)
_b = [hash_bonus(_A, _c, _s, 2.0) for _ in range(4)]
assert abs(_b[0] - 2.0) < 1e-9, f"The first visit has count 1, so the bonus should be beta = 2. You got {_b[0]:.3f}. Add the visit before you compute the bonus."
assert abs(_b[3] - 1.0) < 1e-9, f"After 4 visits to the same state the bonus should be 2 / sqrt(4) = 1. You got {_b[3]:.3f}."
assert abs(hash_bonus(_A, _c, _s * 1.0001, 2.0) - 2 / np.sqrt(5)) < 1e-9, "A state that is almost the same should land on the same code. Count codes, not raw states."
assert sum(_c.values()) == 5 and len(_c) == 1, "counts should hold one entry with 5 visits now. Update the dictionary that was passed in."
_A2 = np.array([[1.0, 0.0], [1.0, -1.0]]); _c = defaultdict(int)
hash_bonus(_A2, _c, np.array([1.0, 0.5]), 2.0); _z = hash_bonus(_A2, _c, np.array([1.0, 2.0]), 2.0)
assert len(_c) == 2, "These two states lie on different sides of one of the random directions, so they need different codes. Take the signs of A @ s, not of s."
assert abs(_z - 2.0) < 1e-9, f"A code that was never seen before should give the full bonus, 2. You got {_z:.3f}. Divide by the count of this code, not by the number of all visits."
_c = defaultdict(int); [hash_bonus(_A, _c, _g.normal(size=5)) for _ in range(500)]
assert 8 < len(_c) <= 2 ** 6, f"500 random states gave {len(_c)} codes. Six bits can make at most 64, and random states should use many of them. Use one bit per row of A, and keep their order."`,
wrong:[[['tuple((A @ s > 0).astype(int))','tuple(s)']],[['beta / np.sqrt(counts[code])','beta / counts[code]']],[['tuple((A @ s > 0).astype(int))','int((A @ s > 0).sum())']],[['    counts[code] += 1\n    return beta / np.sqrt(counts[code])','    b = beta / np.sqrt(max(counts[code], 1))\n    counts[code] += 1\n    return b']],[['np.sqrt(counts[code])','np.sqrt(sum(counts.values()))']],[['(A @ s > 0)','(s > 0)']]],
after:'With 1 bit there are only two codes, so a new place easily shares one with home and gets hardly any bonus. With 64 bits nearly every small wobble near home is a new code, so the bonus there stays high. The useful range is in between, and you find it by trying. In the paper the rows of $A$ can also act on features of an image, for example from an autoencoder. Raw pixels work less well there on the hardest games.'},

boot:{title:'One random Q-function per episode',task:'The gripper starts at the left. Each step goes one row forward, and right or not. Only going right every time pays. Write `episode` for bootstrapped Q-learning: draw one head, follow it greedily for the <b>whole</b> episode, and give each transition to each head with chance 1/2.',
hint:['One line before the loop decides which head acts. Inside the loop that head never changes.','For every step: a = argmax of the chosen head at (row, col). Then loop over all heads and append the transition to a head\'s buffer when rng.random() < 0.5.','k = rng.integers(len(Q)) before the loop, a = int(np.argmax(Q[k][row, col])) inside it'],
starter:r`import numpy as np
import lab

N = 10                                        # rows and columns

def step(row, col, a):
    """a = 1 goes right, a = 0 stays. Returns new column, reward, done."""
    col = min(col + a, N - 1)
    done = row == N - 2
    return col, float(done and col == N - 1), done

def episode(Q, buffers, rng):
    """Q: list of heads, each (N, N, 2). Returns columns and final reward."""
    col, cols, r = 0, [0], 0.0
    # TODO: draw one head for this episode
    for row in range(N - 1):
        a = int(rng.integers(2))   # TODO: use the best action of that head
        new, r, done = step(row, col, a)
        # TODO: chance 1/2 per head: append (row, col, a, r, new, done)
        col = new
        cols.append(col)
    return cols, r

def head(rng):
    """A random but smooth starting Q-function, so that it has habits."""
    g = np.linspace(-1, 1, N)
    w = rng.normal(size=(2, 12, 4))
    row, col = np.meshgrid(g, g, indexing="ij")
    def f(v):
        h = 1.2 * (row[..., None] * v[:, 0] + col[..., None] * v[:, 1]) + v[:, 2]
        return (np.tanh(h) * v[:, 3]).sum(-1) / 3.5
    return np.stack([f(v) for v in w], -1)

def train(Q, buffers, rng):
    for q, B in zip(Q, buffers):
        for i in rng.integers(len(B), size=5 * N) if B else []:
            row, col, a, r, new, done = B[i]
            target = r if done else r + q[row + 1, new].max()
            q[row, col, a] += 0.5 * (target - q[row, col, a])

rng = np.random.default_rng(10)
Q = [head(rng) for _ in range(10)]; buffers = [[] for _ in Q]
wins = []
for e in range(60):
    cols, r = episode(Q, buffers, rng)
    train(Q, buffers, rng)
    wins.append(r)
    if e < 6: print("episode", e + 1, "columns", cols)
first = wins.index(1.0) + 1 if 1.0 in wins else "none in 60"
print("first episode with the prize:", first)
print("prizes in 60 episodes:", int(sum(wins)))
print("a coin flip at every step needs about", 2 ** (N - 1), "episodes")
lab.show(np.stack([np.array(cols) * .36 - 1.6, np.arange(N) * .24 - 1.1], 1), "red")
`,
solution:[['    # TODO: draw one head for this episode\n','    k = rng.integers(len(Q))\n'],['        a = int(rng.integers(2))   # TODO: use the best action of that head','        a = int(np.argmax(Q[k][row, col]))'],['        # TODO: chance 1/2 per head: append (row, col, a, r, new, done)','        for B in buffers:\n            if rng.random() < 0.5:\n                B.append((row, col, a, r, new, done))']],
check:r`_g = np.random.default_rng(11)
_R, _L = np.zeros((N, N, 2)), np.zeros((N, N, 2)); _R[..., 1] = 1; _L[1::2, :, 0] = 1; _L[::2, :, 1] = 1
_paths = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]]
_B = [[], []]; _who = []; _part = 0
for _ in range(60):
    _n = [len(b) for b in _B]
    _c, _r = episode([_R, _L], _B, _g); _c = [int(x) for x in _c]
    assert _c in _paths, f"One test head always goes right. The other goes right on even rows only. This path fits neither: {_c}. Draw the head once, before the loop, then take the argmax of Q[k][row, col] at every step."
    _who.append(_paths.index(_c)); _part += sum(0 < len(b) - m < N - 1 for b, m in zip(_B, _n))
    assert _r == float(_c[-1] == N - 1), "Return the reward of the last step together with the columns."
assert 12 < sum(_who) < 48, "Both heads should get their turn. Draw the head at random for each episode."
assert _B[0] and _B[1], "Some head got no data at all. Every head can learn from every episode, no matter which head was driving."
_m = [len(b) / (60 * (N - 1)) for b in _B]
assert all(abs(x - 0.5) < 0.1 for x in _m), f"Each head should keep about half of all steps. Yours kept {_m[0]:.0%} and {_m[1]:.0%}. Use a separate coin flip for each head."
assert _B[0] != _B[1], "Both heads have the same data. Flip a separate coin for each head, or they will all learn the same thing."
assert _part > 60, "Each head keeps all steps of an episode or none. Flip the coin again at every step."
assert all(len(x) == 6 for b in _B for x in b), "Store (row, col, a, r, new, done)."
for _x in _B[0] + _B[1]:
    assert (_x[4], _x[3], _x[5]) == step(*_x[:3]), f"This stored step does not fit the grid: {tuple(_x)}. Store (row, col, a, r, new, done), with col from before the move."`,
wrong:[[["        a = int(np.argmax(Q[k][row, col]))","        a = int(np.argmax(Q[rng.integers(len(Q))][row, col]))"]],[['            if rng.random() < 0.5:\n                B.append((row, col, a, r, new, done))','            B.append((row, col, a, r, new, done))']],[['        for B in buffers:\n            if rng.random() < 0.5:\n                B.append((row, col, a, r, new, done))','        if rng.random() < 0.5:\n            for B in buffers:\n                B.append((row, col, a, r, new, done))']],[['    k = rng.integers(len(Q))\n','    k = 0\n']],[['np.argmax(Q[k]','np.argmin(Q[k]']],[['B.append((row, col,','B.append((row, new,']]],
after:'Look at the printed columns: a head that likes "right" keeps going right. A coin flip at every step would need about 512 episodes on average. Not every run is this lucky. With seed 3 no head finds the prize in 60 episodes. That happened for 5 of 24 seeds with 10 heads, and for 1 of 24 with 30 heads. The grid is also a friendly case, because one simple habit solves it.'},

gain:{title:'Information gain of one reading',task:'The robot holds a Gaussian belief $\\mathcal N(\\mu,v)$ about a meter\'s average. A reading $y$ has noise with standard deviation $\\sigma$. Write `learn`: return the new mean, the new variance, and the information gain $D_{\\mathrm{KL}}(\\text{new}\\,\\|\\,\\text{old})$.',
hint:['Precisions (1 / variance) add up. The new mean is a weighted average of the old mean and y.','v2 = 1 / (1 / v + 1 / sigma**2) and mu2 = v2 * (mu / v + y / sigma**2). Then use the KL between two Gaussians, with the new belief first.','gain = 0.5 * (v2 / v + (mu2 - mu)**2 / v - 1 + np.log(v / v2))'],
starter:r`import numpy as np

def learn(mu, v, y, sigma):
    """Belief N(mu, v), reading y. Return new mean, new variance, KL(new || old)."""
    # TODO
    return mu, v, 0.0

rng = np.random.default_rng(0)
print("average bonus at press 1, 5 and 20")
for name, true, sigma in (("steady", 0.8, 0.3), ("noisy", 0.0, 1.5)):
    E, G = np.zeros(20), np.zeros(20)
    for run in range(200):
        mu, v = 0.0, 1.0
        for k in range(20):
            y = true + sigma * rng.normal()
            E[k] += (y - mu) ** 2 / 200          # bonus 1: squared model error
            mu, v, g = learn(mu, v, y, sigma)
            G[k] += g / 200                             # bonus 2: information gain
    i = [0, 4, 19]
    print(f"{name:7s} model error {E[i].round(2)}   information gain {G[i].round(3)}")
`,
solution:[[`    # TODO
    return mu, v, 0.0`,`    v2 = 1 / (1 / v + 1 / sigma ** 2)
    mu2 = v2 * (mu / v + y / sigma ** 2)
    gain = 0.5 * (v2 / v + (mu2 - mu) ** 2 / v - 1 + np.log(v / v2))
    return mu2, v2, gain`]],
check:r`_m, _v, _k = learn(0.0, 1.0, 2.0, 1.0)
assert abs(_v - 0.5) < 1e-9, f"Belief variance 1 and noise variance 1 give a new variance of 0.5. You got {_v:.3f}. Add precisions: 1/v + 1/sigma^2."
assert abs(_m - 1.0) < 1e-9, f"Old mean 0 and reading 2 with equal trust give a new mean of 1. You got {_m:.3f}."
_m, _v, _k = learn(0.5, 0.8, -1.0, 2.0)
assert abs(_v - 1 / 1.5) < 1e-9 and abs(_m - (0.5 / 0.8 - 0.25) / 1.5) < 1e-9, "Wrong update when sigma is not 1. sigma is a standard deviation, so square it."
_x = np.linspace(-14, 14, 56001); _n = lambda m, v: np.exp(-(_x - m) ** 2 / 2 / v) / np.sqrt(2 * np.pi * v)
_a, _b = _n(_m, _v), _n(0.5, 0.8)
_t = np.sum(_a * (-(_x - _m) ** 2 / 2 / _v - 0.5 * np.log(_v) + (_x - 0.5) ** 2 / 2 / 0.8 + 0.5 * np.log(0.8))) * (_x[1] - _x[0])
_f = np.sum(_b * (-(_x - 0.5) ** 2 / 2 / 0.8 - 0.5 * np.log(0.8) + (_x - _m) ** 2 / 2 / _v + 0.5 * np.log(_v))) * (_x[1] - _x[0])
assert abs(_k - _f) > 1e-3, "You computed KL(old || new). The new belief comes first: divide by the old variance v."
assert abs(_k - _t) < 1e-4, f"The information gain should be {_t:.4f} for this reading. You got {_k:.4f}. Check the log term and the factor 0.5."
assert abs(learn(0.0, 1e-6, 3.0, 1.0)[2]) < 1e-3, "When the belief is already narrow, even a surprising reading should give almost no information."`,
wrong:[[['gain = 0.5 * (v2 / v + (mu2 - mu) ** 2 / v - 1 + np.log(v / v2))','gain = 0.5 * (v / v2 + (mu2 - mu) ** 2 / v2 - 1 + np.log(v2 / v))']],[['1 / sigma ** 2)','1 / sigma)'],['y / sigma ** 2','y / sigma']],[['np.log(v / v2)','np.log(v2 / v)']],[['gain = 0.5 * (v2 / v + (mu2 - mu) ** 2 / v - 1 + np.log(v / v2))','gain = (y - mu) ** 2']]],
after:'For the steady meter both bonuses fade, so either one works. For the noisy meter the model error stays above 2 at press 20, while the information gain is near 0. A robot that chases model error would keep pressing the noisy button. VIME uses the same KL for the weights of a neural network, with one mean and one variance per weight.'},

qbonus:{title:'Q-learning with a count bonus',task:'A rail has 25 cells. Each step at the left end pays 0.1, each step at the right end pays 1. The robot starts near the left. Write `learn_step`, one Q-learning update on $r^+=r+\\beta/\\sqrt{N(s\')}$, where $s\'$ is the cell just reached. Count the visit first.',
hint:['Three lines: count, build the new reward, do the normal Q-learning update with it.','N[s2] += 1 comes first, so a brand new cell has count 1 and a bonus of beta.','Q[s, a] += lr * (r + beta / np.sqrt(N[s2]) + gamma * Q[s2].max() - Q[s, a])'],
starter:r`import numpy as np

def learn_step(Q, N, s, a, r, s2, beta, lr=0.5, gamma=0.95):
    """Change Q and N in place."""
    # TODO: count the visit to s2, add the bonus to r, update Q[s, a]

def explore(beta, seed, L=25, steps=2000):
    rng = np.random.default_rng(seed)
    N = np.zeros(L)
    Q = np.full((L, 2), beta / (1 - 0.95))   # untried moves look great
    s, right = 3, 0
    for t in range(steps):
        tie = Q[s, 0] == Q[s, 1]
        a = int(Q[s, 1] > Q[s, 0])
        if tie or rng.random() < 0.1:
            a = int(rng.integers(2))
        s2 = min(max(s + 2 * a - 1, 0), L - 1)   # a = 1 goes right, a = 0 goes left
        r = 0.1 if s2 == 0 else 1.0 if s2 == L - 1 else 0.0
        learn_step(Q, N, s, a, r, s2, beta)
        right += t >= steps - 500 and s2 == L - 1
        s = s2
    return (N > 0).sum(), right

print("average of 8 runs")
print(" beta   cells visited (of 25)   big prizes in the last 500 steps")
for beta in (0, 0.03, 0.3, 1, 3, 10):
    c, w = np.mean([explore(beta, seed) for seed in range(8)], 0)
    print(f"{beta:5g} {c:14.1f} {w:26.0f}")
`,
solution:[[`    # TODO: count the visit to s2, add the bonus to r, update Q[s, a]
`,`    N[s2] += 1
    r_plus = r + beta / np.sqrt(N[s2])
    Q[s, a] += lr * (r_plus + gamma * Q[s2].max() - Q[s, a])
`]],
check:r`_Q = np.zeros((4, 2)); _N = np.zeros(4); _Q[2] = [0.3, 0.7]
_old = _Q.copy(); learn_step(_Q, _N, 1, 1, 0.2, 2, 0.5, 0.5, 0.9)
assert _N[2] == 1 and _N.sum() == 1, "Add exactly one visit, to the cell the robot just reached (s2)."
assert abs(_Q[1, 1] - 0.5 * (0.2 + 0.5 + 0.63)) < 1e-9, f"First visit: target = 0.2 + 0.5 / sqrt(1) + 0.9 * 0.7 = 1.33, half of it is 0.665. You got {_Q[1, 1]:.3f}."
_N[2] = 8; _Q[1, 1] = 0; learn_step(_Q, _N, 1, 1, 0.2, 2, 0.5, 0.5, 0.9)
assert abs(_Q[1, 1] - 0.5 * (0.2 + 0.5 / 3 + 0.63)) < 1e-9, f"On the 9th visit the bonus should be 0.5 / sqrt(9). You got Q = {_Q[1, 1]:.4f} instead of {0.5 * (0.2 + 0.5 / 3 + 0.63):.4f}."
_Q[1, 1] = _old[1, 1]; assert np.allclose(_Q, _old), "Only Q[s, a] should change."`,
wrong:[[['beta / np.sqrt(N[s2])','beta / N[s2]']],[['r_plus = r + beta','r_plus = beta']],[['    N[s2] += 1\n','    N[s] += 1\n'],['np.sqrt(N[s2])','np.sqrt(N[s])']]],
after:'With no bonus most runs settle on the 0.1 prize next to the start. With $\\beta=0.3$ all 8 runs find the big prize and stay there. From $\\beta=3$ on the bonus is larger than the real reward, so the robot keeps touring the rail. Now start with Q = np.zeros((L, 2)) and run it again. A tried move then carries a bonus and an untried one carries none, so the robot prefers what it already knows, and the bonus stops working.'}};
