// Python exercises for Lecture 14 (exploration without rewards). Our own small problems, NumPy only.
const r=String.raw;
export const labs={
info:{title:'Mutual information and empowerment',task:'Write `mutual_info`: from a table of joint probabilities $p(a,s\')$, return $\\mathcal I(s\';a)=\\sum p(a,s\')\\log_2\\frac{p(a,s\')}{p(a)\\,p(s\')}$ in bits. The code then prints how much control a gripper has in each cell of a small table.',
hint:['You need the two marginals first. Sum the table over states to get p(a), and over moves to get p(s\').','With keepdims=True the two sums keep a shape that multiplies to a full table: pa * ps. Entries of the joint table that are 0 add nothing, so leave them out before you take the log.','m = joint > 0; np.sum(joint[m] * np.log2(joint[m] / (pa * ps)[m]))'],
starter:r`import numpy as np

def mutual_info(joint):
    """joint[a, s]: chance of move a and end cell s. Return bits."""
    # TODO: marginals pa and ps, then the sum over entries above 0
    return 0.0

W, H = 7, 5
MOVES = [(2, 0), (-2, 0), (0, 2), (0, -2), (0, 0)]    # two cells, or stay
BUMPS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

def go(x, z, dx, dz):
    return min(W - 1, max(0, x + dx)), min(H - 1, max(0, z + dz))

def joint_at(x, z, bumps):
    """Every move is equally likely. Then come a few random one-cell bumps."""
    J = np.zeros((5, H, W))
    for a, (dx, dz) in enumerate(MOVES):
        d = {go(x, z, dx, dz): 1 / 5}
        for _ in range(bumps):
            e = {}
            for (i, j), p in d.items():
                for bx, bz in BUMPS:
                    c = go(i, j, bx, bz)
                    e[c] = e.get(c, 0) + p / 4
            d = e
        for (i, j), p in d.items():
            J[a, j, i] = p
    return J.reshape(5, -1)

for bumps in (0, 3):
    print(f"control in bits, {bumps} bumps after each move")
    for z in range(H):
        print("  " + " ".join(f"{mutual_info(joint_at(x, z, bumps)):5.2f}" for x in range(W)))
`,
solution:[[`    # TODO: marginals pa and ps, then the sum over entries above 0
    return 0.0`,`    pa = joint.sum(axis=1, keepdims=True)
    ps = joint.sum(axis=0, keepdims=True)
    m = joint > 0
    return np.sum(joint[m] * np.log2(joint[m] / (pa * ps)[m]))`]],
check:r`_v = lambda J: float(mutual_info(np.array(J, float)))
_i = _v([[.5, 0, 0], [0, .25, .25]])
assert np.isfinite(_i), "The result is not a number. Entries that are 0 give log(0). Leave them out of the sum."
assert abs(_i - np.log(2)) > .01, "You get the answer in nats. Use np.log2 to get bits."
assert abs(_i - 1) < 1e-9, f"Two moves that never end in the same cell can be told apart: that is 1 bit. You got {_i:.3f}. Each log is weighted by joint, and it divides by pa * ps."
_g = np.random.default_rng(3)
_p, _q = _g.dirichlet(np.ones(4)), _g.dirichlet(np.ones(6))
assert abs(_v(np.outer(_p, _q))) < 1e-9, "When the move does not change where the gripper ends, the mutual information must be 0. Divide by both marginals."
for _ in range(20):
    _J = _g.dirichlet(np.ones(20) * .3).reshape(4, 5)
    _h = lambda p: -np.sum(p[p > 0] * np.log2(p[p > 0]))
    _t = _h(_J.sum(0)) + _h(_J.sum(1)) - _h(_J.ravel())
    assert abs(_v(_J) - _t) < 1e-9, f"On a random table the answer should be {_t:.3f} bits, you got {_v(_J):.3f}. pa sums each row, ps sums each column."`,
wrong:[[['np.log2(','np.log(']],[['m = joint > 0','m = joint > -1']],[['(pa * ps)[m]','(0 * pa + ps)[m]']],[['joint[m] * np.log2','np.log2']]],
after:'Without bumps the middle of the table gives 2.32 bits, which is five moves you can tell apart, and the corners give 1.37. With three bumps every number drops, and the corners stay the worst place. Learning the largest possible value of this number, over how often each move is picked, is one definition of empowerment.'},

skew:{title:'Refit the goal model with a skew',task:'Write `refit`, step 4 of the loop in this clip. Give each reached state the weight $w=p(x)^{\\alpha}$, where $p$ is the plain fit. Then return the weighted share of each cell. The code runs the full loop on a rail with 60 positions.',
hint:['There is one weight per sample, not one per cell. Look up the density of each sample first.','p[ends] is the density at every sample. Raise it to alpha. np.bincount takes a weights argument that adds up weights instead of counting.','w = p[ends] ** alpha; q = np.bincount(ends, weights=w, minlength=cells); return q / q.sum()'],
starter:r`import numpy as np

def refit(ends, alpha, cells):
    """ends: the cell of every state reached so far.
    Return the new goal model."""
    p = np.bincount(ends, minlength=cells) / len(ends)     # plain fit
    # TODO: weight each sample by p(x) ** alpha, then share per cell
    return p

def entropy(p):
    return -np.sum(p[p > 0] * np.log2(p[p > 0]))

CELLS = 60
print("entropy of the goals in bits. Largest possible:", round(np.log2(CELLS), 2))
print("alpha   round 1   round 10   round 40   cells reached")
for alpha in (0.0, -0.5, -1.0):
    rng = np.random.default_rng(0)
    ends = rng.integers(0, 4, 40).astype(int)              # it starts at the left end
    out = []
    for k in range(40):
        q = refit(ends, alpha, CELLS)
        goals = np.searchsorted(np.cumsum(q), rng.random(40))   # draw 40 goals from q
        miss = np.rint(rng.normal(0, 2, 40)).astype(int)   # it never hits a goal exactly
        ends = np.concatenate([ends, np.clip(goals + miss, 0, CELLS - 1)])
        out.append(entropy(refit(ends, alpha, CELLS)))
    print(f"{alpha:5.1f}   {out[0]:7.2f}   {out[9]:8.2f}   {out[39]:8.2f}   {len(set(ends)):8d}")
`,
solution:[[`    # TODO: weight each sample by p(x) ** alpha, then share per cell
    return p`,`    w = p[ends] ** alpha
    q = np.bincount(ends, weights=w, minlength=cells)
    return q / q.sum()`]],
check:r`_e = np.array([0] * 16 + [1] * 4 + [3] * 1)
_r = np.asarray(refit(_e, -1.0, 5), float)
assert _r.shape == (5,), f"Return one number per cell, here 5 of them. Your result has shape {_r.shape}."
assert np.all(np.isfinite(_r)), "Cells that were never reached give 0 ** -1, which is infinite. Weight the samples, p[ends] ** alpha, not the cells."
assert abs(_r.sum() - 1) < 1e-9, f"The goal model must add up to 1. Yours adds up to {_r.sum():.3f}."
assert np.allclose(_r, [1/3, 1/3, 0, 1/3, 0]), f"With alpha = -1 every cell that was reached should get the same share, here 1/3. You got {np.round(_r, 3)}. Rare states need a larger weight."
_h = refit(_e, -.5, 5)
assert np.allclose(_h, np.array([4, 2, 0, 1, 0]) / 7), f"With alpha = -0.5 and counts 16, 4, 1 the shares should be 4/7, 2/7, 1/7. You got {np.round(_h, 3)}."
_z = refit(_e, 0.0, 5)
assert np.allclose(_z, np.array([16, 4, 0, 1, 0]) / 21), "With alpha = 0 nothing is skewed, so you should get the plain fit back."`,
wrong:[[['p[ends] ** alpha','p[ends] ** -alpha']],[['return q / q.sum()','return q / len(ends)']],[['    q = np.bincount(ends, weights=w, minlength=cells)\n    return q / q.sum()','    return w / w.sum()']],[['    w = p[ends] ** alpha\n    q = np.bincount(ends, weights=w, minlength=cells)','    q = p ** alpha']],[['p[ends] ** alpha','p[ends] ** (alpha - 1)']],[['    q = np.bincount(ends, weights=w, minlength=cells)','    q = np.zeros(cells)\n    q[ends] += w']]],
after:'Without a skew the goals hardly leave the left end. With alpha = -1 they cover the whole rail. The loop never sees where the rail ends or how long it is. Note what alpha = -1 does here: every reached cell gets the same share, however often it was visited.'},

smm:{title:'State marginal matching',task:'Write the loop of this clip. Each round: reward $\\tilde r(s)=\\log p^\\star(s)-\\log p_\\pi(s)$, plan the best path for it, then fit the density to <b>all</b> states so far. Return the average of all policies. `lab14.best` does the planning on a table with three rooms.',
hint:['mix is a running average of the visit shares d. The density for the next round comes from mix, not from d.','Running average: mix = mix + (d - mix) / k. Keep the density above 0 by mixing in a little of the uniform one, as the first line of the function already does for you.','reward = np.log(target) - np.log(density); mix += (d - mix) / k; density = 0.98 * mix + 0.02 / n'],
starter:r`import numpy as np
import lab14

def smm(target, rounds, rng):
    """target: wanted share of time in each cell.
    Return the average over all policies."""
    n = len(target)
    density = np.full(n, 1 / n)             # the model starts knowing nothing
    mix = np.zeros(n)
    for k in range(1, rounds + 1):
        reward = np.zeros(n)                # TODO
        d = lab14.best(reward, rng)         # visit shares of the new policy
        # TODO: update mix, the average of all d so far
        # TODO: fit density to all states so far, and keep it above 0
    return mix

n = lab14.ROOMS.n
right = np.array([x > 7 for x, z in lab14.ROOMS.cells])
uniform = np.full(n, 1 / n)
parts = np.where(right, 3.0, 1.0)
parts /= parts.sum()                        # the right room counts three times
for name, target in (("uniform", uniform), ("right room x3", parts)):
    print(name)
    for rounds in (1, 10, 50, 150):
        m = smm(target, rounds, np.random.default_rng(0))
        kl = lab14.kl(m, target) if m.sum() else float("nan")
        print(f"  {rounds:4d} policies   KL {kl:5.2f} bits   right room {m[right].sum():5.1%} (wanted {target[right].sum():.1%})")
`,
solution:[['reward = np.zeros(n)                # TODO','reward = np.log(target) - np.log(density)'],[`        # TODO: update mix, the average of all d so far
        # TODO: fit density to all states so far, and keep it above 0`,`        mix += (d - mix) / k
        density = 0.98 * mix + 0.02 / n`]],
check:r`_n = lab14.ROOMS.n
_old, _seen = lab14.best, []
def _spy(reward, rng):
    d = _old(reward, rng)
    _seen.append((np.array(reward, float), d.copy()))
    return d
lab14.best = _spy
_u = np.full(_n, 1 / _n)
_g = np.random.default_rng(8)
_w = _g.dirichlet(np.ones(_n) * 2)
_m = np.asarray(smm(_w, 40, np.random.default_rng(1)), float)
lab14.best = _old
assert abs(_m.sum() - 1) < 1e-6, f"The result is a share of time per cell, so it must add up to 1. Yours adds up to {_m.sum():.2f}. Is mix updated every round?"
assert len(_seen) == 40, f"Call lab14.best once per round. With 40 rounds it was called {len(_seen)} times."
_r = _seen[0][0]
assert np.ptp(_r - np.log(_w)) < 1e-6, "In round 1 the density is the same everywhere, so the reward should be log(target) plus a constant."
_a = np.mean([d for _, d in _seen], axis=0)
assert np.allclose(_m, _a, atol=1e-9), "Return the average over all policies, not the visits of the last one. mix += (d - mix) / k keeps it."
_past = np.mean([d for _, d in _seen[:30]], axis=0)
_x, _y = _seen[30][0] - np.log(_w), -np.log(_past + 1e-3)
_c = np.corrcoef(_x, _y)[0, 1]
assert _c > .9, "In later rounds the reward should be low where ANY earlier policy spent time. Fit the density to mix, which holds all states so far, and subtract its log."
_k = lab14.kl(smm(_u, 60, np.random.default_rng(2)), _u)
assert _k < .4, f"After 60 rounds the KL to a uniform target should be well below 0.4 bits. You got {_k:.2f}. How strongly do you smooth the density? 2% is enough."`,
wrong:[[['density = 0.98 * mix','density = 0.98 * d']],[['np.log(target) - np.log(density)','np.log(density) - np.log(target)']],[['np.log(target) - np.log(density)','-np.log(density)']],[['mix += (d - mix) / k','mix = d']],[['mix += (d - mix) / k','mix = 0.5 * mix + 0.5 * d if k > 1 else d']]],
after:'One policy is a single path, so its KL is large. The average of many comes close to any target you like. Change `density` to use `d` and run it again: the KL gets stuck near 1 bit however many rounds you add. On a robot you keep all policies and pick one at random before each run.'},

diayn:{title:'The DIAYN reward',task:'Write `diayn_reward`. From counts of which skill was in which cell, estimate $q(z|s)$ and return $r(s,z)=\\log q(z|s)-\\log p(z)$ for every skill and cell, with all skills equally likely. The code trains six skills on it.',
hint:['q(z|s) asks: given this cell, which skill was it? So the numbers must add up to 1 over the skills, for each cell.','counts has one row per skill. Divide each column by its sum. The prior p(z) is 1 / K for every skill.','q = c / c.sum(axis=0); return np.log(q) - np.log(1 / K)'],
starter:r`import numpy as np
import lab14

def diayn_reward(counts):
    """counts[z, s]: how often skill z was in cell s.
    Return r[z, s] in nats."""
    K = len(counts)
    c = counts + 0.1                       # so that no chance is exactly 0
    # TODO: q(z|s) from c, then log q(z|s) - log p(z)
    return np.zeros(c.shape)

K, rng = 6, np.random.default_rng(1)
counts = lab14.skills(np.zeros((K, lab14.OPEN.n)), rng)    # untrained skills wander
print("round   mean reward (bits)   right guesses")
for k in range(13):
    r = diayn_reward(counts)
    fresh = lab14.skills(r, rng) if k else counts          # train on r, then run
    share = fresh / fresh.sum()
    bits = np.sum(share * r) / np.log(2)
    right = np.sum(share * (np.arange(K)[:, None] == r.argmax(axis=0)))
    if k % 2 == 0:
        print(f"{k:5d}   {bits:18.2f}   {right:13.0%}")
    counts = 0.6 * counts + fresh
print("which skill owns each cell (. = nobody goes there)")
r = diayn_reward(counts)
lab14.OPEN.draw(lambda i: str(r[:, i].argmax() + 1) if counts[:, i].sum() > 2 else ".")
`,
solution:[[`    # TODO: q(z|s) from c, then log q(z|s) - log p(z)
    return np.zeros(c.shape)`,`    q = c / c.sum(axis=0)
    return np.log(q) - np.log(1 / K)`]],
check:r`_c = np.array([[9.9, 0.0, 4.9], [0.0, 0.0, 14.9]])
_r = np.asarray(diayn_reward(_c), float)
assert _r.shape == (2, 3), f"Return one reward per skill and cell, shape (2, 3) here. Yours has shape {_r.shape}."
assert abs(_r[0, 1]) < 1e-9 and abs(_r[1, 1]) < 1e-9, "In a cell nobody visited the discriminator can only guess, so q equals p(z) and the reward must be 0. Do you subtract log p(z)?"
_t = np.log((_c + .1) / (_c + .1).sum(axis=0) * 2)
assert abs(_r[0, 0] - _t[0, 0]) < 1e-6, f"Only skill 1 was in the first cell. Its reward there should be {_t[0, 0]:.3f}, you got {_r[0, 0]:.3f}. Normalise over skills (axis 0), and take natural logs."
assert np.allclose(_r, _t), f"For skill 1 in the last cell q(z|s) = 5 / 20 = 0.25 and p(z) = 0.5, so the reward is {np.log(.5):.3f}. You got {_r[0, 2]:.3f}."
_g = np.random.default_rng(4)
_c = _g.integers(0, 30, (5, 12))
_r = np.asarray(diayn_reward(_c), float)
assert np.allclose(np.exp(_r).sum(axis=0), 5), "For each cell, q(z|s) must add up to 1 over the skills."`,
wrong:[[['c.sum(axis=0)','c.sum(axis=1, keepdims=True)']],[['np.log(q) - np.log(1 / K)','np.log(q)']],[['np.log(q) - np.log(1 / K)','np.log(q) + np.log(1 / K)']],[['np.log(q) - np.log(1 / K)','q - 1 / K']]],
after:'The mean reward climbs from about 0 towards 2.58 bits, which is log2 of 6. It is a lower limit for the mutual information between skill and state. The map shows how the skills split the table. Run it with another seed and you get other skills. Nothing in the reward says which split is useful.'},

archive:{title:'Go-Explore in 10 lines',task:'Fill in one try of Go-Explore: pick a cell from the archive with weight $1/\\sqrt{\\text{seen}+1}$, go back to it, make $k$ random moves, and remember every new cell and every shorter way.',
hint:['archive maps a cell to the list of cells on the way there. The new way is the old one plus the random moves.','Draw with rng.choice(len(cells), p=w / w.sum()). When you store a way, store a copy with list(way), because way keeps growing.','c = way[-1]; if c not in archive or len(way) < len(archive[c]): archive[c] = list(way)'],
starter:r`import numpy as np
import lab14

def one_try(archive, seen, k, rng):
    """archive: cell -> shortest known way there.
    seen: cell -> number of tries it was seen in."""
    cells = list(archive)
    pick = cells[0]                 # TODO: draw a cell with weight 1 / sqrt(seen + 1)
    way = list(archive[pick])       # go back first
    for _ in range(k):              # then explore
        way.append(lab14.step(way[-1], rng.integers(4)))
        # TODO: remember this way if its last cell is new, or if the way is shorter
    for c in set(way[-k - 1:]):
        seen[c] = seen.get(c, 0) + 1

M = lab14.MAZE
archive, seen, rng = {M.start: [M.start]}, {M.start: 1}, np.random.default_rng(0)
for t in range(1, 501):
    one_try(archive, seen, 10, rng)
    if t in (10, 50, 100, 200, 300, 500):
        far = max(len(w) - 1 for w in archive.values())
        print(f"{t:4d} tries: {len(archive):3d} of {M.n} cells known, longest way {far} moves")
print("moves on the shortest way found to each cell")
M.draw(lambda i: len(archive[i]) - 1 if i in archive else "?")
`,
solution:[['    pick = cells[0]                 # TODO: draw a cell with weight 1 / sqrt(seen + 1)',`    w = np.array([1 / np.sqrt(seen[c] + 1) for c in cells])
    pick = cells[rng.choice(len(cells), p=w / w.sum())]`],[`        # TODO: remember this way if its last cell is new, or if the way is shorter`,`        c = way[-1]
        if c not in archive or len(way) < len(archive[c]):
            archive[c] = list(way)`]],
check:r`_M = lab14.MAZE
_g = np.random.default_rng(7)
_a, _s = {_M.start: [_M.start]}, {_M.start: 1}
for _ in range(400):
    one_try(_a, _s, 10, _g)
assert len(_a) > 1, "The archive still holds only the start. Add every new cell with the way that leads to it."
_ok = all(w[0] == _M.start and w[-1] == c and all(q in _M.next[p] for p, q in zip(w, w[1:])) for c, w in _a.items())
assert _ok, "A stored way must lead from the start to its cell, one move at a time. Did you store a copy, list(way)? The list keeps growing after you store it."
assert len(_a) >= .75 * _M.n, f"After 400 tries most of the {_M.n} cells should be known. You know {len(_a)}. Does the try begin at the cell you drew?"
_n = [0, 0]
for _ in range(1500):
    _b = {_M.start: [_M.start], 5: [_M.start, 5]}
    _q = {_M.start: 99, 5: 0}
    one_try(_b, _q, 1, _g)
    _n[_q[5] > 0] += 1
_p = _n[1] / 1500
assert abs(_p - 10 / 11) < .04, f"One cell seen 99 times and one seen 0 times have weights 0.1 and 1, so the second should be picked in 91% of the tries. Yours: {_p:.0%}."
_d = {_M.start: 0}
_f = [_M.start]
for _c in _f:
    for _x in _M.next[_c]:
        if int(_x) not in _d:
            _d[int(_x)] = _d[_c] + 1
            _f.append(int(_x))
for _ in range(1500):
    one_try(_a, _s, 10, _g)
_e = np.mean([len(w) - 1 - _d[c] for c, w in _a.items()])
assert _e < 8, f"The stored ways are on average {_e:.0f} moves longer than they need to be. Replace a way when you find a shorter one."`,
wrong:[[['archive[c] = list(way)','archive[c] = way']],[[' or len(way) < len(archive[c])','']],[['1 / np.sqrt(seen[c] + 1)','1.0']],[['1 / np.sqrt(seen[c] + 1)','1 / (seen[c] + 1)']],[['1 / np.sqrt(seen[c] + 1)','np.sqrt(seen[c] + 1)']],[['len(way) < len(archive[c])','len(way) > len(archive[c])']]],
after:'After 500 tries of 10 moves almost all of the maze is known, and every cell comes with a way to reach it. Here going back means replaying a list, which only works in a world without noise. With noise you need a policy that can reach a given cell, and this is where goal-reaching and exploration meet.'}};
