// Python exercises for Lecture 20 (inverse RL). Our own small problems, NumPy only.
const r=String.raw;
export const labs={
margin:{title:'Maximum margin, one step at a time',task:'Every way to carry a cup has feature values $f$. Write `step`, one gradient step on $\\frac12\\|\\psi\\|^2+C\\,\\max\\big(0,\\ \\max_\\pi[\\psi^\\top f_\\pi+D_\\pi]-\\psi^\\top f^\\star\\big)$: find the rival that breaks the margin the most, and move $\\psi$ away from it.',
hint:['For each rival the score is F @ psi + D. The worst rival has the highest score. Compare it with the expert, f_star @ psi.','The gradient is psi, plus C * (F[worst] - f_star) if the worst rival scores higher than the expert. If not, only psi is left.','worst = np.argmax(F @ psi + D); if F[worst] @ psi + D[worst] > f_star @ psi: grad = grad + C * (F[worst] - f_star)'],
starter:r`import numpy as np

def step(psi, f_star, F, D, lr=0.01, C=30.0):
    """f_star: features of the expert. F: one row per rival.
    D: how different each rival is from the expert."""
    grad = psi.copy()
    # TODO: find the worst rival. If it breaks the margin, add to grad
    return psi - lr * grad

# two features: distance from the laptop, and few moves (both 0 to 1)
names = ["straight over", "one row aside", "around",
         "wide around", "wide and wobbly", "half-hearted"]
ALL = np.array([[0.00, 1.0], [0.43, 0.8], [0.89, 0.6],
                [0.99, 0.4], [0.81, 0.2], [0.60, 0.55]])

for e in (2, 0, 5):
    F = np.delete(ALL, e, axis=0)
    D = np.linalg.norm(F - ALL[e], axis=1)    # distance to the expert
    psi, keep = np.zeros(2), []
    for k in range(6000):
        psi = step(psi, ALL[e], F, D)
        if k >= 3000:
            keep.append(psi)
    psi = np.mean(keep, axis=0)               # the steps wobble a little
    lead = np.min(ALL[e] @ psi - F @ psi)
    print(f"expert: {names[e]:16s} psi = ({psi[0]:5.2f}, {psi[1]:5.2f})"
          f"   lead over the best rival {lead:5.2f}")
`,
solution:[[`    # TODO: find the worst rival. If it breaks the margin, add to grad
`,`    score = F @ psi + D
    worst = np.argmax(score)
    if score[worst] > f_star @ psi:
        grad = grad + C * (F[worst] - f_star)
`]],
check:r`_f, _F = np.array([1.0, 0.0]), np.array([[0.0, 1.0], [0.9, 0.0]])
_p = np.asarray(step(np.zeros(2), _f, _F, np.array([1.4, 0.1]), lr=.1, C=1.0), float)
assert _p.shape == (2,), "Return the new psi, one number per feature."
assert not np.allclose(_p, 0), "At psi = 0 the expert has no lead at all, so the margin is broken and psi must change."
assert not np.allclose(_p, [-.1, .1]), "psi moved towards the rival. Add C * (F[worst] - f_star) to the gradient, which is then subtracted."
assert np.allclose(_p, [.1, -.1]), f"At psi = 0 the worst rival is the most different one, here row 0. Then psi should be (0.1, -0.1), you got {np.round(_p, 3)}. Is D part of the score?"
_p = step(np.array([10.0, 0.0]), _f, _F, np.array([1.4, 0.1]), lr=.1, C=1.0)
assert np.allclose(_p, [9, 0]), f"With psi = (10, 0) the expert leads every rival by more than D. Then only the first term pulls, and psi shrinks to (9, 0). You got {np.round(_p, 2)}."
_g = np.random.default_rng(2)
for _ in range(30):
    _F, _f, _D, _q = _g.random((6, 3)), _g.random(3), _g.random(6), _g.normal(size=3)
    _s = _F @ _q + _D
    _w = _s.argmax()
    _t = _q - .02 * (_q + (5 * (_F[_w] - _f) if _s[_w] > _f @ _q else 0))
    assert np.allclose(step(_q, _f, _F, _D, lr=.02, C=5.0), _t), "Wrong on a random problem. The worst rival is the argmax of F @ psi + D. Compare that score with f_star @ psi."`,
wrong:[[['score = F @ psi + D','score = F @ psi']],[['C * (F[worst] - f_star)','C * (f_star - F[worst])']],[['if score[worst] > f_star @ psi:','if True:']],[['np.argmax(score)','np.argmin(score)']],[['np.argmax(score)','np.argmax(F @ psi)']],[['if score[worst] >','if F[worst] @ psi >']]],
after:'For "around" the expert leads every rival, and both features count about the same. For "straight over" the first number is negative: this expert seems to like the laptop. The half-hearted one has a negative lead for every psi, because some other way is always better, so the result is only a compromise. $C$ sets how much a broken margin costs. That is the slack the slide mentions.'},

maxent:{title:'MaxEnt IRL on a table',task:'Write the two missing pieces. `visits` runs a policy forward and adds up the chance of being in each cell. `gradient` compares the demonstrations with it: $\\nabla_\\psi\\mathcal L=\\mu_{\\text{demo}}(s)-\\mu_\\psi(s)$ for one reward number per cell.',
hint:['p[s] is the chance of being in cell s at the present step. To go one step on, each cell hands out its chance over the five moves.','lab20.NEXT[s, a] is the cell after move a. np.add.at(q, lab20.NEXT, p[:, None] * pi[t]) adds every share at the right place.','for t in range(lab20.T - 1): q = np.zeros(lab20.N); np.add.at(q, lab20.NEXT, p[:, None] * pi[t]); p = q; mu += p'],
starter:r`import numpy as np
import lab20

def visits(pi):
    """pi[t, s, a]: chance of move a in cell s at step t.
    Return the expected visits per cell in one run."""
    p = np.zeros(lab20.N)
    p[lab20.START] = 1.0
    mu = p.copy()
    for t in range(lab20.T - 1):
        pass    # TODO: move p one step on, and add it to mu
    return mu

def gradient(demos, mu):
    """demos: list of runs, each a list of cells.
    Return the demo visits per run minus mu."""
    # TODO
    return np.zeros(lab20.N)

r = np.zeros(lab20.N)
for k in range(101):
    pi, logZ = lab20.soft_policy(r)
    mu = visits(pi)
    if k in (0, 5, 20, 50, 100):
        L = np.mean([r[P].sum() for P in lab20.DEMOS]) - logZ
        print(f"step {k:3d}   mean log-likelihood {L:7.2f}"
              f"   visits add up to {mu.sum():.1f}")
    r = r + 0.2 * gradient(lab20.DEMOS, mu)
print("learned reward. Start on the left, goal on the right:")
lab20.show(r)
`,
solution:[['        pass    # TODO: move p one step on, and add it to mu',`        q = np.zeros(lab20.N)
        np.add.at(q, lab20.NEXT, p[:, None] * pi[t])
        p = q
        mu += p`],[`    # TODO
    return np.zeros(lab20.N)`,`    m = np.zeros(lab20.N)
    for P in demos:
        np.add.at(m, P, 1 / len(demos))
    return m - mu`]],
check:r`_g = np.random.default_rng(6)
_pi = _g.dirichlet(np.ones(5), size=(lab20.T - 1, lab20.N))
_m = np.asarray(visits(_pi), float)
assert abs(_m.sum() - lab20.T) < 1e-6, f"A run has {lab20.T} cells, so the visits must add up to {lab20.T}. Yours add up to {_m.sum():.2f}. If you used q[NEXT] += ..., cells that are reached in two ways were counted once. Use np.add.at."
_n, _c = 20000, np.zeros(lab20.N)
_s = np.full(_n, lab20.START)
np.add.at(_c, _s, 1 / _n)
for _t in range(lab20.T - 1):
    _a = np.minimum(4, (_g.random((_n, 1)) > _pi[_t, _s].cumsum(axis=1)).sum(axis=1))
    _s = lab20.NEXT[_s, _a]
    np.add.at(_c, _s, 1 / _n)
assert np.abs(_m - _c).max() < .05, "Your visits do not match 20,000 simulated runs of the same policy. Use pi[t] for step t, and hand each share p[s] * pi[t, s, a] to the cell NEXT[s, a]."
_d = [[0, 1, 1, 2], [0, 1, 2, 3]]
_h = np.asarray(gradient(_d, np.zeros(lab20.N)), float)
assert not np.allclose(_h[:4], [2, 3, 2, 1]), "Divide by the number of demonstrations. mu is per run, so the other part must be per run too."
assert abs(_h[1] - 1.5) < 1e-9, f"Cell 1 is visited 2 times in the first demo and once in the second, so 1.5 visits per run. You got {_h[1]:.2f}. A run can visit a cell twice, so add with np.add.at."
assert np.allclose(_h[:4], [1, 1.5, 1, .5]), f"For demos {_d} the first four entries should be 1, 1.5, 1, 0.5. You got {np.round(_h[:4], 2)}."
_k = np.arange(lab20.N) / 10
assert np.allclose(gradient(_d, _k), _h - _k), "The gradient is demonstrations minus policy: subtract mu."`,
wrong:[[['        np.add.at(q, lab20.NEXT, p[:, None] * pi[t])','        q[lab20.NEXT] += p[:, None] * pi[t]']],[['pi[t])\n        p = q','pi[-1 - t])\n        p = q']],[['return m - mu','return mu - m']],[['pi[t])\n        p = q','pi[0])\n        p = q']],[['np.add.at(m, P, 1 / len(demos))','np.add.at(m, P, 1)']],[['np.add.at(m, P, 1 / len(demos))','m[P] += 1 / len(demos)']]],
after:'The likelihood goes up at every step, and the goal gets the largest number. The straight row gets a clear minus, since the policy wanted to go there and the demonstrations never did. The front rows stay near 0, because neither of them goes there. That is the thing to remember: 0 here means "no evidence".'},

weights:{title:'Importance weights for a lazy policy',task:'Write `gradient` for one reward weight $\\psi$, the price of being close to the laptop. The paths come from a policy that is not up to date. Weight path $j$ by $w_j=\\exp(r_\\psi(\\tau_j))/\\pi(\\tau_j)$ and return the weighted mean closeness minus that of the demonstrations.',
hint:['Rewards add up to large numbers, so exp of them can overflow. Work with the log of the weight first.','log w = R - logpi. You may subtract the largest log weight from all of them, since a common factor cancels when you divide by the sum.','lw = R - logpi; w = np.exp(lw - lw.max()); return np.sum(w * F) / np.sum(w) - f_demo'],
starter:r`import numpy as np
import lab20

def gradient(f_demo, F, R, logpi):
    """F[j]: closeness of path j. R[j]: its reward for the present psi.
    logpi[j]: log chance that the policy draws it.
    f_demo: mean closeness of the demonstrations."""
    # TODO: use importance weights. This is the plain average:
    return np.mean(F) - f_demo

W = lab20.TABLE
her = W.plan(W.reward(3.0))                       # she has psi = 3
demos, _ = W.draw(her, 6, np.random.default_rng(0))
f_demo = W.total(demos, W.close).mean()

print("round   psi     paths that count (of 40)")
rng, psi = np.random.default_rng(1), 0.0
P = W.plan(np.zeros((W.nx, W.nz)))                # starts out random
for k in range(1, 81):
    P = W.mix(P, W.plan(W.reward(psi)), 0.04)     # only 4% of the way
    rows, logpi = W.draw(P, 40, rng)
    F, R = W.total(rows, W.close), W.path_reward(rows, psi)
    psi += 0.15 * gradient(f_demo, F, R, logpi)
    if k in (1, 2, 5, 10, 20, 40, 80):
        w = np.exp(R - logpi - np.max(R - logpi))
        print(f"{k:5d}   {psi:5.2f}   {w.sum() ** 2 / np.sum(w ** 2):8.1f}")
`,
solution:[[`    # TODO: use importance weights. This is the plain average:
    return np.mean(F) - f_demo`,`    lw = R - logpi
    w = np.exp(lw - lw.max())
    return np.sum(w * F) / np.sum(w) - f_demo`]],
check:r`_F, _l = np.array([4.0, 1.0]), np.log(np.array([.8, .2]))
_v = float(gradient(0.5, _F, np.zeros(2), _l))
assert np.isfinite(_v), "The result is not a number. Return one float."
assert abs(_v - 1.1) < 1e-9, f"Two paths with equal reward, drawn with chance 0.8 and 0.2. Weights 1/0.8 and 1/0.2, so the weighted closeness is (1.25 * 4 + 5 * 1) / 6.25 = 1.6, minus 0.5 is 1.1. You got {_v:.3f}."
_v = float(gradient(0.0, _F, np.array([0.0, np.log(3)]), np.log(np.array([.5, .5]))))
assert abs(_v - 1.75) < 1e-9, f"With equal chances and rewards 0 and log 3 the weights are 1 and 3, so the answer is (4 + 3) / 4 = 1.75. You got {_v:.3f}."
_v = float(gradient(0.0, _F, np.array([-2000.0, -2000.0]), _l))
assert np.isfinite(_v) and abs(_v - 1.6) < 1e-9, "With rewards near -2000 your result breaks. exp(-2000) is 0 on a computer. Subtract the largest log weight before you take exp."
_v = float(gradient(0.0, _F, np.array([2000.0, 2000.0]), _l))
assert np.isfinite(_v) and abs(_v - 1.6) < 1e-9, "With rewards near 2000 your result breaks: exp overflows. Subtract the largest log weight before you take exp."
_g = np.random.default_rng(0)
_F, _R, _q = _g.random(9), _g.normal(size=9), _g.normal(size=9)
_w = np.exp(_R - _q)
assert abs(float(gradient(.3, _F, _R, _q)) - (_w @ _F / _w.sum() - .3)) < 1e-9, "Wrong on random numbers. Each weight is exp(R - logpi), and you divide by the sum of the weights."`,
wrong:[[['lw = R - logpi','lw = R']],[['lw = R - logpi','lw = -logpi']],[['np.exp(lw - lw.max())','np.exp(lw)']],[['/ np.sum(w) - f_demo','/ len(w) - f_demo']],[['lw = R - logpi','lw = R + logpi']],[['lw - lw.max()','np.clip(lw, -50, 50)']],[['np.sum(w * F) / np.sum(w) - f_demo','f_demo - np.sum(w * F) / np.sum(w)']]],
after:'Psi goes to about 2.9, close to her 3, although the policy is far behind for most of the run. Put the plain average back in: psi climbs above 8 and takes very long to come down. The last column is the price of the weights. In the first rounds only a few of the 40 paths carry the whole average.'},

gail:{title:'A classifier as the reward',task:'Write `update`, the discriminator half of GAIL. $D(s)=\\sigma(\\theta_s)$ is the chance that the person was in cell $s$. Take one gradient step up on $\\mathbb E_{\\text{demo}}[\\log D]+\\mathbb E_{\\pi}[\\log(1-D)]$. Then return $\\theta$ and the reward $\\log D(s)$ for the policy.',
hint:['This is plain logistic regression with label 1 for the person and label 0 for the policy.','The derivative of log D with respect to theta is 1 - D. The derivative of log(1 - D) is -D. Weight them by demo and by policy.','theta = theta + lr * (demo * (1 - D) - policy * D); the reward is -np.logaddexp(0, -theta), which is log D without overflow'],
starter:r`import numpy as np
import lab20

def update(theta, demo, policy, lr):
    """theta[x, z]: score per cell. demo, policy: share of time in each.
    Return the new theta and the reward."""
    D = 1 / (1 + np.exp(-theta))
    # TODO: one gradient step on theta, then log D for the new theta
    return theta, np.zeros(theta.shape)

W = lab20.SMALL
true = -2.5 * W.close + W.end        # hers. The robot never sees it
score = lambda P: W.nx * np.sum(W.time_in(P) * true)
demo = W.time_in(W.plan(true))
random = W.plan(np.zeros(true.shape))

P, theta = random, np.zeros(true.shape)
print("round   true score   on the laptop   D(person)   D(policy)")
for k in range(41):
    policy = W.time_in(P)
    for _ in range(20):
        theta, reward = update(theta, demo, policy, 5.0)
    D = 1 / (1 + np.exp(-theta))
    if k in (0, 2, 5, 10, 20, 40):
        print(f"{k:5d}   {score(P):10.2f}   {policy[4:7, 3:5].sum():13.1%}"
              f"   {np.sum(demo * D):9.2f}   {np.sum(policy * D):9.2f}")
    P = W.improve(P, reward)
print(f"person {score(W.plan(true)):.2f}, random {score(random):.2f}")
print(f"new policy, from the last reward only: {score(W.plan(reward)):.2f}")
`,
solution:[[`    # TODO: one gradient step on theta, then log D for the new theta
    return theta, np.zeros(theta.shape)`,`    theta = theta + lr * (demo * (1 - D) - policy * D)
    return theta, -np.logaddexp(0, -theta)`]],
check:r`_d, _p = np.array([[.5, .5, 0.0]]), np.array([[.5, 0.0, .5]])
_t, _r = update(np.zeros((1, 3)), _d, _p, 1.0)
_t, _r = np.asarray(_t, float), np.asarray(_r, float)
assert _t[0, 1] > 0, "Only the person was in the second cell, so theta there must go UP. The slides give the person label 1. (The GAIL paper uses the opposite label.)"
assert abs(_t[0, 0]) < 1e-12, "In the first cell the person and the policy were equally often, and D = 0.5. Nothing should change there. Do you have both terms?"
assert np.allclose(_t, [[0, .25, -.25]]), f"From theta = 0 with step 1 you should get 0, 0.25, -0.25. You got {np.round(_t, 3)}. The step is demo * (1 - D) - policy * D."
assert np.allclose(_r, np.log(1 / (1 + np.exp(-_t)))), "The reward is log D for the NEW theta. It is always below 0."
with np.errstate(all="ignore"):
    _t, _r = update(np.array([[-900.0, 900.0]]), np.zeros((1, 2)), np.zeros((1, 2)), 1.0)
assert np.all(np.isfinite(_r)), "For theta = -900 the reward becomes -infinity. Use -np.logaddexp(0, -theta), which is log D without the overflow."
_g = np.random.default_rng(3)
_a, _b, _c = _g.normal(size=(4, 5)), _g.dirichlet(np.ones(20)).reshape(4, 5), _g.dirichlet(np.ones(20)).reshape(4, 5)
_o = lambda t: np.sum(_b * -np.logaddexp(0, -t)) + np.sum(_c * -np.logaddexp(0, t))
_n = np.zeros((4, 5))
for _i in np.ndindex(4, 5):
    _e = np.zeros((4, 5))
    _e[_i] = 1e-5
    _n[_i] = (_o(_a + _e) - _o(_a - _e)) / 2e-5
assert np.allclose(update(_a, _b, _c, .7)[0], _a + .7 * _n, atol=1e-6), "Your step does not match the numerical gradient of the objective."`,
wrong:[[['demo * (1 - D) - policy * D','policy * D - demo * (1 - D)']],[['demo * (1 - D) - policy * D','demo * (1 - D)']],[['-np.logaddexp(0, -theta)','np.log(1 / (1 + np.exp(-theta)))']],[['return theta, -np.logaddexp(0, -theta)','return theta, -np.logaddexp(0, theta)']],[['return theta, -np.logaddexp(0, -theta)','return theta, np.logaddexp(0, theta)']],[['demo * (1 - D) - policy * D','demo - policy']]],
after:'After a few rounds the policy scores like the person and stays off the laptop, without a hand-written reward. D is 0.50 for both. But look at the last line. A new policy that gets only the final reward does hardly better than a random one. The knowledge is in the policy now, not in the classifier.'}};
