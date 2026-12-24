// Python exercises for Lecture 16.
const r=String.raw;
export const labs={
expectile:{title:'Find the expectile',task:'Write `expectile(q, tau)`: the $V$ that minimizes $\\sum_i w_i(V-q_i)^2$, where $w_i=\\tau$ if $q_i>V$ and $1-\\tau$ if not. For fixed weights the answer is a weighted average. The weights depend on $V$, so repeat: compute the weights, average, compute the weights again. The code below then uses it for a small tabular IQL.',
hint:['Start with V = q.mean(). Each round has two lines: the weights, then the weighted average.','np.where(q > v, tau, 1 - tau) gives one weight per value. The weighted average is (w * q).sum() / w.sum().','v = q.mean(); for _ in range(50): w = np.where(q > v, tau, 1 - tau); v = (w * q).sum() / w.sum(); then return v'],
starter:r`import numpy as np

def expectile(q, tau):
    """q: array of values. Return the V with the smallest weighted squared error."""
    # TODO
    return q.mean()

# A chain of 6 stations, with 5 possible grips at each. Nobody ever used grip 4.
rng = np.random.default_rng(0)
STEPS, GRIPS, GAMMA = 6, 5, 0.9
pay = rng.uniform(0, 1, (STEPS, GRIPS))          # true average reward of each grip
log = [(s, a, pay[s, a] + 0.3 * rng.normal())
       for s in range(STEPS) for a in rng.integers(0, 4, 60)]

def iql(tau, rounds=30):
    V = np.zeros(STEPS + 1)                      # V[STEPS] = 0: the end
    Q = np.full((STEPS, GRIPS), np.nan)          # nan = no data
    for _ in range(rounds):
        for s in range(STEPS):
            here = [(a, rew) for (s_, a, rew) in log if s_ == s]
            for a in range(4):                   # Q averages the luck of each grip
                Q[s, a] = np.mean([rew + GAMMA * V[s + 1] for (b, rew) in here if b == a])
            V[s] = expectile(np.array([Q[s, a] for (a, _) in here]), tau)
    return V[0]

def chain(value_per_step):
    return sum(GAMMA**s * value_per_step[s] for s in range(STEPS))

for tau in [0.5, 0.7, 0.9, 0.99]:
    print(f"tau {tau:.2f}   V(first station) = {iql(tau, 7):.2f}")
print(f"true value of the operators:             {chain(pay[:, :4].mean(1)):.2f}")
print(f"true value of the best logged grips:     {chain(pay[:, :4].max(1)):.2f}")
`,
solution:[['    # TODO\n    return q.mean()','    v = q.mean()\n    for _ in range(50):\n        w = np.where(q > v, tau, 1 - tau)\n        v = (w * q).sum() / w.sum()\n    return v']],
wrong:[[['np.where(q > v, tau, 1 - tau)','np.where(q > v, 1 - tau, tau)']],[['    v = q.mean()\n    for _ in range(50):\n        w = np.where(q > v, tau, 1 - tau)\n        v = (w * q).sum() / w.sum()\n    return v','    return np.quantile(q, tau)']],[['range(50)','range(3)']]],
check:r`
import numpy as np
_g = np.random.default_rng(1); _q = _g.normal(size=41) * 3 + 1
_f = lambda v, t: (np.where(_q > v, t, 1 - t) * (v - _q)**2).sum()
assert abs(expectile(_q, .5) - _q.mean()) < 1e-6, "At tau = 0.5 all weights are equal, so the answer is the plain mean, not the median. Did you divide by the sum of the weights?"
assert abs(expectile(_q, .9) - expectile(_q, .1)) > 1e-6, "The result does not change with tau."
assert expectile(_q, .9) > _q.mean(), "With tau = 0.9 the values above V should count more. Yours pulls V down."
assert abs(expectile(np.array([-10., 10.]), .985) - 9.7) < 1e-3, f"For the values -10 and 10 with tau = 0.985 the expectile is 9.7. You got {expectile(np.array([-10., 10.]), .985):.2f}. An expectile is not a quantile."
for _t in [.7, .9, .97]:
    _v = float(expectile(_q, _t)); _s = float((np.where(_q > _v, _t, 1 - _t) * (_q - _v)).sum())
    assert abs(_s) < 1e-3, f"At tau = {_t} the two sides do not balance yet. The weights depend on V, so repeat until V stops moving."
`,after:'At tau 0.5 you get the value of the operators, plus or minus some noise. With larger tau it climbs to the value of the best grips in the log. Grip 4 has no data and never entered any formula. Very close to 1, the value also picks up the noise in the Q estimates.'},

cql:{title:'The CQL gradient by hand',task:'Write `cql_grad`. For each logged row, $\\text{loss}_i=\\alpha\\big(\\log\\sum_a e^{Q(s_i,a)}-Q(s_i,a_i)\\big)+\\tfrac12\\big(Q(s_i,a_i)-y_i\\big)^2$. Return its gradient with respect to all entries of `Q`. The first part gives a softmax over actions, minus 1 on the logged action.',
hint:['The gradient has the same shape as Q. Start with the softmax of each row, times alpha.','Only the logged action gets two more terms: minus alpha, and the usual error Q - y.','p = np.exp(Q - Q.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); g = alpha * p; g[i, a] += -alpha + Q[i, a] - y   with i = np.arange(len(a))'],
starter:r`import numpy as np

def cql_grad(Q, a, y, alpha):
    """Q: (N, A), one row per logged step. a: (N,) actions. y: (N,) targets."""
    g = np.zeros_like(Q)
    i = np.arange(len(a))
    # TODO: push down on every action by its softmax share, push up on the logged one, and fit y
    return g

# One situation, 6 grips. Operators used grips 0, 1 and 2.
# Grip 5 breaks the part, but nobody tried it.
pay = np.array([0.3, 0.8, 0.5, 0.2, 0.0, -1.0])
rng = np.random.default_rng(0)
a = rng.choice([0, 1, 2], 300, p=[0.5, 0.3, 0.2])
y = pay[a] + 0.1 * rng.normal(size=300)
guess = np.array([0.1, 0.2, 0.0, 0.4, 0.9, 1.5])       # the network's first guess

for alpha in [0.0, 0.1, 0.5, 2.0]:
    q = guess.copy()
    for _ in range(900):
        q -= 1.0 * cql_grad(np.tile(q, (300, 1)), a, y, alpha).mean(0)
    k = q.argmax()
    print(f"alpha {alpha:.1f}   Q =", " ".join(f"{v:6.2f}" for v in q), f"  picks {k}, gets {pay[k]:.2f}")
`,
solution:[['    # TODO: push down on every action by its softmax share, push up on the logged one, and fit y\n','    p = np.exp(Q - Q.max(1, keepdims=True))\n    p /= p.sum(1, keepdims=True)\n    g = alpha * p\n    g[i, a] += -alpha + Q[i, a] - y\n']],
wrong:[[['g[i, a] += -alpha + Q[i, a] - y','g[i, a] += Q[i, a] - y']],[['g[i, a] += -alpha + Q[i, a] - y','g[i, a] += alpha + Q[i, a] - y']],[['p /= p.sum(1, keepdims=True)','p /= p.sum()']],[['    g = alpha * p\n','    g = -alpha * p\n']]],
check:r`
import numpy as np
_g = np.random.default_rng(2); _Q = _g.normal(size=(5, 4)); _a = np.array([0, 3, 1, 1, 2]); _y = _g.normal(size=5); _i = np.arange(5)
def _loss(Q, al):
    return (al * (np.log(np.exp(Q).sum(1)) - Q[_i, _a]) + .5 * (Q[_i, _a] - _y)**2).sum()
def _num(al):
    G = np.zeros_like(_Q)
    for i in range(5):
        for k in range(4):
            E = np.zeros_like(_Q); E[i, k] = 1e-5
            G[i, k] = (_loss(_Q + E, al) - _loss(_Q - E, al)) / 2e-5
    return G
_z = np.asarray(cql_grad(_Q.copy(), _a, _y, 0.0), float)
assert _z.shape == (5, 4), f"The gradient has the shape of Q, (5, 4). Yours is {_z.shape}."
assert np.allclose(_z, _num(0.0), atol=1e-6), "With alpha = 0 only the logged action has a gradient, and it is Q - y. There is no factor 2, and no division by the number of rows."
_got, _w = np.asarray(cql_grad(_Q.copy(), _a, _y, .7), float), _num(.7)
_o = np.ones((5, 4), bool); _o[_i, _a] = False
assert np.allclose(_got[_o], _w[_o], atol=1e-5), "The unlogged actions are off. Their gradient is +alpha times their softmax share in the row, so a gradient step pushes them down."
assert np.allclose(_got, _w, atol=1e-5), "The logged action is off. It gets alpha times (its softmax share - 1), plus Q - y."
assert np.allclose(np.asarray(cql_grad(_Q + 800.0, _a, _y + 800.0, .7), float), _w, atol=1e-4), "Large Q-values overflow. Subtract the largest value of each row before you take the exponential."
`,after:'With alpha 0 the fit is perfect for grips 0 to 2, and the policy still picks grip 5, because its first guess was never touched. A small alpha sinks the untried grips, and the policy picks grip 1. With alpha 2 the penalty wins over the data: it picks grip 0, which the operators used most.'},

careful:{title:'An ensemble that knows where it is blind',task:'Write `careful_cost`. For each of 5 seeds, fit a ridge regression from `lab16.features(X, seed)` to the measured cost `y`, and predict the cost of all `cells`. Return the mean of the 5 predictions **plus** `lam` times their standard deviation. Costs are negative rewards, so this is the MOPO rule $\\tilde r=r-\\lambda u$, with disagreement as $u$.',
hint:['One loop over the seeds. Each round gives one prediction per cell. Collect the 5 arrays in a list.','F = lab16.features(X, m); w = np.linalg.solve(F.T @ F + 0.1 * np.eye(F.shape[1]), F.T @ y); the prediction is lab16.features(cells, m) @ w.','After the loop: P = np.array(P); return P.mean(0) + lam * P.std(0)'],
starter:r`import numpy as np
import lab, lab16

def careful_cost(X, y, cells, lam, models=5):
    """X: (N,2) logged cells, y: (N,) measured cost, cells: (M,2). Return (M,)."""
    # TODO: fit one ridge regression per seed (add 0.1 to the diagonal), predict, combine
    return np.ones(len(cells))

X, y = lab16.table_logs(seed=2)
lab.show(lab16.on_table(X), "black")
for lam, color in [(0.0, "grey"), (0.5, None), (2.0, "red")]:
    cost = careful_cost(X, y, lab16.CELLS, lam)
    path = lab16.shortest(cost)
    print(f"lambda {lam:.1f}   path {lab16.length(path):.0f} cm   hits the box: {lab16.hits_box(path)}")
    if color:
        lab.show(lab16.on_table(path), color)
middle = [careful_cost(X, y, np.array([[11, 7]]), lam) for lam in (0.0, 1.0)]
print("middle of the table: prediction", middle[0].round(2), " spread", (middle[1] - middle[0]).round(2))
`,
solution:[['    # TODO: fit one ridge regression per seed (add 0.1 to the diagonal), predict, combine\n    return np.ones(len(cells))','    P = []\n    for m in range(models):\n        F = lab16.features(X, m)\n        w = np.linalg.solve(F.T @ F + 0.1 * np.eye(F.shape[1]), F.T @ y)\n        P.append(lab16.features(cells, m) @ w)\n    P = np.array(P)\n    return P.mean(0) + lam * P.std(0)']],
wrong:[[['P.mean(0) + lam * P.std(0)','P.mean(0) - lam * P.std(0)']],[['P.mean(0) + lam * P.std(0)','P.mean(0) + lam * P.var(0)']],[['P.mean(0) + lam * P.std(0)','P.mean(0) + P.std(0)']],[['P.mean(0) + lam * P.std(0)','P.max(0)']],[['P.mean(0) + lam * P.std(0)','P.mean(0) + lam * P.std()']],[['lab16.features(X, m)','lab16.features(X, 0)'],['lab16.features(cells, m)','lab16.features(cells, 0)']]],
check:r`
import numpy as np, lab16
_X, _y = lab16.table_logs(seed=5); _c = lab16.CELLS[::7]
def _p(m):
    F = lab16.features(_X, m); G = lab16.features(_c, m)
    return G @ np.linalg.solve(F.T @ F + .1 * np.eye(F.shape[1]), F.T @ _y)
_P = np.array([_p(m) for m in range(5)])
_a, _b = np.asarray(careful_cost(_X, _y, _c, 0.0), float), np.asarray(careful_cost(_X, _y, _c, 1.5), float)
assert _a.shape == (len(_c),), f"Return one cost per cell, shape ({len(_c)},). Yours is {_a.shape}."
assert not np.allclose(_a, 1), "All costs are still 1."
assert not np.allclose(_b, _a), "lam changes nothing. Either it is not used, or all 5 models give the same prediction. Use the seed m in the features."
assert (_b - _a).mean() > 0, "The penalty has the wrong sign. These are costs, so not knowing must make a cell more expensive."
assert np.std(_b - _a) > 1e-6, "The penalty must differ from cell to cell. Take the standard deviation over the models (axis 0)."
assert np.allclose(_a, _P.mean(0), atol=1e-4), "With lam = 0 the result should be the mean prediction of the 5 models. Check the 0.1 on the diagonal, the seeds 0 to 4, and that a model uses the same seed for X and for cells."
assert np.allclose(_b, _P.mean(0) + 1.5 * _P.std(0), atol=1e-4), "The penalty does not match lam times the standard deviation of the 5 predictions, which is P.std(0). It is not the variance."
`,after:'Without the penalty the path (grey) runs into the area that nobody logged, and there is a box in it. With lambda 2 the red path stays near the black dots. The models never saw the box. They only disagree where they have no data, and that is enough.'},

awr:{title:'From values to a policy: advantage weighted regression',task:'Write `awr`. Three steps: fit $V(s)$ by least squares on the results `R`; weight each logged step by $w_i=\\min(e^{(R_i-V(s_i))/\\lambda},20)$ (20 is the cap in the AWR paper); fit the policy $a=\\phi(s)W$ to the logged actions by <b>weighted</b> least squares, so that it minimizes $\\sum_i w_i(\\phi(s_i)W-a_i)^2$.',
hint:['V is an ordinary least-squares fit of R on the features. The advantage is R minus the prediction.','Weighted least squares: multiply each row of F and each action by the square root of its weight, then call np.linalg.lstsq.','r = np.sqrt(w); W = np.linalg.lstsq(F * r[:, None], A * r, rcond=None)[0]'],
starter:r`import numpy as np

def phi(s):
    return np.column_stack([np.ones(len(s)), s, s**2])

def awr(S, A, R, lam):
    """S, A, R: (N,). Return W with 3 numbers. The policy is a = phi(s) @ W."""
    F = phi(S)
    # TODO: V by least squares, weights from the advantage, then a weighted fit of A
    W = np.linalg.lstsq(F, A, rcond=None)[0]          # this is plain cloning
    return W

# s: weight of the part, 0 to 1. a: grip force. Heavy parts slip more often anyway.
best = lambda s: 0.3 + 0.5 * s
def result(s, a, rng):
    return 1.0 - 1.2 * s - 8 * (a - best(s))**2 + 0.15 * rng.normal(size=len(s))

rng = np.random.default_rng(0)
S = rng.random(600)
A = best(S) - 0.15 + 0.12 * rng.normal(size=600)      # operators grip too softly
R = result(S, A, rng)
s = np.linspace(0, 1, 200)
test = lambda: np.random.default_rng(1)               # the same luck for everyone
print("operators:          average result", round(R.mean(), 2))
for lam in [10.0, 0.5, 0.2, 0.05, 0.02]:
    a = phi(s) @ awr(S, A, R, lam)
    print(f"lambda {lam:5.2f}:       average result {result(s, a, test()).mean():.2f}   force off by {np.abs(a - best(s)).mean():.3f}")
print("best possible:      average result", round((1 - 1.2 * s).mean(), 2))
`,
solution:[['    # TODO: V by least squares, weights from the advantage, then a weighted fit of A\n    W = np.linalg.lstsq(F, A, rcond=None)[0]          # this is plain cloning\n    return W','    V = F @ np.linalg.lstsq(F, R, rcond=None)[0]\n    w = np.minimum(np.exp((R - V) / lam), 20)\n    r = np.sqrt(w)\n    return np.linalg.lstsq(F * r[:, None], A * r, rcond=None)[0]']],
wrong:[[['np.exp((R - V) / lam)','np.exp(R / lam)']],[['np.exp((R - V) / lam)','np.exp((R - R.mean()) / lam)']],[['np.minimum(np.exp((R - V) / lam), 20)','np.exp(np.minimum((R - V) / lam, 20))']],[['np.minimum(np.exp((R - V) / lam), 20)','np.exp((R - V) / lam)']],[['    r = np.sqrt(w)','    r = w']],[['np.exp((R - V) / lam)','np.exp((V - R) / lam)']],[['(R - V) / lam','(R - V) * lam']]],
check:r`
import numpy as np
_g = np.random.default_rng(7); _S = _g.random(80); _A = _g.normal(size=80); _R = 3 * _S + _g.normal(size=80) * .4
def _ref(lam, V=None, sg=1, pw=.5):
    F = phi(_S); V = F @ np.linalg.lstsq(F, _R, rcond=None)[0] if V is None else V
    r = np.minimum(np.exp(sg * (_R - V) / lam), 20)**pw
    return np.linalg.lstsq(F * r[:, None], _A * r, rcond=None)[0]
_w = np.asarray(awr(_S, _A, _R, .3), float)
assert _w.shape == (3,), f"W should have 3 numbers. Yours has shape {_w.shape}."
_F = phi(_S); assert not np.allclose(_w, np.linalg.lstsq(_F, _A, rcond=None)[0], atol=1e-6), "This is still plain cloning. Every step has the same weight."
assert not np.allclose(_w, _ref(.3, V=0 * _S), atol=1e-6), "Subtract V(s). Without it, easy parts get large weights even when the grip was poor."
assert not np.allclose(_w, _ref(.3, sg=-1), atol=1e-6), "The sign is reversed. Steps that went better than expected should count more."
assert not np.allclose(_w, _ref(.3, pw=1), atol=1e-6), "You multiplied rows and targets by w, so the squared error is weighted by w squared. Use the square root of w."
assert not np.allclose(_w, _ref(.3, V=0 * _S + _R.mean()), atol=1e-6), "You subtracted one average for all states. V must depend on the state: fit R on the features."
assert np.allclose(_w, _ref(.3), atol=1e-5), "The policy does not match. V is a fit of R on F. The weight is exp((R - V) / lam), at most 20. Then multiply the rows of F and the actions A by the same square root of w."
assert np.allclose(np.asarray(awr(_S, _A, _R, .08), float), _ref(.08), atol=1e-5), "With a small lambda the result is off. The weight itself must be at most 20, not the number inside the exponential."
`,after:'With a large lambda you get the soft grip of the operators back. At 0.2 to 0.05 the force moves about half of the way to the best one. No new force was tried. The policy only learned which logged grips to believe. With lambda 0.02 the cap at 20 makes many good and lucky grips count the same.'},

bestof:{title:'Best of K, and when K is too large',task:'Write `best_of`. For each state, draw `K` noise values from a standard normal, turn them into actions with `lab16.cloned(s, w)`, score them with the critic, and return the action with the highest score.',
hint:['Work with arrays of shape (N, K). S[:, None] has shape (N, 1) and fits next to noise of shape (N, K).','a = lab16.cloned(S[:, None], rng.normal(size=(len(S), K))) and q = critic(S[:, None], a). Then find the best column in each row.','return a[np.arange(len(S)), q.argmax(1)]'],
starter:r`import numpy as np
import lab16

def best_of(S, K, critic, rng):
    """S: (N,) states. Return (N,) actions."""
    # TODO
    return lab16.cloned(S, rng.normal(size=len(S)))

rng = np.random.default_rng(0)
S = rng.uniform(-0.3, 0.3, 3000)              # where the tool lies
print("   K   critic says   really gets   grips past the end of the tool")
for K in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    a = best_of(S, K, lab16.critic, rng)
    print(f"{K:4d}   {lab16.critic(S, a).mean():8.2f}   {lab16.real(S, a).mean():10.2f}   {(a - S > 1.1).mean():12.0%}")
`,
solution:[['    # TODO\n    return lab16.cloned(S, rng.normal(size=len(S)))','    a = lab16.cloned(S[:, None], rng.normal(size=(len(S), K)))\n    q = critic(S[:, None], a)\n    return a[np.arange(len(S)), q.argmax(1)]']],
wrong:[[['q.argmax(1)','q.argmin(1)']],[['q.argmax(1)','a.argmax(1)']],[['critic(S[:, None], a)','critic(0 * S[:, None], a)']],[['rng.normal(size=(len(S), K))','rng.normal(size=(1, K))']],[['rng.normal(size=(len(S), K))','rng.uniform(-1, 1, size=(len(S), K))']]],
check:r`
import numpy as np, lab16
_S = np.linspace(-2, 2, 4000); _c = lambda s, a: -(a - s - .7)**2
_a = np.asarray(best_of(_S, 16, _c, np.random.default_rng(3)), float)
assert _a.shape == (4000,), f"Return one action per state, shape (4000,). Yours is {_a.shape}."
assert len(np.unique((_a - _S).round(6))) > 2000, "All states share the same noise. Draw K new values for every state."
assert _c(_S, _a).mean() > -.05, "The returned actions do not score well. In each row, take the action with the highest critic value. The clone and the critic both need the state of that row."
_t = np.asarray(best_of(_S, 1, _c, np.random.default_rng(4)), float) - _S
assert abs((_t < 0).mean() - .65) < .04 and _t.max() > 1.0, "With K = 1 the result must look like the cloned policy, so the noise must come from a standard normal."
_h = np.asarray(best_of(_S, 64, lambda s, a: a, np.random.default_rng(5)), float) - _S
assert .95 < _h.mean() < 1.1, "With K = 64 and a critic that likes large values, the largest of the 64 draws should win."
_l = np.asarray(best_of(_S, 64, lambda s, a: -a, np.random.default_rng(6)), float) - _S
assert -1.35 < _l.mean() < -1.1, "With a critic that likes small values, the smallest of the 64 draws should win. Score with the critic you are given, and return the action it likes best."
`,after:'The critic\'s number grows with every K. The real reward grows too, and then falls. Out of 256 draws, a few land past the end of the tool, where the critic is wrong, and it chooses exactly those. K is a safety setting: pick it on the robot, not from the critic.'}};
