// Python exercises for Lecture 5. Each has: task, starter, solution, hint, check, wrong (mistakes the check must catch).
const r=String.raw;
export const labs={
place:{title:'The policy gradient for one action',task:'The policy picks a spot $a$ on the table from a Gaussian around $\\mu$ with width $\\sigma$. Write `policy_gradient`: the average over all runs of $\\nabla_\\mu\\log\\pi(a_i)$ times the reward $r_i$. For a Gaussian, $\\nabla_\\mu\\log\\pi(a)=(a-\\mu)/\\sigma^2$.',
hint:['Each run votes for a direction: from mu toward the spot it tried. The reward says how loud the vote is.','(A - mu) / sigma**2 has shape (N, 2) and R has shape (N,). Use R[:, None] so that each row gets its own reward.','return ((A - mu) / sigma**2 * R[:, None]).mean(axis=0)'],
starter:r`import numpy as np
import lab

TRAY = np.array([1.05, -0.35])
def reward(A):
    """1 on the tray, falling off smoothly with distance."""
    return np.exp(-((A - TRAY)**2).sum(1) / (2 * 1.05**2))

def policy_gradient(A, R, mu, sigma):
    """A: (N,2) spots, R: (N,) rewards. Return the gradient for mu, (2,)."""
    # TODO: average of (gradient of log pi) times (reward)
    return np.zeros(2)

rng = np.random.default_rng(0)
mu, sigma, path = np.array([-0.95, 0.6]), 0.5, []
for i in range(41):
    A = mu + sigma * rng.normal(size=(50, 2))      # 50 runs
    R = reward(A)
    path.append(mu.copy())
    if i % 10 == 0:
        print(f"step {i:2d}   mu = {mu.round(2)}   average reward = {R.mean():.2f}")
    mu = mu + 1.0 * policy_gradient(A, R, mu, sigma)

t = np.linspace(0, 6.3, 30)
lab.show(TRAY + 0.12 * np.column_stack([np.cos(t), np.sin(t)]), "yellow")
lab.show(np.array(path), "red")
`,
solution:[['    return np.zeros(2)','    return ((A - mu) / sigma**2 * R[:, None]).mean(axis=0)']],
wrong:[[['/ sigma**2 * R','* R']],[['(A - mu)','(mu - A)']],[[').mean(axis=0)',').sum(axis=0)']],[['* R[:, None]','']]],
check:r`
import numpy as np
r = np.random.default_rng(3); A_ = r.normal(size=(40, 2)); R_ = r.normal(size=40); m_ = np.array([0.3, -0.2])
want = ((A_ - m_) / 0.7**2 * R_[:, None]).mean(0); got = np.asarray(policy_gradient(A_, R_, m_, 0.7), float)
assert got.shape == (2,), f"The gradient should have shape (2,), yours is {got.shape}."
assert np.abs(got).max() > 0, "The gradient is still zero."
assert not np.allclose(got, -want), "The sign is flipped. A rewarded spot should pull mu toward itself."
assert not np.allclose(got, want * 40), "Average over the runs instead of summing, or the step size depends on N."
assert not np.allclose(got, want * 0.7**2), "The division by sigma**2 is missing."
assert not np.allclose(got, want * 0.7), "Divide by sigma squared, not by sigma."
assert np.allclose(got, want), "Not the average of (a - mu) / sigma**2 times the reward yet."
`,after:'You never told the update what the reward formula is, only the scores. Now make `reward` 1 inside 0.5 of the tray and 0 elsewhere. From this start nearly every score is 0, so the gradient is 0 too and `mu` stays put.'},

reinforce:{title:'REINFORCE over whole runs',task:'Now a run has $T$ steps. The policy is $a_t=\\theta s_t+\\sigma\\cdot\\text{noise}$, so $\\nabla_\\theta\\log\\pi_\\theta(a_t|s_t)=(a_t-\\theta s_t)\\,s_t/\\sigma^2$. Write `reinforce`: for each run, the <b>sum</b> of these gradients times the <b>sum</b> of the rewards. Then average over runs.',
hint:['Two sums per run, then one product per run. Do not multiply step by step.','With arrays of shape (N, T), .sum(axis=1) adds up over the steps of each run and gives shape (N,).','g = ((A - theta * S) * S / sigma**2).sum(axis=1). Then return (g * R.sum(axis=1)).mean()'],
starter:r`import numpy as np

SIGMA, T = 0.3, 5

def run(theta, N, rng):
    """N runs. s: distance to the line. Each step costs s**2 + 0.1 a**2."""
    s, S, A, R = np.full(N, 1.0), [], [], []
    for t in range(T):
        a = theta * s + SIGMA * rng.normal(size=N)
        S.append(s); A.append(a); R.append(-s**2 - 0.1 * a**2)
        s = s + a
    return np.array(S).T, np.array(A).T, np.array(R).T      # each (N, T)

def reinforce(S, A, R, theta, sigma):
    """Return the policy gradient estimate, one number."""
    # TODO: (sum of grad log pi) * (sum of rewards), averaged over runs
    return 0.0

# The true slope, by brute force: nudge theta and look at the average return
J = lambda th: run(th, 200000, np.random.default_rng(1))[2].sum(1).mean()
theta = -0.4
print(f"true gradient: {(J(theta + 0.01) - J(theta - 0.01)) / 0.02:.2f}")

rng = np.random.default_rng(0)
for N in [10, 100, 10000]:
    g = [reinforce(*run(theta, N, rng), theta, SIGMA) for _ in range(30)]
    print(f"N = {N:5d}   average estimate {np.mean(g):6.2f}   spread {np.std(g):5.2f}")
`,
solution:[['    return 0.0','    g = ((A - theta * S) * S / sigma**2).sum(axis=1)\n    return (g * R.sum(axis=1)).mean()']],
wrong:[[['(g * R.sum(axis=1)).mean()','(((A - theta * S) * S / sigma**2) * R).sum(axis=1).mean()']],[['(A - theta * S) * S /','(A - theta * S) /']],[['(g * R.sum(axis=1)).mean()','g.mean() * R.sum(axis=1).mean()']]],
check:r`
import numpy as np
r = np.random.default_rng(5); S_, A_, R_ = r.normal(size=(3, 30, 6))
z = (A_ - 0.4 * S_) * S_ / 0.5**2; want = (z.sum(1) * R_.sum(1)).mean(); got = reinforce(S_, A_, R_, 0.4, 0.5)
assert np.ndim(got) == 0, "Return one number: average over the runs at the end."
assert got != 0, "The estimate is still zero."
assert not np.isclose(got, (z * R_).sum(1).mean()), "You multiplied each step by its own reward only. An action must also get credit for later rewards."
assert not np.isclose(got, z.sum(1).mean() * R_.sum(1).mean()), "You averaged both parts first. Multiply inside each run, then average."
assert not np.isclose(got, want * 30), "Average over the runs instead of adding them up."
assert not np.isclose(got, -want), "The sign is flipped. It is (a - theta * s), the action minus the mean."
assert not np.isclose(got, want * 0.5**2), "The division by sigma**2 is missing."
assert not np.isclose(got, (z * np.cumsum(R_[:, ::-1], axis=1)[:, ::-1]).sum(1).mean()), "That is reward-to-go: right on average and less noisy, but it is the next exercise. Here every action gets the whole sum of rewards."
assert np.isclose(got, want), "Not (sum of grad log pi) times (sum of rewards), averaged over runs, yet. Did you keep the factor s?"
`,after:'The average is right for every N, which is what unbiased means. But look at the spread for N = 10: one estimate is often further off than the gradient is long. The dynamics `s = s + a` never appear in your function.'},

credit:{title:'Reward-to-go and a baseline',task:'Write `credit(R)`. For each run $i$ and step $t$, add up the rewards from step $t$ to the end. Then subtract the average of that over the runs, separately for every step.',
hint:['Two operations: a running sum from the back, and a mean over the runs (axis 0).','np.cumsum adds from the front. Flip the steps, cumsum, flip back: x[:, ::-1].','Q = np.cumsum(R[:, ::-1], axis=1)[:, ::-1]. Then return Q - Q.mean(axis=0)'],
starter:r`import numpy as np

SIGMA, T, THETA = 0.3, 10, -0.4

def run(N, rng):
    s, G, R = np.full(N, 1.0), [], []
    for t in range(T):
        noise = SIGMA * rng.normal(size=N)
        a = THETA * s + noise
        G.append(noise * s / SIGMA**2)           # grad log pi at this step
        R.append(-s**2 - 0.1 * a**2)
        s = s + a
    return np.array(G).T, np.array(R).T          # each (N, T)

def credit(R):
    """R: (N,T) rewards. Return (N,T): reward-to-go minus its average over runs."""
    # TODO: replace the total reward of the run with something less noisy
    return np.repeat(R.sum(axis=1, keepdims=True), R.shape[1], axis=1)

rng = np.random.default_rng(0)
plain, yours = [], []
for _ in range(2000):                            # 2000 separate batches of 20 runs
    G, R = run(20, rng)
    plain.append((G * R.sum(axis=1, keepdims=True)).sum(1).mean())
    yours.append((G * credit(R)).sum(1).mean())
print(f"total reward:  average {np.mean(plain):6.2f}   variance {np.var(plain):5.2f}")
print(f"your credit:   average {np.mean(yours):6.2f}   variance {np.var(yours):5.2f}")
`,
solution:[['    return np.repeat(R.sum(axis=1, keepdims=True), R.shape[1], axis=1)','    Q = np.cumsum(R[:, ::-1], axis=1)[:, ::-1]\n    return Q - Q.mean(axis=0)']],
wrong:[[['np.cumsum(R[:, ::-1], axis=1)[:, ::-1]','np.cumsum(R, axis=1)']],[['Q - Q.mean(axis=0)','Q']],[['Q.mean(axis=0)','Q.mean()']],[['Q.mean(axis=0)','Q.mean(axis=1, keepdims=True)']]],
check:r`
import numpy as np
r = np.random.default_rng(2); R_ = r.normal(size=(6, 4)) + 1; Q_ = np.array([[R_[i, t:].sum() for t in range(4)] for i in range(6)])
got = np.asarray(credit(R_.copy()), float)
assert got.shape == (6, 4), f"credit(R) should have shape (N, T) = (6, 4), yours is {got.shape}."
assert not np.allclose(got, Q_), "That is the reward-to-go. Now subtract its average over the runs."
P_ = np.cumsum(R_, axis=1)
assert not np.allclose(got, P_ - P_.mean(0)), "You summed the rewards up to step t. Sum from step t to the end."
assert not np.allclose(got, (Q_ - Q_.mean(0))[:, ::-1]), "The steps are still in reverse order. Flip them back at the end."
assert not np.allclose(got, Q_[:, :1] - Q_[:, :1].mean()), "The baseline is right, but every step still gets the total of the whole run. Step t only gets the rewards from step t on."
assert np.allclose(got.mean(0), 0), "The average over runs should be 0 at every step. Use one baseline per step: mean over axis 0."
assert np.allclose(got, Q_ - Q_.mean(0)), "Not reward-to-go minus its average per step yet."
`,after:'The average moves only a little, but the variance falls by a factor of about 6. Part of the small change has a cause: the baseline comes from the same 20 runs, which shrinks the estimate by a factor 1 − 1/20. That changes the length a bit and not the direction, so nobody minds. The rest is chance.'},

weights:{title:'Importance weights along a run',task:'You recorded runs with an old policy. Write `step_weights`: for each run and step, the product of the ratios $\\pi_{new}/\\pi_{old}$ from the first step <b>up to and including</b> step $t$. You get log-probabilities, so add first and take the exponential at the end.',
hint:['A product of ratios is the exponential of a sum of log differences.','log_new - log_old is the log ratio of one step. np.cumsum(..., axis=1) adds up over the steps so far.','return np.exp(np.cumsum(log_new - log_old, axis=1))'],
starter:r`import numpy as np

def step_weights(log_new, log_old):
    """Both (N,T). Return (N,T): product of new/old ratios for steps 0..t."""
    # TODO
    return np.ones_like(log_new)

def worth(w):
    """How many equally weighted runs these N weights are worth."""
    return w.sum()**2 / (w**2).sum()

rng = np.random.default_rng(0)
N, T, sigma = 1000, 30, 0.1
A = sigma * rng.normal(size=(N, T))                      # old policy: mean 0
logp = lambda mean: -(A - mean)**2 / (2 * sigma**2)      # constant left out
for shift in [0.01, 0.03, 0.06]:                         # new policy's mean
    W = step_weights(logp(shift), logp(0.0))
    print(f"shift {shift:.2f}   1000 runs are worth", "  ".join(f"{worth(W[:, t]):4.0f} at step {t+1}" for t in [0, 9, 29]))
`,
solution:[['    return np.ones_like(log_new)','    return np.exp(np.cumsum(log_new - log_old, axis=1))']],
wrong:[[['np.cumsum(log_new - log_old, axis=1)','log_new - log_old']],[['log_new - log_old','log_old - log_new']],[['np.cumsum(log_new - log_old, axis=1)','np.repeat((log_new - log_old).sum(axis=1, keepdims=True), log_new.shape[1], axis=1)']],[['axis=1','axis=0']]],
check:r`
import numpy as np
r = np.random.default_rng(4); a_, b_ = 0.3 * r.normal(size=(2, 5, 7)); d_ = a_ - b_
want = np.array([[np.prod(np.exp(d_[i, :t + 1])) for t in range(7)] for i in range(5)]); got = np.asarray(step_weights(a_, b_), float)
assert got.shape == (5, 7), f"The weights should have shape (N, T) = (5, 7), yours is {got.shape}."
assert not np.allclose(got, 1), "All weights are still 1."
assert not np.allclose(got, np.exp(d_)), "That is the ratio of step t alone. Multiply it with all earlier ratios of the same run."
assert not np.allclose(got, 1 / want), "The ratio is upside down. It is new over old, because the data came from the old policy."
assert not np.allclose(got, want[:, -1:]), "You used the whole run for every step. Step t only needs the ratios up to t."
assert not np.allclose(got, np.log(want)), "That is the log of the weight. Take the exponential at the end."
assert not np.allclose(got[:, 1:], want[:, :-1]), "Step t's own ratio is missing. The product runs up to and including step t."
assert np.allclose(got, want), "Not the running product over the steps (axis 1) yet."
`,after:'A shift of 0.06 is only 0.6 of the policy width. Even so, by step 30 a thousand runs are worth only a handful. This is why plain policy gradients throw the data away after each update, and why methods that do reuse it keep the new policy close.'},

surrogate:{title:'The pseudo-loss',task:'Write `pseudo_loss(logits, a, q)` as you would for an autodiff library: minus the average of $\\hat q_i\\log\\pi_\\theta(a_i)$, where $\\pi_\\theta$ is a softmax over the logits. The numeric gradient below plays the part of `loss.backward()`.',
hint:['It is the cross-entropy loss you know from classification, with a weight on every example.','log softmax = logits - log(sum(exp(logits))). Subtract the largest logit first so exp cannot overflow. Then pick entry a[i] from row i.','z = logits - logits.max(1, keepdims=True); logp = z - np.log(np.exp(z).sum(1, keepdims=True)); return -(q * logp[np.arange(len(a)), a]).mean()'],
starter:r`import numpy as np

WORKS = np.array([0.35, 0.55, 0.85, 0.60, 0.25])   # success rate of each bin

def pseudo_loss(logits, a, q):
    """logits: (N,K), a: (N,) chosen bins, q: (N,) weights. Return one number."""
    # TODO: weighted negative log-likelihood
    return 0.0

def backward(theta, a, q, h=1e-5):
    """Numeric gradient of the loss. Every row of logits is the same theta here."""
    f = lambda th: pseudo_loss(np.tile(th, (len(a), 1)), a, q)
    return np.array([(f(theta + h * e) - f(theta - h * e)) / (2 * h) for e in np.eye(len(theta))])

rng = np.random.default_rng(0)
theta = np.zeros(5)
for i in range(81):
    p = np.exp(theta - theta.max()); p /= p.sum()
    a = rng.choice(5, size=30, p=p)
    r = (rng.random(30) < WORKS[a]).astype(float)
    q = (r - r.mean()) / (r.std() + 1e-8)          # plain numbers, no gradient
    if i % 20 == 0:
        print(f"step {i:2d}   success {p @ WORKS:.2f}   loss {pseudo_loss(np.tile(theta, (30, 1)), a, q):6.3f}   p = {p.round(2)}")
    theta = theta - 1.0 * backward(theta, a, q)
`,
solution:[['    return 0.0','    z = logits - logits.max(axis=1, keepdims=True)\n    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))\n    return -(q * logp[np.arange(len(a)), a]).mean()']],
wrong:[[['return -(q','return (q']],[['* logp[np.arange(len(a)), a]','* np.exp(logp[np.arange(len(a)), a])']],[['(q * logp[np.arange(len(a)), a]).mean()','logp[np.arange(len(a)), a].mean() * q.mean()']],[['z = logits - logits.max(axis=1, keepdims=True)','z = logits']]],
check:r`
import numpy as np
r = np.random.default_rng(6); L_ = r.normal(size=(8, 4)); a_ = r.integers(0, 4, 8); q_ = r.normal(size=8) + 0.5
lp = L_ - np.log(np.exp(L_).sum(1, keepdims=True)); lp = lp[np.arange(8), a_]; want = -(q_ * lp).mean(); got = pseudo_loss(L_, a_, q_)
assert np.ndim(got) == 0 and got != 0, "Return one number, the (nonzero) loss."
assert not np.isclose(got, -want), "The sign is flipped. Optimisers minimise, so the loss needs a minus."
assert not np.isclose(got, -(q_ * np.exp(lp)).mean()), "You used the probability. The policy gradient needs its logarithm."
assert not np.isclose(got, -lp.mean() * q_.mean()), "Each example needs its own weight. Multiply before you average."
assert not np.isclose(got, want * 8), "Average over the examples instead of adding them up."
assert not np.isclose(got, -lp.mean()), "The weights q are missing. Without them you would imitate every pick, good or bad."
assert not np.isclose(got, -(q_ * L_[np.arange(8), a_]).mean()), "You used the raw logits. Turn them into log-probabilities first: subtract log(sum(exp(logits))) in each row."
assert np.isclose(got, want), "Not minus the average of q times log pi(a) yet."
big = pseudo_loss(np.array([[1000.0, 0.0], [0.0, 1000.0]]), np.array([0, 1]), np.ones(2))
assert np.isfinite(big), "Large logits overflow. Subtract the largest logit of each row before you take exp."
`,after:'Success goes up steadily while the loss just wobbles around. With normalised weights, the loss tells you nothing about how good the policy is. In PyTorch this is `loss = -(dist.log_prob(a) * q.detach()).mean()`, and `loss.backward()` replaces our numeric gradient.'},

natural:{title:'A natural gradient step',task:'Write `natural_step`. Estimate the Fisher matrix $F$ as the average outer product of the scores $\\nabla_\\theta\\log\\pi$. Solve $Fx=g$. Then scale $x$ so that $\\tfrac12\\,\\Delta^\\top F\\Delta=\\epsilon$.',
hint:['Three lines: build F, solve, rescale.','F = scores.T @ scores / N. Use np.linalg.solve(F, g) for x. If Δ = c x, then ½ΔᵀFΔ = ½c² xᵀg.','x = np.linalg.solve(F, g); return np.sqrt(2 * eps / (x @ g)) * x'],
starter:r`import numpy as np

def scores_of(theta, N, rng):
    """theta = (mean, width). Return (N,2): grad log pi for N actions."""
    m, s = theta
    e = rng.normal(size=N)
    return np.column_stack([e / s, (e**2 - 1) / s])

def natural_step(scores, g, eps):
    """scores: (N,d), g: (d,) policy gradient. Return the step, shape (d,)."""
    # TODO: Fisher matrix, solve, rescale so the KL is about eps
    return 0.1 * g / np.linalg.norm(g)              # plain step of fixed length

def kl(old, new):
    (m0, s0), (m1, s1) = old, new                   # KL(new || old) for two Gaussians
    return np.log(s0 / s1) + (s1**2 + (m1 - m0)**2) / (2 * s0**2) - 0.5

rng = np.random.default_rng(0)
g = np.array([1.0, -0.5])                           # mean up, width down
for width in [2.0, 1.0, 0.5, 0.2]:
    theta = np.array([0.0, width])
    d = natural_step(scores_of(theta, 5000, rng), g, eps=0.01)
    print(f"width {width:.1f}   step {d.round(3)}   KL {kl(theta, theta + d):.4f}")
`,
solution:[['    return 0.1 * g / np.linalg.norm(g)              # plain step of fixed length','    F = scores.T @ scores / len(scores)\n    x = np.linalg.solve(F, g)\n    return np.sqrt(2 * eps / (x @ g)) * x']],
wrong:[[['x = np.linalg.solve(F, g)','x = g']],[['np.sqrt(2 * eps / (x @ g)) * x','eps * x']],[['scores.T @ scores / len(scores)','scores.T @ scores']],[['2 * eps / (x @ g)','eps / (x @ g)']]],
check:r`
import numpy as np
r = np.random.default_rng(8); Z_ = r.normal(size=(300, 3)) @ np.array([[1, .4, 0], [0, 2, .3], [0, 0, .2]]); g_ = np.array([1.0, -2.0, 0.5])
F_ = Z_.T @ Z_ / 300; x_ = np.linalg.solve(F_, g_); d = np.asarray(natural_step(Z_, g_, 0.02), float)
assert d.shape == (3,), f"The step should have shape (3,), yours is {d.shape}."
c = d @ x_ / np.linalg.norm(d) / np.linalg.norm(x_)
assert c > 0.9999, "The direction is off. It should be the solution x of F x = g, not g itself."
q = 0.5 * d @ F_ @ d
assert abs(q - 0.02) < 1e-6, f"Half of step' F step should equal eps = 0.02, yours is {q:.5f}. Check the division by N in F, and the scaling."
`,after:'The KL is now about 0.01 for every width, while the plain step of fixed length went from harmless at width 2 to a big jump at width 0.2. With millions of weights you cannot build F. Then you solve Fx = g with conjugate gradient, which only needs products of F with a vector.'},

luck:{title:'A baseline that knows the start',task:'Some runs start easy and some start hard. `D` is how deep the part sits in the box at the start. Write `advantages`: fit the return $R$ from $D$ by least squares with features $1, D, D^2$, subtract the prediction, then divide by the standard deviation of what is left.',
hint:['The prediction says how well a run from this start usually goes. What is left is better or worse than usual.','X = np.column_stack([np.ones_like(D), D, D**2]) and np.linalg.lstsq(X, R, rcond=None)[0] give the fit.','adv = R - X @ np.linalg.lstsq(X, R, rcond=None)[0]; return adv / (adv.std() + 1e-8)'],
starter:r`import numpy as np

def runs(N, rng):
    """D: depth of the part, good: was it the better grip? R: return."""
    D = rng.random(N)
    good = rng.random(N) < 0.5
    R = 10 - 12 * D**2 + 1.0 * good + 0.5 * rng.normal(size=N)
    return D, good, R

def advantages(D, R):
    """Return (N,): better or worse than expected for this start, spread 1."""
    # TODO: use the start D as well
    adv = R - R.mean()
    return adv / (adv.std() + 1e-8)

rng = np.random.default_rng(0)
D, good, R = runs(100000, rng)
adv = advantages(D, R)
print(f"good grips with a positive weight: {np.mean(adv[good] > 0):.0%}   bad grips with a positive weight: {np.mean(adv[~good] > 0):.0%}")

wrong = 0
for _ in range(2000):                                   # batches of 10 runs
    D, good, R = runs(10, rng)
    push = np.where(good, 0.5, -0.5) * advantages(D, R)  # > 0 is right
    wrong += push.mean() <= 0
print(f"batches of 10 that push the wrong way: {wrong / 2000:.0%}")
`,
solution:[['    adv = R - R.mean()','    X = np.column_stack([np.ones_like(D), D, D**2])\n    adv = R - X @ np.linalg.lstsq(X, R, rcond=None)[0]']],
wrong:[[['adv = R - X @ np.linalg.lstsq(X, R, rcond=None)[0]','adv = R - R.mean()']],[['return adv / (adv.std() + 1e-8)','return adv']],[['np.column_stack([np.ones_like(D), D, D**2])','np.column_stack([D, D**2])']]],
check:r`
import numpy as np
r = np.random.default_rng(9); D_ = r.random(60); R_ = 5 - 7 * D_ + 3 * D_**2 + r.normal(size=60)
X_ = np.column_stack([np.ones(60), D_, D_**2]); e_ = R_ - X_ @ np.linalg.lstsq(X_, R_, rcond=None)[0]; got = np.asarray(advantages(D_, R_), float)
assert got.shape == (60,), f"advantages should have shape (N,), yours is {got.shape}."
m_ = R_ - R_.mean()
assert not np.allclose(got, m_ / m_.std(), atol=1e-4), "This still uses one average for all starts. Fit R from D first."
assert not np.allclose(got, e_), "Divide by the standard deviation at the end."
assert not np.allclose(got, -e_ / e_.std(), atol=1e-4), "The sign is flipped. Better than expected should be positive: R minus the prediction."
assert np.allclose(got, e_ / e_.std(), atol=1e-4), "Not the scaled leftovers of the fit on 1, D and D**2 yet. Did you keep the column of ones?"
`,after:'With one average, the weights mostly say how deep the part was. With the fitted baseline they mostly say which grip was better, and far fewer batches push the wrong way. A network that predicts the return from the state does the same job for harder problems.'}
};
