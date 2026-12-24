// Python exercises for Lecture 18. Each has: task, starter, solution, hint, check, wrong.
const r=String.raw;
export const labs={
likelihood:{title:'Estimate a likelihood by sampling',task:'Finish `log_lik`. Draw `M` hidden vectors from the prior, score the demo under each one, and return the log of the <b>average</b> of $p(x|z)$. The scores are tiny numbers, so work with logs until the last moment.',
hint:['A demo with d numbers has a likelihood that is a product over the d numbers, so its log is a sum. Then you need the log of an average, and that is different from the average of the logs.','To average exp(logp) safely, take out the biggest one first: top = logp.max(). Every exp(logp - top) is then between 0 and 1.','logp = (-0.5 * ((x - decode(z)) / S) ** 2 - np.log(S * np.sqrt(2 * np.pi))).sum(1). Then return top + np.log(np.mean(np.exp(logp - top))).'],
starter:r`import numpy as np

S = 0.15                                   # spread of p(x | z)
decode = lambda z: 0.75 * np.tanh(3 * z)   # the mean of p(x | z)

def log_lik(x, M, rng):
    """x: (d,) one demo with d waypoints. Estimate log p(x) from M prior draws."""
    z = rng.normal(size=(M, len(x)))       # M draws of d hidden numbers
    # TODO 1: logp = log p(x | z) for every draw, shape (M,)
    # TODO 2: return the log of the average of exp(logp), without underflow
    return 0.0

def exact(x):
    """The same thing with the integral done on a fine grid, one waypoint at a time."""
    z = np.linspace(-6, 6, 4001)
    p = np.exp(-0.5 * ((x[:, None] - decode(z)) / S) ** 2 - 0.5 * z ** 2) / (S * 2 * np.pi)
    return np.log(p.sum(1) * (z[1] - z[0])).sum()

side = np.random.default_rng(7).choice([-0.75, 0.75], size=30)
for d in [1, 2, 5, 10, 30]:
    x = side[:d]
    got = [log_lik(x, 1000, np.random.default_rng(s)) for s in range(5)]
    print(f"d={d:2d}   true log p(x) {exact(x):6.2f}   estimates:", " ".join(f"{g:7.2f}" for g in got))
`,
solution:[['    # TODO 1: logp = log p(x | z) for every draw, shape (M,)\n    # TODO 2: return the log of the average of exp(logp), without underflow\n    return 0.0','    logp = (-0.5 * ((x - decode(z)) / S) ** 2 - np.log(S * np.sqrt(2 * np.pi))).sum(1)\n    top = logp.max()\n    return top + np.log(np.mean(np.exp(logp - top)))']],
check:r`
import numpy as np
r = np.random.default_rng
a = log_lik(np.array([0.4]), 40000, r(1))
assert np.isfinite(a), "The result is not a finite number."
_z = r(1).normal(size=(40000, 1)); _l = (-0.5 * ((0.4 - decode(_z)) / S) ** 2 - np.log(S * np.sqrt(2 * np.pi))).sum(1)
assert abs(a - _l.mean()) > 1e-6, "You averaged the logs. The likelihood is the average of p(x|z), so average first and take the log after."
assert abs(a - np.log(np.exp(_l).sum())) > 1e-6, "You summed over the draws. Divide by M to get an average."
assert abs(a - np.mean(np.exp(_l))) > 1e-6, "This is p(x) itself. Return its log."
assert abs(a - (np.log(np.mean(np.exp(_l))) - _l.max())) > 1e-6, "One of two things is missing: the constant log(S * sqrt(2 pi)) in logp, or top. If you take top out before exp, add it back at the end."
assert abs(a - _l.max()) > 1e-6, "This is the score of the single best draw. Average over all draws."
assert abs(a - exact(np.array([0.4]))) < 0.05, f"For x = 0.4 and many draws, log p(x) should be about {exact(np.array([0.4])):.2f}. You got {a:.2f}. Check the bell curve formula, with log(S * sqrt(2 pi))."
b = log_lik(np.array([0.7, -0.7]), 40000, r(2)); w = exact(np.array([0.7, -0.7]))
assert abs(b - w) < 0.05, f"With two waypoints, log p(x) should be about {w:.2f}. You got {b:.2f}. Every waypoint must fit, so sum the logs over the waypoints of one draw (axis 1). Do not average them."
c = log_lik(np.full(3, 9.0), 1000, r(3))
assert np.isfinite(c), "For a demo that fits badly, exp(logp) becomes 0 and the log becomes -inf. Subtract the largest logp first."
`,
wrong:[[[').sum(1)\n    top',').mean(1)\n    top']],[['return top + np.log','return np.log']],[['return top + np.log(np.mean(np.exp(logp - top)))','return logp.mean()']],[['np.mean(np.exp(logp - top))','np.sum(np.exp(logp - top))']],[['return top + np.log(np.mean(np.exp(logp - top)))','return np.log(np.mean(np.exp(logp)))']]],
after:'With 1 or 2 hidden numbers the five estimates agree with the truth. At 10 they scatter, and at 30 they are far too low, because no draw came close. More draws will not save you. You need draws of z that fit this demo, and finding those is what q(z) is for in the next clip.'},

elbo:{title:'Compute the bound',task:'Write `elbo`, the lower bound $\\mathcal L=\\mathbb E_{z\\sim q}[\\log p(x|z)+\\log p(z)]+\\mathcal H(q)$ for $q=\\mathcal N(\\mu,\\sigma^2)$. The noise `eps` is given, so your samples from $q$ are `mu + sigma * eps`. The entropy of a bell curve is $\\tfrac12\\log(2\\pi e\\,\\sigma^2)$.',
hint:['Two parts: an average over samples from q, and an entropy that has a formula.','log_normal(x, mean, std) gives a log density. You need it once for x given z, and once for z under the prior N(0, 1).','z = mu + sigma * eps. Then fit = np.mean(log_normal(x, z**2 / 2, S) + log_normal(z, 0, 1)). Return fit plus the entropy.'],
starter:r`import numpy as np

S = 0.3    # camera noise. The peg leans by z ~ N(0, 1), its top drops by x = z**2 / 2 + noise

def log_normal(x, mean, std):
    return -0.5 * ((x - mean) / std) ** 2 - np.log(std * np.sqrt(2 * np.pi))

def elbo(x, mu, sigma, eps):
    """Lower bound on log p(x) for q = N(mu, sigma^2). eps: standard normal noise, shape (n,)."""
    # TODO: samples from q, the average of the two log terms, plus the entropy of q
    return 0.0

grid = np.linspace(-6, 6, 6001); dz = grid[1] - grid[0]
def truth(x, mu, sigma):
    """log p(x), and the KL from q to the true posterior, both on a fine grid."""
    joint = log_normal(x, grid ** 2 / 2, S) + log_normal(grid, 0, 1)
    logp = np.log(np.exp(joint).sum() * dz)
    logq = log_normal(grid, mu, sigma)
    return logp, (np.exp(logq) * (logq - (joint - logp))).sum() * dz

eps = np.random.default_rng(0).normal(size=200000)
print("   mu  sigma    bound      KL    bound + KL    log p(x)")
for mu, sigma in [(0.0, 1.0), (0.9, 0.4), (1.29, 0.23), (-1.29, 0.23), (1.29, 0.05)]:
    logp, kl = truth(1.0, mu, sigma)
    b = elbo(1.0, mu, sigma, eps)
    print(f"{mu:5.2f}  {sigma:4.2f}  {b:7.2f}  {kl:6.2f}  {b + kl:10.2f}  {logp:10.2f}")
`,
solution:[['    # TODO: samples from q, the average of the two log terms, plus the entropy of q\n    return 0.0','    z = mu + sigma * eps\n    fit = np.mean(log_normal(x, z ** 2 / 2, S) + log_normal(z, 0, 1))\n    return fit + 0.5 * np.log(2 * np.pi * np.e * sigma ** 2)']],
check:r`
import numpy as np
e_ = np.random.default_rng(5).normal(size=4000)
def ref_(x, m, s):
    z = m + s * e_
    a = np.mean(log_normal(x, z ** 2 / 2, S)); b = np.mean(log_normal(z, 0, 1)); h = 0.5 * np.log(2 * np.pi * np.e * s ** 2)
    return a, b, h
for x_, m_, s_ in [(1.0, 1.2, 0.3), (0.2, -0.5, 0.8), (1.5, 1.7, 0.15)]:
    g = float(elbo(x_, m_, s_, e_)); a, b, h = ref_(x_, m_, s_)
    assert abs(g - (a + b)) > 1e-6, "The entropy of q is missing."
    assert abs(g - (a + b - h)) > 1e-6, "The entropy has the wrong sign. A wider q should get a bonus."
    assert abs(g - (a + h)) > 1e-6, "log p(z) is missing. The bound uses log p(x|z) + log p(z)."
    assert abs(g - (b + h)) > 1e-6, "log p(x|z) is missing. Without it the bound does not look at the data."
    assert abs(g - (a + b + 0.5 * np.log(2 * np.pi * np.e * s_))) > 1e-6, "The entropy needs sigma squared inside the log."
    assert abs(g - (4000 * (a + b) + h)) > 1e-3, "You summed over the samples. Take their average."
    assert abs(g - (a + b + h)) < 1e-6, f"For x={x_}, mu={m_}, sigma={s_} the bound should be {a + b + h:.3f}, yours is {g:.3f}. Check that z = mu + sigma * eps and that the mean of x is z**2 / 2."
`,
wrong:[[['return fit + 0.5','return fit - 0.5']],[['np.e * sigma ** 2)','np.e * sigma)']],[['np.mean(log_normal(x','np.sum(log_normal(x']],[[' + log_normal(z, 0, 1))',')']],[['z = mu + sigma * eps','z = eps'],['fit + 0.5 * np.log(2 * np.pi * np.e * sigma ** 2)','fit + 0.5 * np.log(2 * np.pi * np.e)']]],
after:'The bound plus the KL gives log p(x) in every row, whatever q you pick. The two rows at 1.29 and −1.29 tie: one per hump, each about 0.73 short. The last row has the right center but is far too narrow, and it pays for that.'},

reparam:{title:'The gradient that goes through the sample',task:'Write `reparam_grad`. It returns the gradient of the bound with respect to $\\mu$ and $\\log\\sigma$, using $z=\\mu+\\sigma\\epsilon$. The bound is $\\mathbb E[r(z)]+\\mathcal H(q)$, and the entropy is $\\log\\sigma$ plus a constant. `r_slope(z)` gives you $r\'(z)$.',
hint:['Freeze the noise eps. Then z is an ordinary function of mu and sigma, and you can use the chain rule.','If mu grows by a little, z grows by the same amount. If log sigma grows by a little, z grows by sigma * eps times that amount. The entropy adds 1 to the second gradient.','slope = r_slope(mu + sigma * eps). Then return slope.mean(), (slope * sigma * eps).mean() + 1.'],
starter:r`import numpy as np

S = 0.3                                               # the leaning peg, x = 1
r = lambda z: -0.5 * ((1 - z**2 / 2) / S)**2 - 0.5 * z**2   # log p(x|z) + log p(z), up to a constant
r_slope = lambda z: (1 - z**2 / 2) * z / S**2 - z           # its derivative

def reparam_grad(mu, log_sigma, eps):
    """Gradient of the bound for mu and for log sigma, averaged over the noise eps."""
    sigma = np.exp(log_sigma)
    # TODO: move the noise through z = mu + sigma * eps, use the chain rule, average over eps
    return 0.0, 0.0

def height_grad(mu, log_sigma, eps):
    """The policy-gradient style estimate for mu: it only uses r(z)."""
    sigma = np.exp(log_sigma)
    return np.mean(r(mu + sigma * eps) * eps / sigma)

rng = np.random.default_rng(0)
one = np.array([[reparam_grad(0.6, np.log(0.23), e)[0], height_grad(0.6, np.log(0.23), e)] for e in rng.normal(size=(2000, 1))])
print("gradient for mu from ONE sample, 2000 repeats (exact value 4.34)")
print(f"   through the sample: {one[:,0].mean():5.2f} +- {one[:,0].std():5.2f}")
print(f"   height only:        {one[:,1].mean():5.2f} +- {one[:,1].std():5.2f}")

mu, ls = 0.6, np.log(0.6)
for step in range(400):                               # climb the bound with 4 samples per step
    g = reparam_grad(mu, ls, rng.normal(size=4))
    mu, ls = mu + 0.01 * np.clip(g[0], -10, 10), ls + 0.01 * np.clip(g[1], -10, 10)
print(f"after 400 steps: mu = {mu:.2f}, sigma = {np.exp(ls):.2f}   (best: 1.29 and 0.23)")
`,
solution:[['    # TODO: move the noise through z = mu + sigma * eps, use the chain rule, average over eps\n    return 0.0, 0.0','    slope = r_slope(mu + sigma * eps)\n    return slope.mean(), (slope * sigma * eps).mean() + 1']],
check:r`
import numpy as np
_e = np.random.default_rng(3).normal(size=50)
def _b(m, l): return np.mean(r(m + np.exp(l) * _e)) + l
for m, l in [(0.6, np.log(0.23)), (1.3, np.log(0.5)), (-0.9, np.log(1.4))]:
    g = reparam_grad(m, l, _e); h = 1e-5; s = np.exp(l)
    assert len(g) == 2, "Return two numbers: the gradient for mu and the gradient for log sigma."
    w = ((_b(m + h, l) - _b(m - h, l)) / (2 * h), (_b(m, l + h) - _b(m, l - h)) / (2 * h))
    assert abs(g[0] - w[0]) < 1e-3 * (1 + abs(w[0])), f"The gradient for mu is {g[0]:.3f}, nudging mu by a little gives {w[0]:.3f}. Take the average of r_slope at z = mu + sigma * eps."
    assert abs(g[1] - (w[1] - 1)) > 1e-3, "The gradient for log sigma misses the entropy. log sigma has slope 1."
    assert abs(g[1] - ((w[1] - 1) / s + 1)) > 1e-3 or abs(s - 1) < 1e-3, "That is the gradient for sigma. You step on log sigma, so there is one more factor sigma."
    assert abs(g[1] - w[1]) < 1e-3 * (1 + abs(w[1])), f"The gradient for log sigma is {g[1]:.3f}, nudging log sigma by a little gives {w[1]:.3f}. Average slope * sigma * eps over the samples, each with its own eps. The entropy then adds exactly 1."
`,
wrong:[[['.mean() + 1','.mean()']],[['slope * sigma * eps','slope * eps']],[['(slope * sigma * eps).mean()','slope.mean() * sigma']]],
after:'Both estimates are right on average, but one sample through z is about 16 times less noisy here. In PyTorch you never write these lines: sample eps, compute z = mu + sigma * eps, and call backward. (The clip in the loop only stops a few huge steps at the start, when q is still wide.)'},

vae:{title:'The VAE loss',task:'Finish `vae_loss`. For each demo add three things: the squared error divided by $2s^2$, the constant $\\log(s\\sqrt{2\\pi})$ per number in x, and the KL from $\\mathcal N(\\mu,\\sigma^2)$ to $\\mathcal N(0,1)$ summed over the hidden numbers: $\\sum_k\\tfrac12(\\mu_k^2+\\sigma_k^2-1)-\\log\\sigma_k$. Then average over the batch.',
hint:['Sum over the numbers inside one demo (axis 1). Average over demos (axis 0) only at the end.','You get log_sigma, so sigma squared is np.exp(2 * log_sigma).','rec = ((x - xhat)**2 / (2 * s**2) + np.log(s * np.sqrt(2 * np.pi))).sum(1). kl = (0.5 * (mu**2 + np.exp(2 * log_sigma) - 1) - log_sigma).sum(1). Return np.mean(rec + kl).'],
starter:r`import numpy as np

def vae_loss(x, xhat, mu, log_sigma, s):
    """x, xhat: (batch, 3). mu, log_sigma: (batch, 2). s: spread of the decoder.
    Returns one number: minus the bound, averaged over the batch."""
    # TODO: rec, one number per demo
    # TODO: kl, one number per demo
    return 0.0

# A decoder simple enough to know the truth: x = W z + noise, so x is Gaussian with covariance W W^T + s^2 I.
rng = np.random.default_rng(0)
W, s, n = np.array([[1.0, 0.0], [0.5, 0.8], [0.0, 0.3]]), 0.5, 4000
x = rng.normal(size=(n, 2)) @ W.T + s * rng.normal(size=(n, 3))
C = W @ W.T + s**2 * np.eye(3)
truth = np.mean(-0.5 * np.einsum("ni,ij,nj->n", x, np.linalg.inv(C), x) - 0.5 * np.linalg.slogdet(2 * np.pi * C)[1])
P = np.linalg.inv(np.eye(2) + W.T @ W / s**2)         # covariance of the true p(z | x)
best_mu = x @ W @ P / s**2                            # and its centre
def bound(mu, log_sigma):
    z = mu + np.exp(log_sigma) * rng.normal(size=mu.shape)
    return -np.mean(vae_loss(x, z @ W.T, mu, log_sigma, s))
print(f"true average log p(x)            {truth:7.3f}")
for name, m, l in [("the best diagonal encoder", best_mu, 0 * best_mu - 0.5 * np.log(np.diag(np.linalg.inv(P)))),
                   ("same centre, sigma = 1", best_mu, 0 * best_mu),
                   ("encoder that ignores x", 0 * best_mu, 0 * best_mu)]:
    print(f"bound with {name:25s} {bound(m, l):7.3f}")
`,
solution:[['    # TODO: rec, one number per demo\n    # TODO: kl, one number per demo\n    return 0.0','    rec = ((x - xhat) ** 2 / (2 * s ** 2) + np.log(s * np.sqrt(2 * np.pi))).sum(1)\n    kl = (0.5 * (mu ** 2 + np.exp(2 * log_sigma) - 1) - log_sigma).sum(1)\n    return np.mean(rec + kl)']],
check:r`
import numpy as np
_r = np.random.default_rng(4); _x, _y, _m, _l = _r.normal(size=(7, 3)), _r.normal(size=(7, 3)), _r.normal(size=(7, 2)), _r.normal(size=(7, 2)) * 0.5
z0 = np.zeros((7, 2)); c = 3 * np.log(0.3 * np.sqrt(2 * np.pi))
a = vae_loss(_x, _x, z0, z0, 0.3)
assert np.ndim(a) == 0, "Return one number: the average over the batch."
assert abs(a - c) < 1e-9, f"With a perfect copy and an encoder equal to the prior, only the constant is left: {c:.3f}. You got {a:.3f}. Sum over the 3 numbers in x, then average over the batch."
k = vae_loss(_x, _x, _m, _l, 0.3) - c; w = np.mean((0.5 * (_m**2 + np.exp(2 * _l) - 1) - _l).sum(1))
assert abs(k + w) > 1e-9, "The KL has the wrong sign. In a loss, being far from the prior costs something."
assert abs(k - np.mean((0.5 * (_m**2 + np.exp(_l) - 1) - _l).sum(1))) > 1e-9, "sigma squared is exp(2 * log_sigma), not exp(log_sigma)."
assert abs(k - w) < 1e-9, f"The KL part should be {w:.4f}, yours is {k:.4f}. Check 0.5 * (mu^2 + sigma^2 - 1) - log sigma, summed over the hidden numbers."
e = vae_loss(_x, _y, z0, z0, 0.3) - c; w = np.mean(((_x - _y)**2).sum(1)) / 0.18
assert abs(e - w) < 1e-9, f"The squared error part should be {w:.3f}, yours is {e:.3f}. Divide the squared error by 2 * s**2."
`,
wrong:[[['np.exp(2 * log_sigma)','np.exp(log_sigma)']],[['np.mean(rec + kl)','rec + kl']],[['np.mean(rec + kl)','np.mean(rec - kl)']],[['(2 * s ** 2)','2']],[['return np.mean(rec + kl)','return np.mean(rec) + np.mean(kl) / 2']]],
after:'The best encoder comes very close to the true value. A small gap is left, because this q treats the two hidden numbers as independent and the true answer has them slightly tied together. An encoder that is too wide or that ignores x gives a lower bound, never a higher one.'},

layer:{title:'What one denoising layer should copy',task:'A model with many layers of noise gets one KL term per layer. Its target is $q(a_{k-1}|a_k,a_0)$: where was the action one layer earlier, if you know the clean action $a_0$ and the noisy $a_k$? Write `target`, which returns the mean and the variance of that bell curve.',
hint:['Two bell curves both say something about a_{k-1}: one comes from a_0, the other from a_k. Multiply them. Precisions (1/variance) add up.','From a_0: mean sqrt(left[k-1]) * a0, variance 1 - left[k-1]. From a_k: since a_k = sqrt(keep) * a_{k-1} + noise, it says a_{k-1} is near ak / sqrt(keep), with precision keep / (1 - keep).','prec = keep / (1 - keep) + 1 / (1 - left[k-1]). var = 1 / prec. mean = var * (np.sqrt(keep) * ak / (1 - keep) + np.sqrt(left[k-1]) * a0 / (1 - left[k-1])).'],
starter:r`import numpy as np

# left[k]: share of the clean action still in a_k, so a_k = sqrt(left[k]) * a_0 + sqrt(1 - left[k]) * noise
left = np.array([1.0, 0.95, 0.8, 0.5, 0.2, 0.02])

def target(a0, ak, k):
    """Mean and variance of a_{k-1}, given the clean action a0 and the noisy a_k. Use it for k = 2 and up."""
    keep = left[k] / left[k - 1]          # one layer: a_k = sqrt(keep) * a_{k-1} + sqrt(1 - keep) * noise
    # TODO: combine what a0 says and what ak says about a_{k-1}
    return 0.0, 1.0

# Compare with brute force: simulate many noisy chains, keep those that pass through a_k = 0.3.
rng = np.random.default_rng(0); n = 1_000_000; a0 = 0.75
print(" k   simulated mean, sd    your mean, sd")
for k in range(2, 6):
    before = np.sqrt(left[k-1]) * a0 + np.sqrt(1 - left[k-1]) * rng.normal(size=n)
    keep = left[k] / left[k-1]
    after = np.sqrt(keep) * before + np.sqrt(1 - keep) * rng.normal(size=n)
    hit = before[np.abs(after - 0.3) < 0.01]
    m, v = target(a0, 0.3, k)
    print(f" {k}      {hit.mean():5.2f}  {hit.std():5.2f}          {m:5.2f}  {np.sqrt(v):5.2f}")
`,
solution:[['    # TODO: combine what a0 says and what ak says about a_{k-1}\n    return 0.0, 1.0','    prec = keep / (1 - keep) + 1 / (1 - left[k - 1])\n    mean = (np.sqrt(keep) * ak / (1 - keep) + np.sqrt(left[k - 1]) * a0 / (1 - left[k - 1])) / prec\n    return mean, 1 / prec']],
check:r`
import numpy as np
g_ = np.linspace(-8, 8, 160001)
for a0_, ak_, k_ in [(0.75, 0.3, 3), (-0.4, 1.1, 2), (1.5, -0.7, 5), (0.0, 0.9, 4)]:
    kp = left[k_] / left[k_-1]
    lw = -0.5 * (g_ - np.sqrt(left[k_-1]) * a0_)**2 / (1 - left[k_-1]) - 0.5 * (ak_ - np.sqrt(kp) * g_)**2 / (1 - kp)
    w = np.exp(lw - lw.max()); w /= w.sum(); m_ = (w * g_).sum(); v_ = (w * (g_ - m_)**2).sum()
    m, v = target(a0_, ak_, k_)
    assert v > 0, "The variance must be positive."
    assert abs(np.sqrt(v_) - v) > 1e-6, "Return the variance, not the standard deviation."
    assert abs(v - v_) < 1e-5, f"For k={k_} the variance should be {v_:.4f}, yours is {v:.4f}. Add the two precisions, then take 1 / that."
    assert abs(m - m_) < 1e-5, f"For a0={a0_}, ak={ak_}, k={k_} the mean should be {m_:.4f}, yours is {m:.4f}. Weight what each side says by its precision, and mind the square roots."
`,
wrong:[[['np.sqrt(keep) * ak / (1 - keep)','ak / (1 - keep)']],[['np.sqrt(left[k - 1]) * a0','a0']],[['return mean, 1 / prec','return mean, prec']]],
after:'Both columns agree. In training, the network sees a_k and k but not a_0, and gets a squared error to this mean. That is the KL between two bell curves with the same width. Asking it to predict the noise instead is the same task written differently.'},
};
