// Python exercises for Lecture 19. Each has: task, starter, solution, hint, check, wrong.
const r=String.raw;
export const labs={
paths:{title:'How likely is each path?',task:'Finish `path_probs`. Give every candidate path the probability $p(\\tau|\\mathcal O_{1:T})\\propto p(\\tau)\\exp\\big(w\\sum_t r_t\\big)$. The rewards can add up to −2000, so work with logs.',
hint:['The log of the thing on the right is a sum of two terms: the log prior and w times the summed reward.','Before you call exp, subtract the largest log. That changes nothing after you divide by the sum.','logp = log_prior + w * rewards.sum(1), then p = np.exp(logp - logp.max()), then return p / p.sum().'],
starter:r`import numpy as np
import lab

T = 20
x = np.linspace(-1.6, 1.6, T + 1)
t = np.linspace(0, 1, T + 1)
wobble = 0.12 * np.random.default_rng(3).normal(size=T + 1); wobble[[0, -1]] = 0
paths = {  # sideways position z at every step
    "straight":          0 * t,
    "wide in the middle": 0.45 * np.sin(np.pi * t),
    "shaky":             wobble,
    "misses the goal":   0.45 * np.clip(2 * t - 1, 0, 1),
}

def step_rewards(z):
    """Reward of every step: sideways moves cost a little,
    a miss at the end costs a lot."""
    r = -3.0 * np.diff(z) ** 2
    r[-1] -= 40.0 * z[-1] ** 2
    return r

def path_probs(rewards, log_prior, w=1.0):
    """rewards: (paths, steps). log_prior: (paths,) log p(tau).
    Returns the probability of every path."""
    # TODO
    return np.ones(len(rewards)) / len(rewards)

R = np.array([step_rewards(z) for z in paths.values()])
flat = np.zeros(len(R))  # all four paths are equally possible for the arm
print("reward scale w      " + "".join(f"{w:>9}" for w in [0, 0.2, 1, 5, 50]))
P = np.array([path_probs(R, flat, w) for w in [0, 0.2, 1, 5, 50]])
for name, row in zip(paths, P.T):
    print(f"{name:20s}" + "".join(f"{100 * p:8.1f}%" for p in row))
for z, p in zip(paths.values(), P[2]):
    lab.show(np.stack([x, z], 1), "red" if p > 0.15 else "black")
`,
solution:[['    # TODO\n    return np.ones(len(rewards)) / len(rewards)','    logp = log_prior + w * rewards.sum(1)\n    p = np.exp(logp - logp.max())\n    return p / p.sum()']],
check:r`
import numpy as np
g = np.random.default_rng(0)
a = path_probs(np.array([[-1.0, -1.0], [-0.5, 0.0]]), np.zeros(2), 1.0)
assert abs(np.sum(a) - 1) < 1e-9, f"The probabilities must add up to 1. Yours add up to {np.sum(a):.3f}."
assert abs(a[1] / a[0] - np.exp(1.5)) < 1e-6, f"Path 2 earns 1.5 more reward in total, so it should be exp(1.5) = 4.48 times as likely. Yours: {a[1] / a[0]:.2f} times. Sum the rewards over the steps, do not average them."
b = path_probs(np.zeros((2, 3)), np.log([0.9, 0.1]), 1.0)
assert abs(b[0] - 0.9) < 1e-6, f"With no reward, p(tau | O) is just p(tau): 0.90 here. You got {b[0]:.2f}. The log prior is missing."
c = path_probs(np.array([[-1.0], [-2.0]]), np.zeros(2), 3.0)
assert abs(c[0] / c[1] - np.exp(3)) < 1e-5, "The reward scale w multiplies the summed reward."
d = path_probs(np.array([[-2000.0], [-2001.0], [-2010.0]]), np.zeros(3), 1.0)
assert np.all(np.isfinite(d)) and abs(d[0] / d[1] - np.exp(1)) < 1e-6, "With rewards around -2000 every exp(...) becomes 0 and you divide 0 by 0. Subtract the largest log first."
q = g.normal(size=(6, 4)); lp = np.log(g.dirichlet(np.ones(6))); w_ = lp + 0.7 * q.sum(1); w_ = np.exp(w_ - w_.max()); w_ /= w_.sum()
assert np.allclose(path_probs(q, lp, 0.7), w_), "The numbers are off on random rewards."
`,
wrong:[[['log_prior + w * rewards.sum(1)','w * rewards.sum(1)']],[['np.exp(logp - logp.max())','np.exp(logp)']],[['rewards.sum(1)','rewards.mean(1)']]],
after:'At w = 0 all four paths are equal. At w = 1 the wide path is still nearly as likely as the straight one, and the miss is out. At w = 50 only the straight path is left, which is ordinary optimal control. If someone gives you demos, the opposite question is: which rewards make exactly these paths likely? That is inverse RL.'},

messages:{title:'Pass the messages backward',task:'Finish `backward`. For every step compute $\\beta_t(s,a)=p(\\mathcal O_t|s,a)\\,\\mathbb E_{s\'}[\\beta_{t+1}(s\')]$ and $\\beta_t(s)=\\mathbb E_{a\\sim p(a|s)}[\\beta_t(s,a)]$, with $p(\\mathcal O_t|s,a)=e^{r}$ and an even prior over actions. Then read off the policy.',
hint:['Go through t from the last step to the first. After the last step nothing can go wrong, so the message there is 1 for every state.','P @ b, with b of shape (S,), gives the expected message after every (s, a) pair, shape (S, A).','Inside the loop: Q = np.exp(r[t]) * (P @ b); b = Q.mean(1); beta[t] = b; pi[t] = Q / Q.sum(1, keepdims=True).'],
starter:r`import numpy as np

# Five positions in a row. The part has to end at position 4.
# Actions: left, stay, right.
S, A, T = 5, 3, 6
P = np.zeros((S, A, S))                       # P[s, a, s2]: chance to land in s2
for s in range(S):
    for a, d in enumerate([-1, 0, 1]):
        P[s, a, min(max(s + d, 0), S - 1)] += 1.0
r = np.zeros((T, S, A))
r[:, :, [0, 2]] -= 0.3                        # moving costs a little
# at the last step: distance to the goal, squared
r[-1] -= 2.0 * (np.arange(S)[:, None] - 4) ** 2

def backward(r, P):
    """r: (T, S, A) rewards, all <= 0.
    Returns beta (T, S) and the policy (T, S, A)."""
    T, S, A = r.shape
    beta, pi, b = np.zeros((T, S)), np.zeros((T, S, A)), np.ones(S)
    for t in reversed(range(T)):
        # TODO: beta_t(s, a), then beta_t(s), then the policy
        pi[t] = 1 / A
    return beta, pi

beta, pi = backward(r, P)
print("beta_t(s), one row per position, time goes to the right")
print(np.round(beta.T, 3))
print("\nchance to move right")
print(np.round(pi[:, :, 2].T, 2))
`,
solution:[['        # TODO: beta_t(s, a), then beta_t(s), then the policy\n        pi[t] = 1 / A','        Q = np.exp(r[t]) * (P @ b)\n        b = Q.mean(1)\n        beta[t] = b\n        pi[t] = Q / Q.sum(1, keepdims=True)']],
check:r`
import numpy as np, itertools
g = np.random.default_rng(1)
r_ = -g.random((3, 4, 2)) * 2; P_ = g.dirichlet(np.ones(4) * 0.5, size=(4, 2))
be, p_ = backward(r_, P_)
assert np.asarray(be).shape == (3, 4) and np.asarray(p_).shape == (3, 4, 2), "Return beta of shape (T, S) and the policy of shape (T, S, A)."
last = np.exp(r_[2]).mean(1)
assert not np.allclose(be[2], np.exp(r_[2]).sum(1)), "Take the average over the actions, not the sum. The prior p(a|s) gives each action 1/A."
assert np.allclose(be[2], last), f"At the last step beta(s) is the average of exp(r) over the actions. Expected {np.round(last, 3)}, you got {np.round(be[2], 3)}."
# brute force: every action sequence and every way the world can go
def all_(s, t):
    return 1.0 if t == 3 else sum(0.5 * np.exp(r_[t, s, a]) * sum(P_[s, a, k] * all_(k, t + 1) for k in range(4)) for a in range(2))
want = np.array([all_(s, 0) for s in range(4)])
assert np.allclose(be[0], want), f"At the first step beta should be {np.round(want, 3)} (from adding up every possible future). You got {np.round(be[0], 3)}. Does each step use the message of the step after it, and its own reward?"
assert np.allclose(np.sum(p_, 2), 1), "The policy must add up to 1 over the actions."
f = np.array([[0.5 * np.exp(r_[0, s, a]) * sum(P_[s, a, k] * all_(k, 1) for k in range(4)) for a in range(2)] for s in range(4)]) / want[:, None]
assert np.allclose(p_[0], f), "The policy is beta_t(s, a) divided by its sum over the actions."
`,
wrong:[[['b = Q.mean(1)','b = Q.sum(1)']],[['np.exp(r[t]) * (P @ b)','(P @ b)']],[['pi[t] = Q / Q.sum(1, keepdims=True)','pi[t] = Q == Q.max(1, keepdims=True)']]],
after:'Read the policy table from right to left. At position 0 the arm has four steps to go, so from step 3 on it must move right every time. Earlier it can afford to wait. In the last column nothing it does can help any more, so only the small cost of moving counts. The check compared your numbers with adding up every possible future by hand. That grows as $(S\\cdot A)^T$, and the messages need only $T$ small steps.'},

softvi:{title:'Soft value iteration with a temperature',task:'Finish `soft_vi`. Repeat two lines until they settle: the ordinary backup $Q(s,a)=r(s,a)+\\gamma\\,\\mathbb E[V(s\')]$, and the soft maximum $V(s)=\\alpha\\log\\sum_a\\exp(Q(s,a)/\\alpha)$. Then return $\\pi=\\exp((Q-V)/\\alpha)$. It must work for small $\\alpha$ too.',
hint:['The first line is what you know from Lecture 7. Only the max is new.','For small α the numbers Q/α get huge. Take out the largest Q of each state: V = m + α log Σ exp((Q − m)/α).','m = Q.max(1); V = m + alpha * np.log(np.exp((Q - m[:, None]) / alpha).sum(1)). After the loop: pi = np.exp((Q - V[:, None]) / alpha).'],
starter:r`import numpy as np

# The gap between two mugs: action 0 is quick,
# but knocks a mug over half of the time (-10).
# Action 1 goes around and always works, for a cost of 2.
# States: 0 start, 1 clean, 2 mess, 3 finished.
P = np.zeros((4, 2, 4)); r = np.zeros((4, 2))
P[0, 0, [1, 2]] = 0.5, 0.5          # the gap
P[0, 1, 1] = 1; r[0, 1] = -2        # around
P[1:, :, 3] = 1; r[2] = -10

def soft_vi(r, P, gamma, alpha, sweeps=200):
    """r: (S, A). P: (S, A, S). Returns V (S,) and the policy (S, A)."""
    V = np.zeros(len(r))
    pi = np.ones_like(r) / r.shape[1]
    for _ in range(sweeps):
        # TODO: the ordinary backup, then the soft maximum
        Q = r
    # TODO: the policy
    return V, pi

print("temperature   takes the gap   average reward of a run")
for alpha in [0.01, 0.3, 1.0, 3.0]:
    V, pi = soft_vi(r, P, 0.99, alpha)
    gap = pi[0, 0]
    print(f"{alpha:8.2f} {100 * gap:14.1f}% {gap * 0.5 * -10 + (1 - gap) * -2:20.2f}")
`,
solution:[['        # TODO: the ordinary backup, then the soft maximum\n        Q = r\n    # TODO: the policy\n','        Q = r + gamma * P @ V\n        m = Q.max(1)\n        V = m + alpha * np.log(np.exp((Q - m[:, None]) / alpha).sum(1))\n    pi = np.exp((Q - V[:, None]) / alpha)\n']],
check:r`
import numpy as np
g = np.random.default_rng(2)
r_ = g.normal(size=(5, 3)) * 2; P_ = g.dirichlet(np.ones(5) * 0.3, size=(5, 3))
def ref_(r, P, gamma, al, opt=False, hard=False):
    V = np.zeros(len(r))
    for _ in range(400):
        N = np.log(P @ np.exp(V)) if opt else P @ V
        Q = r + gamma * N; m = Q.max(1); V = m if hard else m + al * np.log(np.exp((Q - m[:, None]) / al).sum(1))
    return V, np.exp((Q - V[:, None]) / al)
V, pi = soft_vi(r_, P_, 0.8, 1.0, 400); w, p = ref_(r_, P_, 0.8, 1.0)
assert np.all(np.isfinite(V)), "V is not finite."
assert not np.allclose(V, ref_(r_, P_, 0.8, 1.0, opt=True)[0], atol=1e-4), "You used log E[exp V] in the backup. That is the optimistic version, which pretends the arm can choose its luck. Use the plain expectation of V."
assert not np.allclose(V, ref_(r_, P_, 0.8, 1.0, hard=True)[0], atol=1e-4), "That is ordinary value iteration with a hard max."
assert np.allclose(V, w, atol=1e-5), f"With alpha = 1, V should be {np.round(w, 2)}. You got {np.round(V, 2)}."
V2, pi2 = soft_vi(r_, P_, 0.8, 0.5, 400); w2, p2 = ref_(r_, P_, 0.8, 0.5)
assert np.allclose(V2, w2, atol=1e-5), "It works for alpha = 1, but not for alpha = 0.5. Divide Q by alpha inside the exp and multiply the log by alpha."
V3, pi3 = soft_vi(r_ * 50, P_, 0.8, 0.01, 400)
assert np.all(np.isfinite(V3)) and np.all(np.isfinite(pi3)), "With a small alpha the exp overflows. Subtract the largest Q of each state first."
assert np.allclose(pi, p, atol=1e-5) and np.allclose(pi2, p2, atol=1e-5), "The policy is exp((Q - V) / alpha). It should add up to 1 for every state."
`,
wrong:[[['r + gamma * P @ V','r + gamma * np.log(P @ np.exp(V))']],[['V = m + alpha * np.log(np.exp((Q - m[:, None]) / alpha).sum(1))','V = m + np.log(np.exp(Q - m[:, None]).sum(1))']],[['V = m + alpha * np.log(np.exp((Q - m[:, None]) / alpha).sum(1))','V = alpha * np.log(np.exp(Q / alpha).sum(1))']]],
after:'Near temperature 0 the arm always goes around, as ordinary value iteration would. At α = 1 it takes the gap about 5% of the time, and at α = 3 about 27%, which costs reward. Now try one more thing: replace `P @ V` with `np.log(P @ np.exp(V))` and run again. At α = 1 the gap becomes the favourite, although nothing about the mugs has changed.'},

softq:{title:'Targets for soft Q-learning',task:'Finish `soft_targets`: $y=r+\\gamma\\,V(s\')$ with $V(s\')=\\alpha\\log\\sum_{a\'}\\exp(Q(s\',a\')/\\alpha)$. If the episode ended at this step there is no next state, so the target is just $r$.',
hint:['Ordinary Q-learning uses the max over a\' of the next Q-values. Swap that one piece.','Subtract the row maximum before the exp and add it back after the log. keepdims=True keeps the shapes easy.','m = next_q.max(1, keepdims=True); v = m[:, 0] + alpha * np.log(np.exp((next_q - m) / alpha).sum(1)); return reward + gamma * (1 - done) * v.'],
starter:r`import numpy as np

def soft_targets(reward, done, next_q, gamma, alpha):
    """reward, done: (batch,).
    next_q: (batch, actions), from the target network. Returns y: (batch,)."""
    # TODO
    return reward

# A tiny task: at the junction the arm can pass left or right of the mug.
# Both ways reach the tray.
# state 0: junction, actions 0 left (reward -1.0), 1 right (reward -1.1),
# 2 wait (reward -0.5, stay here)
def learn(alpha, steps=3000, lr=0.2, seed=0):
    g, Q = np.random.default_rng(seed), np.zeros((1, 3))
    for _ in range(steps):
        a = g.integers(3)
        rew, done = [(-1.0, 1.0), (-1.1, 1.0), (-0.5, 0.0)][a]
        y = soft_targets(np.array([rew]), np.array([done]), Q[[0]], 0.95, alpha)
        Q[0, a] += lr * (y[0] - Q[0, a])
    p = np.exp((Q[0] - Q[0].max()) / alpha)
    return Q[0], p / p.sum()

print("alpha      Q left  right   wait      policy: left  right  wait")
for alpha in [0.02, 0.1, 1.0]:
    Q, p = learn(alpha)
    print(f"{alpha:5.2f}   " + "".join(f"{q:8.2f}" for q in Q) + "            " + "".join(f"{100 * v:5.0f}%" for v in p))
`,
solution:[['    # TODO\n    return reward','    m = next_q.max(1, keepdims=True)\n    v = m[:, 0] + alpha * np.log(np.exp((next_q - m) / alpha).sum(1))\n    return reward + gamma * (1 - done) * v']],
check:r`
import numpy as np
g = np.random.default_rng(3)
q = g.normal(size=(6, 4)) * 3; rw = g.normal(size=6); dn = np.array([0, 0, 1, 0, 1, 0.0])
def ref_(rw, dn, q, ga, al):
    m = q.max(1); return rw + ga * (1 - dn) * (m + al * np.log(np.exp((q - m[:, None]) / al).sum(1)))
y = np.asarray(soft_targets(rw, dn, q, 0.9, 1.0))
assert y.shape == (6,), f"Return one target per transition, shape (6,). Yours has shape {y.shape}."
assert np.allclose(y[dn == 1], rw[dn == 1]), "When done is 1 the episode is over. The target is only the reward, with nothing added from the next state."
assert not np.allclose(y, rw + 0.9 * (1 - dn) * q.max(1)), "That is the ordinary target with a hard max. Use the soft maximum."
assert np.allclose(y, ref_(rw, dn, q, 0.9, 1.0)), "The targets are off for alpha = 1. Check gamma, and that the sum runs over the actions."
assert np.allclose(soft_targets(rw, dn, q, 0.9, 0.2), ref_(rw, dn, q, 0.9, 0.2)), "It works for alpha = 1 but not for 0.2. Alpha goes in twice: Q / alpha inside, alpha * log outside."
z = soft_targets(rw, dn, q * 300, 0.9, 0.1)
assert np.all(np.isfinite(z)), "Large Q-values and a small alpha make exp overflow. Take out the row maximum first."
`,
wrong:[[['gamma * (1 - done) * v','gamma * v']],[['m[:, 0] + alpha * np.log(np.exp((next_q - m) / alpha).sum(1))','m[:, 0]']],[['alpha * np.log(np.exp((next_q - m) / alpha).sum(1))','np.log(np.exp(next_q - m).sum(1))']],[['v = m[:, 0] + alpha * np.log(np.exp((next_q - m) / alpha).sum(1))','v = alpha * np.log(np.exp(next_q / alpha).sum(1))']]],
after:'At α = 0.02 the policy is almost greedy, and the way on the right nearly disappears although it is only 0.1 worse. At α = 0.1 it keeps both. At α = 1 something new happens: the junction itself becomes attractive, because every visit pays an entropy bonus, and the arm waits more than half of the time. A temperature that is too high for the reward scale changes what the robot wants.'},

actor:{title:'The actor step of soft actor-critic',task:'Finish `actor_grad`. The policy is $a=\\mu+\\sigma\\varepsilon$ with $\\sigma=e^{\\ell}$, where $\\ell$ is the log of the width. Return the gradient of $J=\\mathbb E[Q(a)]+\\alpha\\,\\mathcal H(\\pi)$ with respect to $\\mu$ and $\\ell$. The entropy is $\\ell+\\text{constant}$.',
hint:['The action depends on μ and ℓ, so use the chain rule: dQ/dμ = Q\'(a) · da/dμ. What is da/dμ, and what is da/dℓ?','da/dμ = 1 and da/dℓ = σ ε. The entropy adds nothing to the first gradient and α to the second.','a = mu + std * eps; g = dQ(a); return g.mean(), (g * std * eps).mean() + alpha.'],
starter:r`import numpy as np

# How far to steer left (-) or right (+) of a mug.
# Two good ways, the right one a little better.
Q  = lambda a: 2.0 * np.exp(-(a + 1.4) ** 2 / 0.5) + 2.3 * np.exp(-(a - 1.5) ** 2 / 0.18) - 0.2 * a ** 2
dQ = lambda a: (Q(a + 1e-4) - Q(a - 1e-4)) / 2e-4

def actor_grad(mu, log_std, eps, dQ, alpha):
    """eps: (n,) standard normal noise. dQ(a): the slope of Q.
    Returns (dJ/dmu, dJ/dlog_std)."""
    std = np.exp(log_std)
    # TODO
    return 0.0, 0.0

def train(mu, alpha, steps=800, lr=0.05, seed=0):
    g, l = np.random.default_rng(seed), np.log(0.5)
    for _ in range(steps):
        gm, gl = actor_grad(mu, l, g.normal(size=32), dQ, alpha)
        mu, l = mu + lr * gm, np.clip(l + lr * gl, -5, 1)
    return mu, np.exp(l)

print("starts at   alpha      ends at    width   average Q")
for mu0 in [-1.0, 1.0]:
    for alpha in [0.1, 0.5, 2.0]:
        mu, std = train(mu0, alpha)
        a = mu + std * np.random.default_rng(9).normal(size=4000)
        print(f"{mu0:8.1f} {alpha:8.1f} {mu:12.2f} {std:8.2f} {Q(a).mean():10.2f}")
`,
solution:[['    # TODO\n    return 0.0, 0.0','    a = mu + std * eps\n    g = dQ(a)\n    return g.mean(), (g * std * eps).mean() + alpha']],
check:r`
import numpy as np
e = np.random.default_rng(4).normal(size=500)
q_ = lambda a: np.sin(1.3 * a) - 0.3 * a ** 2; d_ = lambda a: 1.3 * np.cos(1.3 * a) - 0.6 * a
J_ = lambda m, l, al: q_(m + np.exp(l) * e).mean() + al * l
for m, l, al in [(0.3, -0.5, 0.7), (-1.0, 0.2, 0.1)]:
    gm, gl = actor_grad(m, l, e, d_, al); h = 1e-5
    wm = (J_(m + h, l, al) - J_(m - h, l, al)) / (2 * h); wl = (J_(m, l + h, al) - J_(m, l - h, al)) / (2 * h)
    assert np.ndim(gm) == 0 and np.ndim(gl) == 0, "Return two single numbers: average over the noise samples."
    assert abs(gm - wm) < 1e-5, f"The slope for mu should be {wm:.4f} (checked by wiggling mu). You got {gm:.4f}. It is the average of dQ at the sampled actions."
    assert abs(gl - (wl - al)) > 1e-7, "The entropy term is missing. The entropy is log_std + constant, so its slope is 1, times alpha."
    assert abs(gl - (wl - 2 * al)) > 1e-7, "The entropy term has the wrong sign. We want more entropy, so alpha pushes the width up."
    assert abs(gl - wl) < 1e-5, f"The slope for log_std should be {wl:.4f} (checked by wiggling log_std). You got {gl:.4f}. By the chain rule, da/dlog_std = std * eps."
`,
wrong:[[['(g * std * eps).mean() + alpha','(g * std * eps).mean()']],[['(g * std * eps).mean() + alpha','(g * eps).mean() + alpha']],[['+ alpha','- alpha']]],
after:'At α = 0.1 the policy ends at the hump closest to its start, and is narrow. At α = 0.5 it is wider and loses some average Q. At α = 2 it covers everything, including the mug in the middle. In SAC the slope of Q comes from the critic network by backpropagation, and the network gives a μ and an ℓ for every state. The step is the same.'},

entropy:{title:'The entropy of a Gaussian policy',task:'The 2026 slides point out that most policy classes have an entropy with a simple formula. Finish `entropy`: a Gaussian with independent action numbers has $\\mathcal H=\\sum_i\\big[\\ell_i+\\tfrac12\\log(2\\pi e)\\big]$, where $\\ell_i=\\log\\sigma_i$. Then finish `sampled`, which estimates the same thing as the average of $-\\log\\pi(a|s)$.',
hint:['Entropy is the average of −log π(a). For a Gaussian you can also do that average on paper, which gives the formula.','Sum over the action numbers (the last axis), not over the batch.','entropy: return (log_std + 0.5 * np.log(2 * np.pi * np.e)).sum(-1). sampled: logp = (-0.5 * ((a - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)).sum(-1), and return -logp.mean().'],
starter:r`import numpy as np

def entropy(log_std):
    """log_std: (batch, actions).
    Returns the entropy of the policy in every state, shape (batch,)."""
    # TODO
    return np.zeros(len(log_std))

def sampled(mean, log_std, n, rng):
    """mean, log_std: (actions,) for one state.
    Estimate the entropy from n sampled actions."""
    std = np.exp(log_std)
    a = mean + std * rng.normal(size=(n, len(mean)))
    # TODO: log pi(a) for every sample, then the average of -log pi(a)
    return 0.0

print("7 joints. Every action number has the same width.")
print(" width   formula    10 samples   10,000 samples")
for std in [0.5, 0.242, 0.089, 0.02]:
    l = np.full(7, np.log(std)); g = np.random.default_rng(1)
    print(f"{std:6.3f} {entropy(l[None])[0]:9.2f} {sampled(np.zeros(7), l, 10, g):13.2f} {sampled(np.zeros(7), l, 10000, g):16.2f}")
`,
solution:[['    # TODO\n    return np.zeros(len(log_std))','    return (log_std + 0.5 * np.log(2 * np.pi * np.e)).sum(-1)'],['    # TODO: log pi(a) for every sample, then the average of -log pi(a)\n    return 0.0','    logp = (-0.5 * ((a - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)).sum(-1)\n    return -logp.mean()']],
check:r`
import numpy as np
g = np.random.default_rng
L = np.array([[0.0, 0.0, 0.0], [-1.0, 0.5, -2.0]]); w = (L + 1.4189385).sum(1)
h = np.asarray(entropy(L))
assert h.shape == (2,), f"One entropy per state, shape (2,). Yours has shape {h.shape}. Sum over the last axis."
assert not np.allclose(h, (L + 0.9189385).sum(1), atol=1e-5), "The constant should be 0.5 * log(2 pi e). You left out the e, which gives log(sqrt(2 pi)) only."
assert np.allclose(h, w, atol=1e-5), f"Expected {np.round(w, 2)}, you got {np.round(h, 2)}. Add up log_std + 0.5 * log(2 pi e) over the action numbers."
m = np.array([3.0, -1.0, 0.5]); few = [float(sampled(m, L[1], 2, g(k))) for k in range(5)]
assert max(few) - min(few) > 1e-6, f"With only 2 samples the estimate should change with the seed. Yours is always {few[0]:.2f}. Average -log pi(a) over the sampled actions, and do not use the formula here."
s = float(sampled(m, L[1], 200000, g(5)))
assert abs(s - w[1]) < 0.02, f"From 200,000 samples the estimate should be close to {w[1]:.2f}. You got {s:.2f}. Use the log density with the log(std) term, sum over the action numbers, average over the samples, and flip the sign."
`,
wrong:[[['0.5 * np.log(2 * np.pi * np.e)','0.5 * np.log(2 * np.pi)']],[[' - np.log(std) - 0.5',' - 0.5']],[['return -logp.mean()','return logp.mean()']],[['return -logp.mean()','return entropy(log_std[None])[0]']]],
after:'Entropy of a continuous policy can be negative. That is fine: only differences matter. The width 0.242 gives 0, and 0.089 gives −7 for 7 joints, which is the target that SAC code often uses (minus the number of action numbers). One warning: SAC usually squashes its actions with a tanh, and then this formula no longer holds. The sampled version, with a correction for the tanh, still does.'},
};
