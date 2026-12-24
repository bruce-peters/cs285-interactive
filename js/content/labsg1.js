// Python exercise for guest talk 1.
const r=String.raw;
export const labs={
dpo:{title:'Write the DPO loss',task:r`Write ~dpo_loss~. You get the log-probability of the preferred and the other answer, under the policy and under the frozen policy from before training. The loss is $-\log\sigma\big(\hat r(y_w)-\hat r(y_l)\big)$ with $\hat r(y)=\beta\,(\log\pi(y)-\log\pi_{ref}(y))$, averaged over all pairs.`.replaceAll('~','`'),
hint:['There is a reward hidden in the policy: how much more likely it makes an answer than before, times beta. Compute it for both answers.','r_w = beta * (logp_w - ref_w), and the same for l. Then it is the loss of logistic regression on the difference.','Return np.mean(np.log1p(np.exp(-(r_w - r_l)))).'],
starter:r`import numpy as np

# six ways to hand over a part, in m/s
speeds = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
# how often the policy picks each one before training
ref = np.array([0.25, 0.30, 0.20, 0.15, 0.07, 0.03])
# what the person likes. The learner never sees this.
likes = np.array([-1.5, -0.5, 0.8, 1.5, 0.6, -1.0])

def dpo_loss(logp_w, logp_l, ref_w, ref_l, beta):
    """All inputs: one log-probability per pair. Returns one number.
    w = the preferred answer, l = the other one."""
    # TODO: hidden rewards of both answers, then the average of -log(sigmoid(difference))
    return 0.0

rng = np.random.default_rng(0)
a, b = rng.choice(6, 3000, p=ref), rng.choice(6, 3000, p=ref)
a_wins = rng.random(3000) < 1 / (1 + np.exp(likes[b] - likes[a]))
win, lose = np.where(a_wins, a, b), np.where(a_wins, b, a)

log_ref, beta = np.log(ref), 0.5
log_softmax = lambda t: t - np.log(np.exp(t).sum())
def total(t):
    lp = log_softmax(t)
    return np.mean(dpo_loss(lp[win], lp[lose], log_ref[win], log_ref[lose], beta))

theta = log_ref.copy()
for step in range(250):  # plain gradient descent, slopes by small nudges
    grad = np.array([(total(theta + e) - total(theta - e)) / 2e-4 for e in 1e-4 * np.eye(6)])
    theta -= 8.0 * grad
# what a perfect reward model plus RL would give
best = ref * np.exp(likes / beta); best /= best.sum()
print("speed          ", speeds)
print("before         ", ref)
print("after DPO      ", np.round(np.exp(log_softmax(theta)), 2))
print("reward + RL    ", np.round(best, 2))
`,
solution:[['    # TODO: hidden rewards of both answers, then the average of -log(sigmoid(difference))\n    return 0.0','    r_w = beta * (logp_w - ref_w)\n    r_l = beta * (logp_l - ref_l)\n    return np.mean(np.log1p(np.exp(-(r_w - r_l))))']],
check:r`
import numpy as np
_r = np.random.default_rng(3)
for _ in range(4):
    lw, ll, rw, rl = -3 * _r.random((4, 30)); b_ = float(_r.uniform(0.2, 0.8))
    f = lambda d: np.mean(np.log1p(np.exp(-d)))
    want = f(b_ * (lw - rw) - b_ * (ll - rl)); got = np.asarray(dpo_loss(lw, ll, rw, rl, b_), float)
    assert got.shape == (), "Return one number: the average over all pairs."
    assert got != 0, "The loss is still 0. Compute the two hidden rewards first."
    assert not np.isclose(got, 30 * want), "You added up all pairs. Take the average, so that the loss does not grow with the number of pairs."
    assert not np.isclose(got, -want), "The loss must be positive: it is MINUS the log of the sigmoid."
    assert not np.isclose(got, np.mean(1 / (1 + np.exp(b_ * (lw - rw) - b_ * (ll - rl))))), "This is the chance to get the pair wrong. The loss is minus the log of the chance to get it right."
    assert not np.isclose(got, f(b_ * (lw - ll))), "The frozen policy is missing. The reward is about how much MORE likely an answer became, so subtract ref_w and ref_l."
    assert not np.isclose(got, f((lw - rw) - (ll - rl))), "beta is missing."
    assert not np.isclose(got, f(-(b_ * (lw - rw) - b_ * (ll - rl)))), "The sign is wrong: this makes the preferred answer less likely. Use minus (r_w - r_l) inside exp."
    assert np.isclose(got, want), f"For a random set of pairs the loss should be {want:.4f}, yours is {float(got):.4f}."
`,
wrong:[[['beta * (logp_w - ref_w)','beta * logp_w'],['beta * (logp_l - ref_l)','beta * logp_l']],[['beta * (logp_w - ref_w)','(logp_w - ref_w)'],['beta * (logp_l - ref_l)','(logp_l - ref_l)']],[['np.exp(-(r_w - r_l))','np.exp(r_w - r_l)']]],
after:'Three lines, and no reward model and no RL loop. The result is close to what a perfect reward model plus RL would give. For a language model or a robot policy the code is the same: logp is the sum of the log-probabilities of all tokens or actions, and the slopes come from autograd.'}};
