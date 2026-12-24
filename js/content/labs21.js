// Python exercises for Lecture 21. Each has: task, starter, solution, hint, check, wrong.
const r=String.raw;
export const labs={
belief:{title:'Update a belief',task:'A part slides along 20 spots under a cover, and you only get a noisy reading each step. Write `update`: move the belief forward with the dynamics, weight it with the reading, and make it add up to 1. $b\'(s\')\\propto p(o|s\')\\sum_s p(s\'|s)\\,b(s)$',
hint:['Two steps. First ask where the part could be now, given where it was. Then ask how well each spot explains the reading.','T[s, s2] is the chance to go from s to s2. So the prediction for s2 adds up b[s] * T[s, s2] over s.','new = (b @ T) * Z[:, o]. Return new / new.sum().'],
starter:r`import numpy as np

n = 20
T = np.zeros((n, n))                         # T[s, s2]: chance to move from spot s to spot s2
for s in range(n):
    T[s, min(s + 1, n - 1)] += 0.7           # usually slides one spot on
    T[s, s] += 0.3                           # sometimes sticks
Z = np.full((n, n), 0.5 / (n - 1))           # Z[s, o]: chance to read o when the part is at s
np.fill_diagonal(Z, 0.5)                     # the reading is right half the time

def update(b, o):
    """b: belief over the 20 spots. o: the new reading. Returns the new belief."""
    # TODO: predict with T, weight with Z, normalise
    return b

rng = np.random.default_rng(0)
hits = np.zeros(3); steps = 0
for run in range(400):
    s, b = 0, np.eye(n)[0]                   # we know that it starts at spot 0
    for t in range(18):
        s = rng.choice(n, p=T[s])
        o = rng.choice(n, p=Z[s])
        b = update(b, o)
        hits += [o == s, b.argmax() == s, abs(b.argmax() - s) <= 1]; steps += 1
print(f"guess = the current reading:  right {hits[0] / steps:.0%} of the time")
print(f"guess = top of the belief:    right {hits[1] / steps:.0%}, and within one spot {hits[2] / steps:.0%}")
`,
solution:[['    # TODO: predict with T, weight with Z, normalise\n    return b','    new = (b @ T) * Z[:, o]\n    return new / new.sum()']],
check:r`
import numpy as np
_r = np.random.default_rng(6)
_T, _Z = globals()["T"], globals()["Z"]
for _ in range(4):
    T = _r.dirichlet(np.ones(5), size=5); Z = _r.dirichlet(np.ones(5), size=5); b0 = _r.dirichlet(np.ones(5)); o_ = int(_r.integers(5))
    pred = np.array([sum(b0[i] * T[i, j] for i in range(5)) for j in range(5)]); want = pred * Z[:, o_]
    got = np.asarray(update(b0.copy(), o_), float)
    assert got.shape == (5,), "Return one number per spot."
    assert not np.allclose(got, want), "Almost. Divide by the sum, so that the belief adds up to 1."
    assert not np.allclose(got, pred), "You moved the belief, but the reading is not used. Multiply by Z[:, o]."
    w0 = b0 * Z[:, o_]; assert not np.allclose(got, w0 / w0.sum()), "The part moves before you read. Push the belief through T first."
    w1 = (T @ b0) * Z[:, o_]; assert not np.allclose(got, w1 / w1.sum()), "T is used the wrong way round. T[s, s2] goes from s to s2, so sum over the first index."
    w2 = (b0 * Z[:, o_]) @ T; assert not np.allclose(got, w2 / w2.sum()), "The part moves first and is read after that. Push the belief through T, then use the reading."
    w3 = pred * Z[o_]; assert not np.allclose(got, w3 / w3.sum()), "Z is used the wrong way round. Z[s, o] starts from the spot s, so the reading picks a column: Z[:, o]."
    assert not np.allclose(got, Z[:, o_] / Z[:, o_].sum()), "You only use the reading. What you believed before is lost."
    assert np.allclose(got, want / want.sum()), f"For a small random problem the belief should be {np.round(want / want.sum(), 3)}, yours is {np.round(got, 3)}."
T, Z = _T, _Z
`,
wrong:[[['Z[:, o]','Z[o]']],[['(b @ T) * Z[:, o]','(b * Z[:, o]) @ T']],[['(b @ T) * Z[:, o]','b * Z[:, o]']],[['(b @ T)','(T @ b)']],[['return new / new.sum()','return new']]],
after:'The reading alone is right half the time. The belief does much better with the same readings, because it adds up what all of them say. A policy that gets this belief as its input is back in an ordinary MDP: the belief is the state.'},

prefs:{title:'Learn a reward from comparisons',task:'Write `bt_grad`, the gradient of the average log-likelihood of the Bradley-Terry model. The reward is $r_\\psi(a)=\\psi^\\top f(a)$, and a person prefers $a_1$ over $a_2$ with chance $\\sigma(r_\\psi(a_1)-r_\\psi(a_2))$.',
hint:['It is logistic regression on the difference of two feature vectors, with the label "the first one won" every time.','For one pair, d = f(winner) - f(loser) and p = sigmoid(psi . d). The gradient of log p is (1 - p) * d.','d = win - lose; p = 1 / (1 + np.exp(-d @ psi)); return ((1 - p)[:, None] * d).mean(0).'],
starter:r`import numpy as np

names = ["correct", "polite", "length", "rude"]
true_psi = np.array([3.0, 0.5, -0.6, -2.0])       # what people care about. The learner never sees this.

def bt_grad(psi, win, lose):
    """win, lose: (pairs, 4) features of the preferred and the rejected answer. Returns shape (4,)."""
    # TODO
    return np.zeros(4)

def people(n, rng):
    """n pairs of random answers, sorted into winner and loser by (noisy) people."""
    a, b = rng.random((n, 4)), rng.random((n, 4))
    first = rng.random(n) < 1 / (1 + np.exp(-(a - b) @ true_psi))
    return np.where(first[:, None], a, b), np.where(first[:, None], b, a)

rng = np.random.default_rng(0)
print("true psi   ", dict(zip(names, true_psi.tolist())))
for n in [50, 500, 5000]:
    win, lose = people(n, rng)
    psi = np.zeros(4)
    for step in range(3000):
        psi = psi + 1.0 * bt_grad(psi, win, lose)
    print(f"{n:5d} pairs", dict(zip(names, np.round(psi, 2).tolist())))
`,
solution:[['    # TODO\n    return np.zeros(4)','    d = win - lose\n    p = 1 / (1 + np.exp(-d @ psi))\n    return ((1 - p)[:, None] * d).mean(0)']],
check:r`
import numpy as np
_r = np.random.default_rng(8)
for _ in range(3):
    w_, l_, q_ = _r.normal(size=(30, 4)), _r.normal(size=(30, 4)), _r.normal(size=4)
    ll = lambda q: -np.mean(np.log1p(np.exp(-(w_ - l_) @ q)))
    want = np.array([(ll(q_ + 1e-5 * e) - ll(q_ - 1e-5 * e)) / 2e-5 for e in np.eye(4)])
    got = np.asarray(bt_grad(q_.copy(), w_, l_), float)
    assert got.shape == (4,), f"Return one number per feature, shape (4,). You returned {got.shape}."
    d_ = l_ - w_; p_ = 1 / (1 + np.exp(-d_ @ q_))
    assert not np.allclose(got, -want, atol=1e-6) and not np.allclose(got, ((1 - p_)[:, None] * d_).mean(0), atol=1e-6), "The sign is flipped. The winner should get a higher reward, so use winner minus loser."
    assert not np.allclose(got, want * 30, atol=1e-6), "You summed over the pairs. Take the average."
    d_ = w_ - l_; p_ = 1 / (1 + np.exp(-d_ @ q_))
    assert not np.allclose(got, (p_[:, None] * d_).mean(0), atol=1e-6), "Weight each pair by 1 - p. A pair the model already gets right should hardly count."
    assert not np.allclose(got, d_.mean(0), atol=1e-6), "Every pair counts the same here. Weight each one by 1 - p, where p is the chance the model gives to what the person chose."
    assert np.allclose(got, want, atol=1e-6), f"Nudging psi gives the gradient {np.round(want, 3)}, yours is {np.round(got, 3)}."
`,
wrong:[[['((1 - p)[:, None] * d)','d']],[['(1 - p)[:, None]','p[:, None]']],[['d = win - lose','d = lose - win']],[['.mean(0)','.sum(0)']]],
after:'With 50 pairs the numbers are rough, with 5,000 they are close. Only differences count: add 10 points to every answer and no comparison changes. That is why a learned reward has no natural zero, and why RL on it needs a baseline.'},

tokens:{title:'Q-learning over tokens, for a dialogue',task:'A dialogue is one long row of tokens. Some were written by the bot, some by the person. Write `targets`: for token $t$ it is $r_t$ plus the value of what comes next. If the bot writes token $t+1$, that is $\\max_a Q(s_{t+1},a)$. If the person writes it, use the value of the token that is in the data. After the last token there is nothing.',
hint:['The bot can choose the best next token. It cannot choose what the person says, so there you must take what was said.','Go over t from 0 to len(tokens) - 2 and look at token t + 1. For the last token the target is only the reward.','nxt = q[t+1].max() if by_bot[t+1] else q[t+1, tokens[t+1]]. Then y[t] = rewards[t] + nxt.'],
starter:r`import numpy as np
from collections import defaultdict

WORDS = ["ask", "give A", "give B", "it's A", "it's B"]        # the bot uses the first three, the person the last two

def targets(q, tokens, by_bot, rewards):
    """q: (L, 5), row t = Q-values of all tokens at the moment token t was written.
    tokens: (L,) what was written. by_bot: (L,) True if the bot wrote it. Returns the L targets."""
    y = np.array(rewards, dtype=float)
    # TODO: add the value of what comes next
    return y

def dialogue(rng):
    """One logged dialogue of a clumsy bot. The person wants A 60% of the time."""
    want, tokens, by_bot, rewards = int(rng.random() > 0.6), [], [], []
    while True:
        if rng.random() < 0.4 and len(tokens) < 4:
            says = want if rng.random() < 0.9 else 1 - want     # people mumble sometimes
            tokens += [0, 3 + says]; by_bot += [True, False]; rewards += [-0.1, 0.0]
        else:
            g = int(rng.random() > 0.5)
            return tokens + [1 + g], by_bot + [True], rewards + [float(g == want)]

rng = np.random.default_rng(0)
Q = defaultdict(lambda: np.zeros(5)); count = defaultdict(lambda: np.zeros(5))
for i in range(20000):
    tokens, by_bot, rewards = dialogue(rng)
    states = [tuple(tokens[:t]) for t in range(len(tokens))]    # the state is everything said so far
    y = targets(np.array([Q[s] for s in states]), tokens, by_bot, rewards)
    for s, a, v in zip(states, tokens, y):
        count[s][a] += 1
        Q[s][a] += (v - Q[s][a]) / count[s][a] ** 0.7
for s in [(), (0, 3), (0, 4), (0, 3, 0, 4)]:
    best = WORDS[int(np.argmax(Q[s][:3]))]
    values = ", ".join(f"{w} {v:.2f}" for w, v in zip(WORDS[:3], Q[s][:3]))
    print(f"{' | '.join(WORDS[k] for k in s) or '(start)'}:  {values}.  Best: {best}")
`,
solution:[['    # TODO: add the value of what comes next','    for t in range(len(tokens) - 1):\n        y[t] += q[t + 1].max() if by_bot[t + 1] else q[t + 1, tokens[t + 1]]']],
check:r`
import numpy as np
_r = np.random.default_rng(2)
for _ in range(5):
    L = int(_r.integers(4, 9)); q_ = _r.normal(size=(L, 5)); t_ = _r.integers(0, 5, size=L); b_ = _r.random(L) < 0.5; b_[1], b_[2] = True, False; r_ = np.round(_r.normal(size=L), 2)
    want = r_.copy(); allmax = r_.copy(); alld = r_.copy(); same = r_.copy()
    for k in range(L - 1):
        want[k] += q_[k+1].max() if b_[k+1] else q_[k+1, t_[k+1]]; allmax[k] += q_[k+1].max(); alld[k] += q_[k+1, t_[k+1]]; same[k] += q_[k+1].max() if b_[k] else q_[k+1, t_[k+1]]
    got = np.asarray(targets(q_.copy(), t_.copy(), b_.copy(), r_.copy()), float)
    assert got.shape == (L,), "Return one target per token."
    assert not np.allclose(got, r_), "The targets are only the rewards. Add the value of the next token."
    assert abs(got[-1] - r_[-1]) < 1e-9, "After the last token the dialogue is over. Its target is just the reward."
    assert not np.allclose(got, allmax), "You take the max everywhere. The bot cannot choose the words of the person, so there use the token from the data."
    assert not np.allclose(got, alld), "Where the bot writes the next token, use the max over its choices."
    assert not np.allclose(got, same), "Look at who writes token t + 1, not token t."
    swap = r_.copy(); swap[:-1] += [q_[k+1, t_[k+1]] if b_[k+1] else q_[k+1].max() for k in range(L - 1)]
    assert not np.allclose(got, swap), "The two cases are swapped. The max is for tokens that the bot writes."
    assert not np.allclose(got[:-1], (want - r_)[:-1]), "The reward of token t is missing. The target is reward plus value of what comes next."
    assert np.allclose(got, want), f"The targets should be {np.round(want, 2)}, yours are {np.round(got, 2)}."
`,
wrong:[[['if by_bot[t + 1] else q[t + 1, tokens[t + 1]]','']],[['if by_bot[t + 1]','if by_bot[t]']],[['y[t] += ','y[t] = ']],[['if by_bot[t + 1]','if not by_bot[t + 1]']],[['q[t + 1].max() if by_bot[t + 1] else q[t + 1, tokens[t + 1]]','q[t + 1, tokens[t + 1]]']]],
after:'At the start, asking is worth more than either tool, although it costs 0.1 and pays nothing by itself. After "it\'s A" the best word is "give A". After two answers that disagree, it falls back on A, which people want more often. (The 0.0 there means that the log never has a third question.) The clumsy bot that wrote the log never had such a plan. Real systems use the same targets with a transformer in place of the table.'},

weights:{title:'Reuse a batch with importance weights',task:'You sampled answers from an old policy and want to take several gradient steps on them. Write `iw_grad`, the gradient of $\\frac1K\\sum_i\\frac{\\pi_\\theta(a_i)}{\\bar\\pi(a_i)}A_i$, where $\\pi_\\theta(a_i)$ is the chance of the <b>whole answer</b>. `grad_logp(theta, a)` gives you the gradient of $\\log\\pi_\\theta(a)$.',
hint:['The weight is the new probability over the old one. Its own gradient is weight times the gradient of log pi.','You have log-probabilities, so weight = exp(logp(theta, a) - old_logp). logp already adds up all tokens of the answer.','Loop over the answers: w = np.exp(logp(theta, a) - old); g += w * adv * grad_logp(theta, a). Divide by the number of answers at the end.'],
starter:r`import numpy as np

V = 6                                             # tokens are the digits 0 to 5, an answer is three of them
def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))

def logp(theta, a):
    """log-chance of the whole answer. theta[prev, tok] scores the next digit; the first one uses row V."""
    lp = log_softmax(theta)
    return sum(lp[p, t] for p, t in zip([V, *a[:-1]], a))

def grad_logp(theta, a):
    g, pr = np.zeros_like(theta), np.exp(log_softmax(theta))
    for p, t in zip([V, *a[:-1]], a):
        g[p] -= pr[p]; g[p, t] += 1
    return g

def iw_grad(theta, answers, old_logps, advs):
    """Gradient of the average of weight * advantage. All answers came from the old policy."""
    g = np.zeros_like(theta)
    # TODO: for each answer, add weight * advantage * grad_logp
    return g / len(answers)

def accuracy(theta):                              # exact: list all 216 answers. Right means: the digits add up to 7
    return sum(np.exp(logp(theta, (i, j, k))) for i in range(V) for j in range(V) for k in range(V) if i + j + k == 7)

def sample(theta, rng):
    a, p, pr = [], V, np.exp(log_softmax(theta))
    for _ in range(3):
        p = int(rng.choice(V, p=pr[p])); a.append(p)
    return tuple(a)

print("gradient steps on each batch   accuracy after 16 batches of 40 answers")
for reuse in [1, 4, 12]:
    out = []
    for seed in range(2):
        rng, theta = np.random.default_rng(seed), np.zeros((V + 1, V))
        for batch in range(16):
            answers = [sample(theta, rng) for _ in range(40)]
            old = [logp(theta, a) for a in answers]
            rew = np.array([float(sum(a) == 7) for a in answers]); advs = rew - rew.mean()
            for _ in range(reuse):
                theta = np.clip(theta + 2.0 * iw_grad(theta, answers, old, advs), -8, 8)
        out.append(accuracy(theta))
    print(f"{reuse:28d}   " + "  ".join(f"{x:.0%}" for x in out))
`,
solution:[['    # TODO: for each answer, add weight * advantage * grad_logp','    for a, old, adv in zip(answers, old_logps, advs):\n        w = np.exp(logp(theta, a) - old)\n        g += w * adv * grad_logp(theta, a)']],
check:r`
import numpy as np
_r = np.random.default_rng(1); t0 = _r.normal(size=(V + 1, V)) * 0.4; t1 = t0 + _r.normal(size=(V + 1, V)) * 0.4
A_ = [sample(t0, _r) for _ in range(12)]; o_ = [logp(t0, a) for a in A_]; d_ = _r.normal(size=12)
obj = lambda th: np.mean([np.exp(logp(th, a) - o) * d for a, o, d in zip(A_, o_, d_)])
G = np.asarray(iw_grad(t1.copy(), A_, o_, d_), float)
assert G.shape == t1.shape, f"Return an array shaped like theta, {t1.shape}."
plain = np.mean([d * grad_logp(t1, a) for a, d in zip(A_, d_)], 0)
flip = np.mean([np.exp(o - logp(t1, a)) * d * grad_logp(t1, a) for a, o, d in zip(A_, o_, d_)], 0)
raw = np.mean([np.exp(logp(t1, a)) * d * grad_logp(t1, a) for a, d in zip(A_, d_)], 0)
assert not np.allclose(G, plain), "There is no importance weight yet. The answers came from the old policy, so weight each by new / old probability."
assert not np.allclose(G, flip), "The weight is upside down. It is new probability over old probability."
diff = np.mean([(logp(t1, a) - o) * d * grad_logp(t1, a) for a, o, d in zip(A_, o_, d_)], 0)
assert not np.allclose(G, diff), "New minus old is the log of the weight. Use np.exp on it."
assert not np.allclose(G, raw), "You weight by the new probability alone. Divide by the old one: subtract old in the exponent."
for k in range(6):
    i, j = int(_r.integers(V + 1)), int(_r.integers(V)); e = np.zeros_like(t1); e[i, j] = 1e-5
    w = (obj(t1 + e) - obj(t1 - e)) / 2e-5
    assert abs(G[i, j] - w) < 1e-5, f"Nudging theta[{i}, {j}] changes the objective by {w:.4f}, your gradient says {G[i, j]:.4f}. Use the weight of the whole answer, times advantage, times grad_logp, averaged over answers."
`,
wrong:[[['np.exp(logp(theta, a) - old)','(logp(theta, a) - old)']],[['w * adv * grad_logp','adv * grad_logp']],[['logp(theta, a) - old','old - logp(theta, a)']],[['g += w * adv','g += w']]],
after:'More steps per batch means more progress per sampled answer, and for language models sampling is the slow part. The weights stay honest only while the new policy is near the old one. With long answers the product of many ratios gets wild. That is why PPO clips the ratio, and works with one ratio per token.'},
};
