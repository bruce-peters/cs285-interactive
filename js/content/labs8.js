// Python exercises for Lecture 8. Each has: task, starter, solution, hint, check, wrong (edits the check must catch).
const r=String.raw;
export const labs={
replay:{title:'One step of Q-learning with a replay buffer',
task:'Write `replay_step`. Store the new transition, throw out the oldest one if the buffer is over `capacity`, draw a random batch, and take one averaged gradient step on $W$. Here $Q(s,a)=W_a\\cdot\\text{feats}(s)$, so $dQ/dW_a$ is just feats(s). No target network yet.',
hint:['Three separate jobs: update the list, pick random indexes, then one regression step toward y.','rng.integers(len(buffer), size=batch) draws indexes. y = r + GAMMA * (1 - done) * the larger of the two Q values at s2. Then loop over the batch and add up (Q - y) * feats(s) for the action taken.','Keep grad = np.zeros_like(W). For each sampled transition: grad[a] += (W[a] @ feats(s) - y) * feats(s) / batch. At the end return W - ALPHA * grad.'],
starter:r`import numpy as np
import lab8
from lab8 import feats, GAMMA
ALPHA = 0.1

def replay_step(W, buffer, new, capacity, batch, rng):
    """W: (2, 7) weights. buffer: list of (s, a, r, s2, done), oldest first. new: the step just taken.
    Changes buffer in place. Returns the new weights."""
    # TODO: 1. store new, drop the oldest if there are more than capacity
    #       2. draw batch random transitions (repeats are fine)
    #       3. one gradient step, averaged over the batch
    return W

# The arm works around the left bin for 1,000 steps, then around the right bin for 1,000.
print("error of Q on the LEFT part of the rail")
for name, capacity, batch in [("last step only", 1, 1), ("buffer of 300", 300, 8), ("buffer of 2000", 2000, 8)]:
    rng, W, buffer = np.random.default_rng(0), np.zeros((2, 7)), []
    for t, new in enumerate(lab8.stream(2000)):
        W = replay_step(W, buffer, new, capacity, batch, rng)
        if t == 999:
            before = lab8.error(W, "left")
    print(f"  {name:15s} after working left: {before:.2f}    after working right: {lab8.error(W, 'left'):.2f}")
`,
solution:[[r`    # TODO: 1. store new, drop the oldest if there are more than capacity
    #       2. draw batch random transitions (repeats are fine)
    #       3. one gradient step, averaged over the batch
    return W`,r`    buffer.append(new)
    if len(buffer) > capacity:
        buffer.pop(0)
    grad = np.zeros_like(W)
    for i in rng.integers(len(buffer), size=batch):
        s, a, r, s2, done = buffer[i]
        y = r + GAMMA * (1 - done) * (W @ feats(s2)).max()
        grad[a] += (W[a] @ feats(s) - y) * feats(s) / batch
    return W - ALPHA * grad`]],
check:r`
import numpy as np
g_ = np.random.default_rng(3); W0 = g_.normal(size=(2, 7))
def one_(W, tr):
    s, a, r, s2, d = tr; G = np.zeros_like(W); y = r + 0.8 * (0 if d else (W @ lab8.feats(s2)).max())
    G[a] = (W[a] @ lab8.feats(s) - y) * lab8.feats(s); return G
mk_ = lambda i: (float(g_.uniform(-1, 1)), int(g_.integers(2)), float(i), float(g_.uniform(-1, 1)), False)
b_ = [mk_(i) for i in range(5)]; keep_ = list(b_); n_ = mk_(5); replay_step(W0.copy(), b_, n_, 5, 4, g_)
assert len(b_) == 5, f"The buffer holds {len(b_)} transitions, but capacity is 5."
assert b_ == keep_[1:] + [n_], "The buffer should drop the oldest transition and end with the new one."
t_ = (0.3, 1, 0.5, 0.4, False); same_ = [t_] * 20; got_ = np.asarray(replay_step(W0.copy(), list(same_), t_, 50, 8, g_))
assert not np.allclose(got_, W0), "The weights did not change."
want_ = W0 - 0.1 * one_(W0, t_)
assert np.allclose(got_, want_), "With identical transitions in the buffer, one step should equal a single gradient step. Check the sign, the target y, and that you average over the batch."
e_ = (0.3, 1, 0.5, 0.4, True); got_ = np.asarray(replay_step(W0.copy(), [e_] * 20, e_, 50, 8, g_))
assert np.allclose(got_, W0 - 0.1 * one_(W0, e_)), "When done is True there is no next state, so y should be only the reward."
pool_ = [mk_(i % 7) for i in range(40)]; full_ = np.mean([one_(W0, p) for p in pool_], 0); rr_ = np.random.default_rng(1)
S_ = np.array([(W0 - replay_step(W0.copy(), list(pool_[:-1]), pool_[-1], 99, 4, rr_)) / 0.1 for _ in range(700)])
assert np.abs(S_.mean(0) - full_).max() < 0.4, "On average the batch should look like the whole buffer. Are you drawing random old transitions, or always the same ones?"
sd_ = np.sqrt(np.mean([(one_(W0, p) - full_) ** 2 for p in pool_], 0) / 4)
assert np.abs(S_.std(0) - sd_).max() < 0.3 * sd_.max() + 0.02, "The spread of the updates does not match a random batch of the size asked for."
`,
wrong:[[['buffer.pop(0)','buffer.pop()']],[['for i in rng.integers(len(buffer), size=batch):','for i in range(max(0, len(buffer) - batch), len(buffer)):']],[['* feats(s) / batch','* feats(s)']],[[' * (1 - done)','']]],
after:'Read the last column. With only the last step, or a short buffer, working on the right ruins what the network knew about the left. The big buffer still holds the old steps, so the left stays right.'},

target:{title:'Two ways to update a target network',
task:'Write `update_target`. In "hard" mode, copy $\\phi$ into $\\phi\'$ on every `N`th step and otherwise leave $\\phi\'$ alone. In "polyak" mode, set $\\phi\'\\leftarrow\\tau\\phi\'+(1-\\tau)\\phi$ on every step.',
hint:['Both modes return the new saved weights. In hard mode most calls return the old ones.','step % N == 0 is True on every Nth step. If you return w itself, both names point to one array and the copy moves with every later update.','if mode == "hard": return w.copy() if step % N == 0 else w_saved. Otherwise return tau * w_saved + (1 - tau) * w.'],
starter:r`import numpy as np
import lab8
from lab8 import feats, GAMMA

def update_target(w, w_saved, step, mode, N=None, tau=None):
    """w: current weights. w_saved: the target network's weights. step counts from 1.
    Return the weights the target network should have after this step."""
    # TODO
    return w_saved

def train(mode, **settings):
    rng = np.random.default_rng(0)
    w, w_saved, error_early, biggest_jump = np.zeros((2, 7)), np.zeros((2, 7)), None, 0
    for step in range(1, 1501):
        s, a = rng.uniform(-1, 1, 16), rng.integers(2, size=16)
        s2, X = lab8.move(s, a), feats(s)
        y = lab8.reward(s2) + GAMMA * (feats(s2) @ w_saved.T).max(1)      # targets use the saved weights
        e = (X * w[a]).sum(1) - y
        np.add.at(w, a, -0.3 * e[:, None] * X / 16)                       # w changes in place
        before = (feats(0.5) @ w_saved.T).max()
        w_saved = update_target(w, w_saved, step, mode, **settings)
        biggest_jump = max(biggest_jump, abs((feats(0.5) @ w_saved.T).max() - before))
        if step == 200:
            error_early = lab8.error(w)
    return error_early, lab8.error(w), biggest_jump

print("                error at step 200   at step 1500   biggest jump of a target")
for mode, settings in [("hard", dict(N=1)), ("hard", dict(N=100)), ("hard", dict(N=500)),
                       ("polyak", dict(tau=0.9)), ("polyak", dict(tau=0.99)), ("polyak", dict(tau=0.998))]:
    early, late, jump = train(mode, **settings)
    print(f"{mode:6s} {str(settings):15s} {early:8.2f} {late:16.2f} {jump:15.2f}")
`,
solution:[[r`    # TODO
    return w_saved`,r`    if mode == "hard":
        return w.copy() if step % N == 0 else w_saved
    return tau * w_saved + (1 - tau) * w`]],
check:r`
import numpy as np
g_ = np.random.default_rng(5); a_, b_ = g_.normal(size=(2, 7)), g_.normal(size=(2, 7))
for k_ in (1, 9, 11):
    assert np.allclose(update_target(a_, b_, k_, "hard", N=10), b_), f"With N=10, step {k_} should leave the saved weights unchanged."
for k_ in (10, 20):
    assert np.allclose(update_target(a_, b_, k_, "hard", N=10), a_), f"With N=10, step {k_} should copy the current weights."
c_ = a_.copy(); s_ = update_target(c_, b_, 10, "hard", N=10); c_ += 1
assert np.allclose(s_, a_), "The saved weights changed when w changed. You returned the same array, not a copy."
p_ = update_target(a_, b_, 3, "polyak", tau=0.9)
assert not np.allclose(p_, 0.1 * b_ + 0.9 * a_), "tau is swapped. With tau = 0.9 the saved weights should keep 90% of themselves."
assert np.allclose(p_, 0.9 * b_ + 0.1 * a_), "Polyak should give tau * w_saved + (1 - tau) * w on every step."
x_ = np.zeros(1)
for k_ in range(1, 101): x_ = update_target(np.ones(1), x_, k_, "polyak", tau=0.99)
assert abs(x_[0] - (1 - 0.99 ** 100)) < 1e-6, "After 100 Polyak steps toward 1 with tau = 0.99, the saved weight should be 0.634."
`,
wrong:[[['return w.copy() if','return w if']],[['tau * w_saved + (1 - tau) * w','(1 - tau) * w_saved + tau * w']],[['step % N == 0','step >= N']]],
after:'A short lag learns fast, a long one is slow. At a similar lag, Polyak never moves a target by much in one step, while hard copies jump. Careful with other people\'s code: many write target += tau * (w - target) with tau = 0.005. Their tau is 1 minus the tau used here.'},

rates:{title:'One loop for online, DQN and fitted Q-iteration',
task:'Write `q_loop`. In each round, collect `M` robot steps, then take `K * M` gradient steps. Copy the target after every `N` gradient steps, counted over the whole run. The three famous algorithms are then three settings of this loop.',
hint:['Two inner loops, one after the other, inside a loop over rounds. The copy belongs in the second one.','Keep one counter of gradient steps. Start it before the first round, so that it does not restart.','count += 1 after agent.gradient_step(), then if count % N == 0: agent.copy_target().'],
starter:r`import numpy as np
import lab8

def q_loop(agent, rounds, M, K, N):
    """agent has three methods: collect(), gradient_step() and copy_target()."""
    # TODO

settings = {                    # rounds, M, K, N, buffer capacity
    "online":           (1500,   1, 1,  1,    1),
    "DQN":              (1000,   1, 1, 50, 1000),
    "DQN, K = 4":       ( 400,   1, 4, 50, 1000),
    "fitted Q-iter.":   (   5, 200, 4, 50, 1000),
}
print("C = robot step, G = gradient step, T = target copy")
demo = {"online": (3, 1, 1, 1), "DQN": (8, 1, 1, 4), "fitted Q-iter.": (2, 4, 2, 4)}
for name, (rounds, M, K, N) in demo.items():
    agent = lab8.Shelf(0)
    q_loop(agent, rounds, M, K, N)
    print(f"  {name:15s} {agent.log}")
print("robot steps until every start reaches the bin (3 seeds):")
for name, (rounds, M, K, N, capacity) in settings.items():
    runs = [lab8.Shelf(seed, capacity) for seed in range(3)]
    for agent in runs:
        q_loop(agent, rounds, M, K, N)
    print(f"  {name:15s} {[a.solved for a in runs]}   gradient steps in the run: {runs[0].log.count('G')}")
`,
solution:[['    # TODO\n',r`    count = 0
    for _ in range(rounds):
        for _ in range(M):
            agent.collect()
        for _ in range(K * M):
            agent.gradient_step()
            count += 1
            if count % N == 0:
                agent.copy_target()
`]],
check:r`
class Log_:
    def __init__(self): self.log = ""
    def collect(self): self.log += "C"
    def gradient_step(self): self.log += "G"
    def copy_target(self): self.log += "T"
def ref_(rounds, M, K, N):
    out, n = "", 0
    for _ in range(rounds):
        out += "C" * M
        for _ in range(K * M):
            out += "G"; n += 1
            if n % N == 0: out += "T"
    return out
for rounds_, M_, K_, N_, why_ in [(3, 1, 1, 1, "Online Q-learning should read CGTCGTCGT."), (8, 1, 1, 4, "DQN with N=4 should copy the target only after every 4th gradient step, counted across rounds."),
                                  (2, 1, 3, 100, "K is the number of gradient steps per robot step."), (2, 4, 2, 4, "With M=4 and K=2 each round has 4 robot steps, then 8 gradient steps."), (5, 3, 2, 4, "The gradient step counter should keep running from one round to the next.")]:
    a_ = Log_(); q_loop(a_, rounds_, M_, K_, N_)
    assert a_.log == ref_(rounds_, M_, K_, N_), f"{why_} For rounds={rounds_}, M={M_}, K={K_}, N={N_} yours reads {a_.log[:40] or 'nothing'}, expected {ref_(rounds_, M_, K_, N_)[:40]}."
`,
wrong:[[['    count = 0\n    for _ in range(rounds):\n','    for _ in range(rounds):\n        count = 0\n']],[['range(K * M)','range(K)']],[['            if count % N == 0:\n                agent.copy_target()','        agent.copy_target()']]],
after:'More gradient steps per robot step save robot time and cost computing. Online Q-learning learns too, but it uses each robot step once and throws it away. In this small table nothing overfits. A real network can, if K is large and the buffer small.'},

double:{title:'The double Q-learning target',
task:'Write `double_target` for a batch: $y=r+\\gamma Q_{\\phi\'}\\big(s\',\\arg\\max_{a\'}Q_\\phi(s\',a\')\\big)$. The current network picks the action. The saved network says what it is worth. If the episode ended, $y$ is only the reward.',
hint:['Two lookups in two different tables: first an index per row, then a value per row.','best = q_now.argmax(axis=1) gives one action per row. To read one entry per row use q_saved[np.arange(len(r)), best].','return r + gamma * (1 - done) * q_saved[np.arange(len(r)), q_now.argmax(1)]'],
starter:r`import numpy as np

def standard_target(r, done, q_now, q_saved, gamma):
    return r + gamma * (1 - done) * q_saved.max(axis=1)

def double_target(r, done, q_now, q_saved, gamma):
    """r, done: (B,). q_now, q_saved: (B, actions), both networks' values at the next states. Return (B,)."""
    # TODO: pick with q_now, look up the value in q_saved
    return np.zeros(len(r))

# 20,000 next states with 10 actions. Every action is truly worth 5. Both networks are off by about 1.
rng = np.random.default_rng(0)
B, gamma = 20000, 0.9
r, done = np.ones(B), np.zeros(B)
print(f"true target: {1 + gamma * 5:.2f}")
for alike in [0.0, 0.5, 0.9]:
    shared = rng.normal(size=(B, 10))
    noise = lambda: np.sqrt(alike) * shared + np.sqrt(1 - alike) * rng.normal(size=(B, 10))
    q_now, q_saved = 5 + noise(), 5 + noise()
    print(f"errors {alike:.0%} alike   standard: {standard_target(r, done, q_now, q_saved, gamma).mean():.2f}"
          f"   double: {double_target(r, done, q_now, q_saved, gamma).mean():.2f}")
`,
solution:[[r`    # TODO: pick with q_now, look up the value in q_saved
    return np.zeros(len(r))`,r`    best = q_now.argmax(axis=1)
    return r + gamma * (1 - done) * q_saved[np.arange(len(r)), best]`]],
check:r`
import numpy as np
r_, d_ = np.array([1.0, 2.0]), np.array([0.0, 0.0]); now_, sav_ = np.array([[1.0, 9.0, 0.0], [4.0, 0.0, 3.0]]), np.array([[5.0, 2.0, 7.0], [1.0, 8.0, 6.0]])
y_ = np.asarray(double_target(r_, d_, now_, sav_, 0.5), float)
assert y_.shape == (2,), f"Return one number per transition, shape (2,). Yours has shape {y_.shape}."
assert not np.allclose(y_, [4.5, 6.0]), "That is the standard target. The action has to come from the current network."
assert not np.allclose(y_, [5.5, 4.0]) and not np.allclose(y_, [1.0, 3.5]), "The value comes from the wrong network. The current one only picks. The saved one gives the value."
assert np.allclose(y_, [2.0, 2.5]), f"For the small test the answer is [2.0, 2.5], yours is {y_}."
y_ = np.asarray(double_target(r_, np.array([1.0, 0.0]), now_, sav_, 0.5), float)
assert np.allclose(y_, [1.0, 2.5]), "When done is 1 the target should be only the reward."
g_ = np.random.default_rng(1); a_, b_ = g_.normal(size=(50, 6)), g_.normal(size=(50, 6)); q_, e_ = g_.normal(size=50), g_.integers(2, size=50)
assert np.allclose(double_target(q_, e_, a_, b_, 0.97), [q_[i] + 0.97 * (1 - e_[i]) * b_[i, a_[i].argmax()] for i in range(50)]), "Wrong on a random batch."
`,
wrong:[[['best = q_now.argmax(axis=1)','best = q_saved.argmax(axis=1)']],[['q_saved[np.arange(len(r)), best]','q_now[np.arange(len(r)), best]']],[['gamma * (1 - done) * q_saved[np','gamma * q_saved[np']]],
after:'With unrelated errors the double target is right on average. As the two networks get more alike, it drifts back toward the standard one. A target network is an older copy of the same network, so in practice you get part of the fix.'},

cem:{title:'Maximize Q with the cross-entropy method',
task:'Write `cem`. Each round: draw `n` actions from a Gaussian, clip them to the limits, score them with `q`, keep the best `n_elite`, and set the new mean and standard deviation from those. Return the mean after every round.',
hint:['You need four lines in the loop: sample, score, keep the best, refit.','np.argsort sorts from low to high, so the best ones are the last n_elite indexes. mean(axis=0) and std(axis=0) work on each action number separately.','A = np.clip(mean + std * rng.normal(size=(n, len(low))), low, high); elite = A[np.argsort(q(A))[-n_elite:]]; mean, std = elite.mean(0), elite.std(0) + 0.01'],
starter:r`import numpy as np
import lab

LOW, HIGH = np.array([-1.6, -0.9, -1.5, 0.0]), np.array([1.6, 0.9, 1.5, 1.0])     # x, z, yaw, finger opening
BEST = np.array([0.9, -0.3, 0.6, 0.35])

def q(A):
    """A toy critic: (n, 4) actions in, (n,) values out. One good grasp, worth 1."""
    return np.exp(-0.5 * (((np.atleast_2d(A) - BEST) / [0.35, 0.25, 0.4, 0.2]) ** 2).sum(1))

def cem(q, low, high, rounds, n, n_elite, rng):
    """Return the mean after each round, shape (rounds, number of action numbers)."""
    mean, std = (low + high) / 2, (high - low) / 2
    history = []
    for _ in range(rounds):
        # TODO: sample n actions, clip, score, keep the n_elite best, refit mean and std (add 0.01 to std)
        history.append(mean)
    return np.array(history)

rng = np.random.default_rng(0)
random_best = [q(rng.uniform(LOW, HIGH, size=(256, 4))).max() for _ in range(100)]
cem_best = [q(cem(q, LOW, HIGH, 4, 64, 6, rng)[-1])[0] for _ in range(100)]
print(f"value of the chosen grasp with 256 calls to q.  random: {np.mean(random_best):.2f}   CEM: {np.mean(cem_best):.2f}")
path = cem(q, LOW, HIGH, 5, 64, 6, rng)
print("mean after each round:\n", path.round(2))
lab.show(np.vstack([[0, 0], path[:, :2]]), "red")      # how the aim moves over the table
`,
solution:[[r`        # TODO: sample n actions, clip, score, keep the n_elite best, refit mean and std (add 0.01 to std)
`,r`        A = np.clip(mean + std * rng.normal(size=(n, len(low))), low, high)
        elite = A[np.argsort(q(A))[-n_elite:]]
        mean, std = elite.mean(axis=0), elite.std(axis=0) + 0.01
`]],
check:r`
import numpy as np
lo_, hi_ = np.array([-2.0, 0.0, -1.0]), np.array([2.0, 3.0, 1.0]); c_ = np.array([-1.1, 2.2, 0.4]); seen_ = []
def f_(A):
    A = np.atleast_2d(A); seen_.append(A.copy()); return -((A - c_) ** 2).sum(1)
h_ = np.asarray(cem(f_, lo_, hi_, 6, 80, 8, np.random.default_rng(0)))
assert h_.shape == (6, 3), f"Return one mean per round, shape (6, 3). Yours has shape {h_.shape}."
assert len(seen_) == 6 and all(len(x) == 80 for x in seen_), "Call q once per round, on all n actions together."
assert all((x >= lo_ - 1e-9).all() and (x <= hi_ + 1e-9).all() for x in seen_), "Some actions are outside the limits. Clip them before scoring."
assert np.linalg.norm(h_[-1] - c_) < 0.3, "The mean does not end near the best action. Are you keeping the highest scores?"
s0_, s2_ = seen_[0].std(0), seen_[3].std(0)
assert (s2_ < 0.5 * s0_).all(), "The samples should get closer together each round. Is the standard deviation refitted from the elites?"
for k_ in range(5):
    e_ = seen_[k_][np.argsort(-((seen_[k_] - c_) ** 2).sum(1))[-8:]]
    assert np.allclose(h_[k_], e_.mean(0)), "The mean after a round should be the average of that round's n_elite best actions."
`,
wrong:[[['[-n_elite:]','[:n_elite]']],[['mean, std = elite.mean(axis=0), elite.std(axis=0) + 0.01','mean = elite.mean(axis=0)']],[['np.clip(mean + std * rng.normal(size=(n, len(low))), low, high)','mean + std * rng.normal(size=(n, len(low)))']],[['elite = A[np.argsort(q(A))[-n_elite:]]','elite = A[[q(A).argmax()] * n_elite]']]],
after:'Same number of calls to the critic, better grasp. CEM spends most of its samples where the first round looked good. That is also its risk: if the first round misses a narrow peak, later rounds never go back.'},

huber:{title:'Huber loss: limit what one bad sample can do',
task:'Write `huber`. It returns the loss and its derivative. For $|x|\\le\\delta$ the loss is $x^2/2$. Beyond that it is the straight line $\\delta|x|-\\delta^2/2$, which meets the curve with the same value and slope.',
hint:['Work out the derivative on paper first: one expression inside, a constant with a sign outside.','np.where(condition, inside, outside) chooses for each entry. The slope of |x| is np.sign(x).','loss = np.where(np.abs(x) <= delta, x**2 / 2, delta * np.abs(x) - delta**2 / 2). The derivative is x clipped to the range −delta to delta.'],
starter:r`import numpy as np

def huber(x, delta):
    """x: array of errors Q - y. Return (loss, d loss / d x), both shaped like x."""
    x = np.asarray(x, float)
    # TODO: this is the plain squared error
    return x**2 / 2, x

# Learn one Q-value from noisy targets. The truth is 5. One reading in 50 is a glitch of 200.
rng = np.random.default_rng(0)
y = 5 + rng.normal(size=4000)
y[rng.random(4000) < 0.02] = 200
for name, delta in [("squared error", 1e9), ("Huber, delta = 10", 10), ("Huber, delta = 1", 1)]:
    Q, path = 0.0, []
    for target in y:
        Q -= 0.05 * float(huber(Q - target, delta)[1])
        path.append(Q)
    print(f"{name:18s} average Q: {np.mean(path[1000:]):5.2f}   highest Q: {max(path[1000:]):5.1f}")
`,
solution:[[r`    # TODO: this is the plain squared error
    return x**2 / 2, x`,r`    inside = np.abs(x) <= delta
    loss = np.where(inside, x**2 / 2, delta * np.abs(x) - delta**2 / 2)
    return loss, np.where(inside, x, delta * np.sign(x))`]],
check:r`
import numpy as np
for d_ in (0.5, 1.0, 3.0):
    x_ = np.linspace(-6, 6, 49); L_, g_ = huber(x_, d_); L_, g_ = np.asarray(L_), np.asarray(g_)
    in_ = np.abs(x_) <= d_
    assert np.allclose(L_[in_], x_[in_] ** 2 / 2), "For errors up to delta the loss should be x**2 / 2."
    assert np.allclose(L_[~in_], d_ * np.abs(x_[~in_]) - d_ ** 2 / 2), "Outside delta the loss should be delta * |x| - delta**2 / 2, so that the two pieces meet."
    assert (g_[x_ < -d_] < 0).all(), "For large negative errors the derivative should be negative."
    assert np.abs(g_).max() <= d_ + 1e-9, "The derivative should never be larger than delta."
    assert np.allclose(g_, np.clip(x_, -d_, d_)), "The derivative does not match the loss."
`,
wrong:[[['delta * np.abs(x) - delta**2 / 2)','delta * np.abs(x))']],[['delta * np.sign(x))','delta)']],[['np.where(inside, x, delta * np.sign(x))','x']]],
after:'With squared error, each glitch throws Q far off and the average ends too high. With a small delta a glitch pushes no harder than any other large error. The Huber answer still sits slightly above 5, because the glitches all point the same way.'},

nstep:{title:'n-step targets for a whole trajectory',
task:'Write `n_step_targets`. For each step $t$, add up to `n` discounted rewards, then add $\\gamma^{m}\\max_a Q_{\\bar\\theta}(s_{t+m},a)$ after the $m$ rewards you used. Stop early at a `done` step, and then add no guess. If the log simply ends, use the rewards you have and then the guess.',
hint:['For each t, walk forward one step at a time and keep a running sum. Three things can stop you: done, n rewards used, or the end of the log.','next_max[i] is the guess for the state after step i. If you used rewards t to i, you used m = i − t + 1 of them.','total += gamma**(i - t) * rewards[i]. If dones[i], stop. If i − t + 1 == n or i is the last index, add gamma**(i - t + 1) * next_max[i] and stop.'],
starter:r`import numpy as np

def n_step_targets(rewards, dones, next_max, gamma, n):
    """All arrays have length T. next_max[i] is max over a of Q_target(state after step i, a). Return T targets."""
    T = len(rewards)
    y = np.zeros(T)
    for t in range(T):
        # TODO: this is the one-step target. Use up to n rewards.
        y[t] = rewards[t] + (0 if dones[t] else gamma * next_max[t])
    return y

# The corridor: 7 moves to the goal, reward 1 at the end. The target network is refreshed after each sweep.
rewards, dones = np.array([0, 0, 0, 0, 0, 0, 1.0]), np.array([False] * 6 + [True])
for n in [1, 2, 4, 7]:
    V, refreshes = np.zeros(8), 0
    while V[0] == 0 and refreshes < 20:
        V[:7] = n_step_targets(rewards, dones, V[1:].copy(), 0.95, n)
        refreshes += 1
    print(f"n = {n}   target copies needed: {refreshes - 1}   value of the start: {V[0]:.3f}")
`,
solution:[[r`        # TODO: this is the one-step target. Use up to n rewards.
        y[t] = rewards[t] + (0 if dones[t] else gamma * next_max[t])
`,r`        for i in range(t, min(t + n, T)):
            y[t] += gamma ** (i - t) * rewards[i]
            if dones[i]:
                break
            if i == t + n - 1 or i == T - 1:
                y[t] += gamma ** (i - t + 1) * next_max[i]
`]],
check:r`
import numpy as np
R_, D_, M_ = np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4, bool), np.array([10.0, 20.0, 30.0, 40.0])
y_ = np.asarray(n_step_targets(R_, D_, M_, 0.5, 2), float)
assert not np.isclose(y_[0], 1 + 1 + 0.5 * 20), "The guess after n rewards needs the discount gamma**n, one power more than the last reward."
assert np.isclose(y_[0], 1 + 0.5 * 2 + 0.25 * 20), f"With n=2 and gamma=0.5 the first target is 1 + 0.5*2 + 0.25*20 = 7, yours is {y_[0]:g}."
assert np.isclose(y_[3], 4 + 0.5 * 40), "At the end of the log only one reward is left. Use it, then add gamma times the guess."
E_ = np.array([False, True, False, False]); y_ = np.asarray(n_step_targets(R_, E_, M_, 0.5, 3), float)
assert np.isclose(y_[0], 1 + 0.5 * 2), "Step 1 ended the episode. The target for step 0 should stop there, with no guess and no rewards from the next episode."
g_ = np.random.default_rng(0)
for n_ in (1, 3, 5, 50):
    T_ = 30; r_, d_, m_ = g_.normal(size=T_), g_.random(T_) < 0.15, g_.normal(size=T_); want_ = []
    for t_ in range(T_):
        e_ = min(t_ + n_, T_); hit_ = np.flatnonzero(d_[t_:e_]); e_ = t_ + hit_[0] + 1 if len(hit_) else e_
        want_.append((0.9 ** np.arange(e_ - t_) * r_[t_:e_]).sum() + (0 if len(hit_) else 0.9 ** (e_ - t_) * m_[e_ - 1]))
    assert np.allclose(n_step_targets(r_, d_, m_, 0.9, n_), want_), f"Wrong on a random trajectory with n={n_}."
`,
wrong:[[['gamma ** (i - t + 1) * next_max[i]','gamma ** (i - t) * next_max[i]']],[['            if dones[i]:\n                break\n','']],[['if i == t + n - 1 or i == T - 1:','if i == t + n - 1:']]],
after:'Each refresh carries the reward n cells back, so 7 moves need 6 copies with n = 1 and 1 copy with n = 4. Remember the catch: the rewards in the middle came from the policy that collected the data.'}};
