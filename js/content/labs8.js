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

target:{title:'How old is the target?',
task:'Write the update inside `follow`. `phi[t]` is the current weight after step $t$, one number per step. Fill in the target weight for every step. In "hard" mode it copies `phi[t]` whenever $t$ is a multiple of `N`, and holds its value otherwise. In "polyak" mode it blends: $\\phi\'\\leftarrow\\tau\\phi\'+(1-\\tau)\\phi$. The test then feeds in a clock, so that clock minus target is the age of the target.',
hint:['Hard mode is sample and hold. Polyak mode is a low-pass filter, like the one you put on a noisy sensor.','Each step needs only phi[t] and target[t - 1]. In hard mode, t % N == 0 is True on every Nth step.','if mode == "hard": target[t] = phi[t] if t % N == 0 else target[t - 1]. Otherwise target[t] = tau * target[t - 1] + (1 - tau) * phi[t].'],
starter:r`import numpy as np

def follow(phi, mode, N=None, tau=None):
    """phi: (T,) the current weight after each step.
    Return the target weight after each step, also (T,)."""
    target = np.zeros(len(phi))
    target[0] = phi[0]
    for t in range(1, len(phi)):
        # TODO: "hard" copies phi[t] on every Nth step.
        # "polyak" blends in a little of phi[t] on every step.
        target[t] = target[t - 1]
    return target

T = 10000
# a "weight" that is simply the step number, and one that learns and jitters
clock = np.arange(T, dtype=float)
rng = np.random.default_rng(0)
weight = 1 - np.exp(-clock / 2000) + 0.1 * rng.normal(size=T)
print("                   age of the target, in steps     biggest jump")
print("                   newest   average   oldest       in one step")
for mode, settings in [("hard", dict(N=1)), ("hard", dict(N=1000)),
                       ("polyak", dict(tau=0.99)), ("polyak", dict(tau=0.998)), ("polyak", dict(tau=0.999))]:
    age = (clock - follow(clock, mode, **settings))[8000:]
    jump = np.abs(np.diff(follow(weight, mode, **settings)[8000:])).max()
    print(f"{mode:6s} {str(settings):14s} {age.min():4.0f} {age.mean():9.0f} {age.max():8.0f} {jump:16.4f}")
`,
solution:[['        # TODO: "hard" copies phi[t] on every Nth step.\n        # "polyak" blends in a little of phi[t] on every step.\n        target[t] = target[t - 1]','        if mode == "hard":\n            target[t] = phi[t] if t % N == 0 else target[t - 1]\n        else:\n            target[t] = tau * target[t - 1] + (1 - tau) * phi[t]']],
check:r`
import numpy as np
g_ = np.random.default_rng(5); p_ = g_.normal(size=40)
h_ = np.asarray(follow(p_, "hard", N=10), float)
assert h_.shape == (40,), f"Return one target per step, shape (40,). Yours has shape {h_.shape}."
assert np.allclose(h_[:10], p_[0]), "With N=10 the target should stay at phi[0] until step 10."
assert not np.allclose(h_[10:20], p_[9]), "At step 10 the target should copy phi[10], the newest weight. Yours copied phi[9]."
assert np.isclose(h_[10], p_[10]), "With N=10, step 10 should copy the current weight phi[10]."
assert np.allclose(h_[11:20], p_[10]), "Between copies the target should hold still. Yours changes after step 10."
assert np.allclose(h_, p_[np.arange(40) // 10 * 10]), "Hard mode should copy again at steps 20 and 30."
k_ = np.asarray(follow(p_, "polyak", tau=0.9), float); want_ = [p_[0]]; swap_ = [p_[0]]; late_ = [p_[0]]
for t_ in range(1, 40):
    want_.append(0.9 * want_[-1] + 0.1 * p_[t_]); swap_.append(0.1 * swap_[-1] + 0.9 * p_[t_]); late_.append(0.9 * late_[-1] + 0.1 * p_[t_ - 1])
assert not np.allclose(k_, swap_), "tau is swapped. With tau = 0.9 the target should keep 90% of its old value on each step."
assert not np.allclose(k_, late_), "You blend in phi[t - 1]. The target should see the newest weight, phi[t]."
assert np.allclose(k_, want_), "Polyak mode should give tau * (old target) + (1 - tau) * phi[t] on every step."
`,
wrong:[[['t % N == 0','t >= N']],[['tau * target[t - 1] + (1 - tau) * phi[t]','(1 - tau) * target[t - 1] + tau * phi[t]']],[['target[t] = phi[t] if','target[t] = phi[t - 1] if']],[['tau * target[t - 1] + (1 - tau) * phi[t]','tau * target[0] + (1 - tau) * phi[t]']]],
after:'A hard copy is anywhere from 0 to N − 1 steps old, and it jumps. Polyak is always about 1 / (1 − tau) steps old, and it glides. For the same average age, tau = 0.998 matches N = 1,000. In your own training code, copy the numbers and not only the name: after target = phi, both names point to the same NumPy array, and the lag is gone.'},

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

double:{title:'Two tables, so that luck does not count twice',
task:'Write `double_q_step`, the original double Q-learning with two tables. Flip a coin to choose which table to change. That table picks the best next action, the <b>other</b> table says what it is worth: $Q_A(s,a)\\leftarrow r+\\gamma Q_B\\big(s\',\\arg\\max_{a\'}Q_A(s\',a\')\\big)$, or the same with A and B swapped. Move the entry a fraction `ALPHA` toward that target. If the episode ended, the target is only the reward.',
hint:['Write the case where QA changes first. The other case is the same code with the two names swapped.','After the coin flip you can swap the names: QA, QB = QB, QA. The rest then only has to handle QA. Assigning to QA[s, a] changes the table itself.','best = QA[s2].argmax(). The target is r if done, else r + GAMMA * QB[s2, best]. Then QA[s, a] += ALPHA * (target - QA[s, a]).'],
starter:r`import numpy as np
ALPHA, GAMMA = 0.1, 0.9

def single_q_step(QA, QB, s, a, r, s2, done, rng):
    """Ordinary Q-learning. It uses only one table."""
    future = 0 if done else GAMMA * QA[s2].max()
    QA[s, a] += ALPHA * (r + future - QA[s, a])

def double_q_step(QA, QB, s, a, r, s2, done, rng):
    """QA, QB: (states, actions). Change one entry of ONE table, in place."""
    # TODO: flip a coin with rng.random(). One table picks, the other judges.
    pass

# State 0: go to the feeder (action 0, always worth 0) or to a messy bin (action 1).
# State 1: the bin, with 10 possible grasps. Each is worth -0.1 on average,
# but single results vary a lot. So the feeder is right.
# With 10% random moves, a good learner goes to the bin on 5% of its trips.
def train(q_step, seed, trips=300):
    rng, QA, QB, to_bin = np.random.default_rng(seed), np.zeros((2, 10)), np.zeros((2, 10)), []
    for _ in range(trips):
        q = (QA + QB)[0, :2]
        go = int(rng.integers(2)) if rng.random() < 0.1 or q[0] == q[1] else int(q.argmax())
        q_step(QA, QB, 0, go, 0.0, 1, go == 0, rng)
        if go:
            grasp = int(rng.integers(10)) if rng.random() < 0.1 else int((QA + QB)[1].argmax())
            q_step(QA, QB, 1, grasp, rng.normal(-0.1, 1.0), 0, True, rng)
        to_bin.append(go)
    return to_bin

print("share of trips to the bin, average of 60 robots")
for name, q_step in [("one table", single_q_step), ("two tables", double_q_step)]:
    share = np.mean([train(q_step, seed) for seed in range(60)], axis=0)
    print(f"  {name:11s} trips 1 to 100: {share[:100].mean():4.0%}    trips 201 to 300: {share[200:].mean():4.0%}")
`,
solution:[['    # TODO: flip a coin with rng.random(). One table picks, the other judges.\n    pass\n','    if rng.random() < 0.5:\n        QA, QB = QB, QA\n    best = QA[s2].argmax()\n    target = r if done else r + GAMMA * QB[s2, best]\n    QA[s, a] += ALPHA * (target - QA[s, a])\n']],
check:r`
import numpy as np
g_ = np.random.default_rng(2); T_ = [np.array([[1.0, 2.0, 3.0], [5.0, 0.0, 1.0]]), np.array([[4.0, 0.6, 2.0], [2.0, 9.0, 4.0]])]
def try_(tables, r, done):
    new_ = [t.copy() for t in tables]; double_q_step(new_[0], new_[1], 0, 1, r, 1, done, g_)
    ch_ = [np.abs(n - t) > 1e-12 for n, t in zip(new_, tables)]
    assert ch_[0].any() or ch_[1].any(), "Nothing changed. Write into the table itself: QA[s, a] += ..."
    assert not (ch_[0].any() and ch_[1].any()), "Both tables changed. Flip a coin and change only one of them."
    i_ = int(ch_[1].any()); assert ch_[i_].sum() == 1 and ch_[i_][0, 1], "Only the entry for the state and action that were tried, [s, a], should change."
    return i_, (new_[i_][0, 1] - tables[i_][0, 1]) / ALPHA + tables[i_][0, 1]
who_ = []
for _ in range(80):          # A picks action 0 and B says 2. B picks action 1 and A says 0.
    i_, y_ = try_(T_, 1.0, False); who_.append(i_); n_ = "AB"[i_]; own_, other_ = T_[i_][1], T_[1 - i_][1]
    assert not np.isclose(y_, 1 + GAMMA * own_.max()), f"Table {n_} picks the action and also says what it is worth. That is ordinary Q-learning. Read the value from the other table."
    assert not np.isclose(y_, 1 + GAMMA * other_.max()), f"You change table {n_}, so table {n_} has to pick the action. Here the other table both picks and judges."
    old_, goal_ = T_[i_][0, 1], 1 + GAMMA * other_[own_.argmax()]
    assert goal_ == 1 or not np.isclose(y_, 1 + other_[own_.argmax()]), "The value of the next state is not discounted. Multiply it by GAMMA."
    assert np.isclose(y_, goal_), f"In the test, table {n_} holds {old_:g} and the target is {goal_:g}. With ALPHA = {ALPHA} the entry should become {old_ + ALPHA * (goal_ - old_):g}. Yours became {old_ + ALPHA * (y_ - old_):g}."
assert 15 < who_.count(0) < 65, f"In 80 calls table A changed {who_.count(0)} times. Each table should get about half of the updates."
for _ in range(20):
    assert np.isclose(try_(T_, 0.7, True)[1], 0.7), "When done is True there is no next state, so the target is only the reward."
for _ in range(60):
    R_ = [g_.normal(size=(2, 6)), g_.normal(size=(2, 6))]; i_, y_ = try_(R_, 0.3, False)
    assert np.isclose(y_, 0.3 + GAMMA * R_[1 - i_][1, R_[i_][1].argmax()]), "Wrong on random tables. The table that changes picks the action, and the target uses exactly what the other table says about it."
`,
wrong:[[['QB[s2, best]','QA[s2, best]']],[['best = QA[s2].argmax()','best = QB[s2].argmax()']],[['    if rng.random() < 0.5:\n        QA, QB = QB, QA\n','']],[['target = r if done else r + GAMMA','target = r + GAMMA']],[['QA[s, a] += ALPHA * (target - QA[s, a])','QA[s, a] += ALPHA * (target - QA[s, a]); QB[s, a] += ALPHA * (target - QB[s, a])']]],
after:'With one table, a few lucky grasps make the bin look better than the feeder, and the robot keeps going back to it. With two tables, the luck of one is not shared by the other. A deep network has millions of weights, so nobody wants to train two from scratch for this. The usual shortcut is to let the target network be the judge.'},

actor:{title:'Train an actor to climb Q',
task:'Write `actor_step`, step 5 of DDPG. The actor is $\\mu_\\theta(s)=\\theta\\,f(s)$: a small matrix times three features of the state. For each state in the batch, look up the slope $dQ/da$ at the action the actor chooses now. Then use the chain rule: the gradient for $\\theta$ is the outer product of that slope and $f(s)$. Average over the batch, and step <b>uphill</b>.',
hint:['Go state by state: action, slope at that action, gradient for theta.','theta has shape (2, 3), the slope has shape (2,), and features(s) has shape (3,). np.outer(slope, features(s)) has the shape of theta.','Start with grad = np.zeros_like(theta). In the loop: a = theta @ features(s), then grad += np.outer(dq_da(s, a), features(s)) / len(states). At the end return theta + BETA * grad.'],
starter:r`import numpy as np
import lab
BETA = 0.1

# A part lies somewhere on a belt, s from -1 to 1.
# The action is where to grasp: x and z on the table.
def best_grasp(s):
    return np.array([1.5 * s, 0.7 - 1.1 * s**2])

def q(s, a):
    """A toy critic that is already trained. The best grasp is worth 1."""
    return float(np.exp(-0.5 * np.sum((a - best_grasp(s)) ** 2) / 0.6**2))

def dq_da(s, a):
    """How q changes when each action number goes up a little, shape (2,)."""
    return -(a - best_grasp(s)) / 0.6**2 * q(s, a)

def features(s):
    return np.array([1.0, s, s**2])

def actor_step(theta, states):
    """theta: (2, 3). The action in state s is theta @ features(s).
    Return the new theta."""
    # TODO: average the gradient over the states, then step uphill by BETA
    return theta

rng = np.random.default_rng(0)
belt = np.linspace(-1, 1, 41)
score = lambda theta: np.mean([q(s, theta @ features(s)) for s in belt])
search = np.mean([max(q(s, a) for a in rng.uniform([-1.9, -1.2], [1.9, 1.2], size=(16, 2))) for s in belt])
print(f"best of 16 random grasps: average q {search:.2f}, 16 calls to the critic per decision")
theta = np.zeros((2, 3))
for step in range(501):
    if step in (0, 10, 50, 500):
        print(f"actor after {step:3d} steps:    average q {score(theta):.2f}, no calls to the critic")
    theta = actor_step(theta, rng.uniform(-1, 1, size=8))
lab.show(np.array([best_grasp(s) for s in belt]), "black")   # the best grasps
lab.show(np.array([theta @ features(s) for s in belt]), "red")   # what the actor does
`,
solution:[['    # TODO: average the gradient over the states, then step uphill by BETA\n    return theta','    grad = np.zeros_like(theta)\n    for s in states:\n        a = theta @ features(s)\n        grad += np.outer(dq_da(s, a), features(s)) / len(states)\n    return theta + BETA * grad']],
check:r`
import numpy as np
g_ = np.random.default_rng(4); th_ = g_.normal(size=(2, 3)) * 0.4; S_ = g_.uniform(-1, 1, 6)
q_ = lambda s, a: np.exp(-0.5 * ((a[0] - 1.5 * s) ** 2 + (a[1] - 0.7 + 1.1 * s**2) ** 2) / 0.36)
J_ = lambda T: np.mean([q_(s, T @ np.array([1.0, s, s**2])) for s in S_])
num_ = np.zeros((2, 3))
for i_ in range(2):
    for j_ in range(3):
        e_ = np.zeros((2, 3)); e_[i_, j_] = 1e-5; num_[i_, j_] = (J_(th_ + e_) - J_(th_ - e_)) / 2e-5
in_ = th_.copy(); new_ = actor_step(in_, S_.copy()); assert new_ is not None, "Return the new theta."
new_ = np.asarray(new_, float); assert new_.shape == (2, 3), f"theta should keep its shape (2, 3). Yours has shape {new_.shape}."
d_ = (new_ - th_) / 0.1
assert not np.allclose(d_, 0), "theta did not change."
assert not np.allclose(d_, -num_, atol=1e-5), "The step goes downhill. The actor wants more Q, so add the gradient."
assert not np.allclose(d_, 6 * num_, atol=1e-5), "The step is as many times too large as there are states. Average over the batch."
one_ = lambda s, a: np.outer(-(a - np.array([1.5 * s, 0.7 - 1.1 * s**2])) / 0.36 * q_(s, a), [1.0, s, s**2])
assert not np.allclose(d_, np.mean([one_(s, np.zeros(2)) for s in S_], 0), atol=1e-5), "The slope has to be taken at the action that the actor chooses now, theta @ features(s)."
assert np.allclose(d_, num_, atol=1e-5), "The step does not match a numerical gradient of the average Q. For each state: slope at the actor's own action, outer product with features(s), then the average."
`,
wrong:[[['theta + BETA * grad','theta - BETA * grad']],[[' / len(states)\n','\n']],[['a = theta @ features(s)','a = np.zeros(2)']],[['    for s in states:\n','    for s in states[:1]:\n']]],
after:'The search pays for 16 critic calls in every state, every time. The actor pays during training, and then answers with one pass of its own. The red path lies on the black one here because this critic has one hill per state and is never wrong. With two hills the actor climbs the nearer one, and with a wrong critic it climbs the mistake.'},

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
    T_ = 30; r_, d_, m_ = g_.normal(size=T_), g_.random(T_) < 0.15, g_.normal(size=T_); want_ = []; d_[-1] = False
    for t_ in range(T_):
        e_ = min(t_ + n_, T_); hit_ = np.flatnonzero(d_[t_:e_]); e_ = t_ + hit_[0] + 1 if len(hit_) else e_
        want_.append((0.9 ** np.arange(e_ - t_) * r_[t_:e_]).sum() + (0 if len(hit_) else 0.9 ** (e_ - t_) * m_[e_ - 1]))
    assert np.allclose(n_step_targets(r_, d_, m_, 0.9, n_), want_), f"Wrong on a random trajectory with n={n_}."
`,
wrong:[[['gamma ** (i - t + 1) * next_max[i]','gamma ** (i - t) * next_max[i]']],[['            if dones[i]:\n                break\n','']],[['if i == t + n - 1 or i == T - 1:','if i == t + n - 1:']]],
after:'Each refresh carries the reward n cells back, so 7 moves need 6 copies with n = 1 and 1 copy with n = 4. Remember the catch: the rewards in the middle came from the policy that collected the data.'}};
