// Python exercises for Lecture 22. Each has: task, starter, solution, hint, check, wrong answers the check must catch.
const r=String.raw;
export const labs={
correction:{title:'Teach the policy which moves are fake',
task:'The simulator does not know that the real cell has a clamp. Write `correction`: turn counts of real and simulated transitions into $\\Delta r(s,a,s\')$ with two classifiers. The first sees $(s,a,s\')$. The second sees only $(s,a)$. The planner then trains in the simulator with your correction added to the reward.',
hint:['A classifier fitted by counting is just a share: of all rows that look like this, how many are real? Do it once per (s, a, s_next) and once per (s, a), where you first sum the counts over s_next.','p1 = real / (real + sim). For the second one, use real.sum(2, keepdims=True) and the same for sim. The chance of "simulated" is 1 minus the chance of "real".','return np.log(p1) - np.log(p2) - np.log(1 - p1) + np.log(1 - p2)'],
starter:r`import numpy as np
import lab, lab22
rng = np.random.default_rng(0)

def correction(real, sim):
    """real, sim: counts of each transition, shape (tile, move, next tile).
    Return delta_r with the same shape."""
    real, sim = real + 0.1, sim + 0.1      # a tenth of a count, so no log of 0
    # TODO: p1 = p(real | s, a, s_next) and p2 = p(real | s, a), then combine the four logs
    return np.zeros(real.shape)

real = lab22.tries("real", 30, rng)        # expensive: 30 per move
sim = lab22.tries("simulator", 1000, rng)  # free
dr = correction(real, sim)
for name, extra in [("no correction", 0 * dr), ("your correction", dr)]:
    policy = lab22.plan(extra)               # trained in the simulator only
    promised, got = lab22.walk(policy, "simulator"), lab22.walk(policy, "real")
    end = f"{len(got) - 1} moves" if got[-1] == lab22.GOAL else "stuck at clamp"
    print(f"{name:16s} simulator: {len(promised) - 1} moves   real arm: {end}")
print("delta_r of the move into the clamp:", dr[30, 0, 31].round(1))
print("delta_r of a free move:            ", dr[28, 0, 29].round(1))
if len(got) > 1: lab.show(lab22.table(got), "red")
`,
solution:[['    # TODO: p1 = p(real | s, a, s_next) and p2 = p(real | s, a), then combine the four logs\n    return np.zeros(real.shape)',`    p1 = real / (real + sim)
    r2, s2 = real.sum(2, keepdims=True), sim.sum(2, keepdims=True)
    p2 = r2 / (r2 + s2)
    return np.log(p1) - np.log(p2) - np.log(1 - p1) + np.log(1 - p2)`]],
check:r`
import numpy as np
g = np.random.default_rng(3); A_, B_ = g.integers(0, 40, (6, 4, 6)).astype(float), g.integers(0, 400, (6, 4, 6)).astype(float)
got = np.asarray(correction(A_, B_), float)
assert got.shape == A_.shape, f"Return one number per (tile, move, next tile), shape {A_.shape}. Yours has shape {got.shape}."
a_, b_ = A_ + 0.1, B_ + 0.1
assert np.isfinite(got).all(), "Some corrections are nan or infinite. p1 and p2 are chances between 0 and 1: real / (real + sim), not real / sim."
one = np.log(a_ / b_); want = one - np.log(a_.sum(2, keepdims=True) / b_.sum(2, keepdims=True))
assert np.abs(got).max() > 1e-6, "All corrections are 0. Fill in the TODO."
assert not np.allclose(got, one, atol=1e-6), "This uses only the first classifier. Moves with few real tries look fake even where the dynamics are the same. Subtract the second classifier."
assert not np.allclose(got, -want, atol=1e-6), "The sign is the wrong way round. A transition that only happens in the simulator must get a minus."
assert np.allclose(got, want, atol=1e-6), "The numbers do not match log p_real(s'|s,a) - log p_sim(s'|s,a). Check that you sum over next tiles for the second classifier and use both real and simulated terms."
`,
wrong:[[['return np.log(p1) - np.log(p2) - np.log(1 - p1) + np.log(1 - p2)','return np.log(p1) - np.log(1 - p1)']],
[['return np.log(p1) - np.log(p2) - np.log(1 - p1) + np.log(1 - p2)','return np.log(1 - p1) - np.log(1 - p2) - np.log(p1) + np.log(p2)']],
[['return np.log(p1) - np.log(p2) - np.log(1 - p1) + np.log(1 - p2)','return np.log(p1) - np.log(p2)']],
[['real.sum(2, keepdims=True), sim.sum(2, keepdims=True)','real.sum(1, keepdims=True), sim.sum(1, keepdims=True)']]],
after:'The correction for the free move is close to 0, although there are 33 times more simulated tries. That is the work of the second classifier. The move into the clamp gets a large minus, so going around is now the best plan in the simulator too, and it works on the real arm. Change the 30 real tries to 1 and run it again. With so little data the correction is mostly noise.'},

metatrain:{title:'Learn how much to trust three tries',
task:'Each new part needs its own grip force. A learner sees three noisy tries $\\mathcal D^{tr}$ and guesses the force $\\phi=f_\\theta(\\mathcal D^{tr})$. It has two settings $\\theta=(m,k)$: a usual force $m$, and how many tries that prior knowledge is worth, $k$. Write `meta_train`: find the $\\theta$ with the lowest total test loss over all earlier parts. The loss of a part is the mean squared error of the guess on $\\mathcal D^{ts}$.',
hint:['For one theta: go through all parts, adapt on the training tries, and score the guess on tries the learner has not seen.','For each (D_tr, D_ts): phi = adapt(theta, D_tr), then add the mean of (D_ts - phi)**2 to the loss of this theta.','loss = sum(np.mean((D_ts - adapt(theta, D_tr)) ** 2) for D_tr, D_ts in parts)'],
starter:r`import numpy as np
rng = np.random.default_rng(0)

def adapt(theta, D_tr):
    """f_theta: average the tries, with the usual force m as k extra tries."""
    m, k = theta
    return (D_tr.sum() + k * m) / (len(D_tr) + k)

def make_part(rng):
    """One part with its own right force: 3 training and 3 test tries, in newtons."""
    force = 20 + 3 * rng.normal()
    tries = force + 6 * rng.normal(size=6)
    return tries[:3], tries[3:]

def meta_train(parts, thetas):
    """parts: list of (D_tr, D_ts). thetas: list of (m, k). Return the best."""
    best, best_loss = None, np.inf
    for theta in thetas:
        loss = np.inf
        # TODO: total test loss of this theta over all parts, after adapting to each part
        if loss < best_loss:
            best, best_loss = theta, loss
    return best

parts = [make_part(rng) for _ in range(300)]
thetas = [(m, k) for m in range(10, 31, 2)
          for k in (0, 0.5, 1, 2, 4, 8, 16, 1000)]
theta = meta_train(parts, thetas)
print("meta-learned theta: usual force, worth k tries =", theta)

new = [make_part(rng) for _ in range(4000)]          # parts it has never seen
def miss(theta):
    square = np.mean([(adapt(theta, a) - b.mean()) ** 2 for a, b in new])
    return np.sqrt(square - 36 / 3)                  # take out the noise of b.mean()
print("error on new parts")
print("  plain average of 3 tries:", miss((0, 0)).round(2), "N")
if theta:
    print("  always the usual force:  ", miss((theta[0], 1e9)).round(2), "N")
    print("  meta-learned:            ", miss(theta).round(2), "N")
`,
solution:[['        loss = np.inf\n        # TODO: total test loss of this theta over all parts, after adapting to each part',`        loss = 0
        for D_tr, D_ts in parts:
            phi = adapt(theta, D_tr)
            loss += np.mean((D_ts - phi) ** 2)`]],
check:r`
import numpy as np
g = np.random.default_rng(5); P_ = [make_part(g) for _ in range(150)]; T_ = [(5, 0.5)] + [(m, k) for m in range(12, 29, 2) for k in (0, 0.5, 1, 2, 4, 8, 20, 1000)]
def L_(f): return min(T_, key=lambda th: sum(f(th, a, b) for a, b in P_))
want = L_(lambda th, a, b: np.mean((b - adapt(th, a)) ** 2)); got = meta_train(P_, T_)
assert got is not None, "meta_train returns None. Compute the loss of each theta, so that one of them can win."
assert tuple(got) in T_, "Return one of the given thetas, a pair (m, k)."
assert tuple(got) != T_[0], "Every theta got the same loss, so the first one won. The guess phi must come from adapt(theta, D_tr), so that m and k matter."
if tuple(got) != want:
    assert tuple(got) != L_(lambda th, a, b: np.mean((a - adapt(th, a)) ** 2)), "This scores the guess on the same tries it adapted to. Then k = 0 always wins and nothing is learned about new tries. Score on D_ts."
    assert tuple(got) != L_(lambda th, a, b: np.mean((b - adapt(th, b)) ** 2)), "This adapts on the test tries. The learner may only see D_tr."
    assert tuple(got) != L_(lambda th, a, b: np.mean((b - th[0]) ** 2)), "This never adapts to the part. Use adapt(theta, D_tr) to get phi."
assert tuple(got) == want, f"For the test parts the best theta is {want}, yours is {tuple(got)}. Add up the loss over all parts for each theta."
Q_ = [(np.array([10., 10, 10]), np.array([30., 30, 30])), (np.array([20., 20, 20]), np.array([20., 20, 20])), (np.array([22., 22, 22]), np.array([20., 20, 20]))]
assert tuple(meta_train(Q_, [(20, 0), (20, 1000)])) == (20, 1000) and tuple(meta_train(Q_[:0:-1] , [(20, 0), (21, 1000)])) == (21, 1000), "The loss has to add up the squared errors of all parts, not only the last one."
R_ = [(np.array([20., 20, 20]), np.array([20., 26, 29]))]
assert tuple(meta_train(R_, [(20, 5), (30, 5)])) == (30, 5) and tuple(meta_train([(a, b[::-1]) for a, b in R_], [(20, 5), (30, 5)])) == (30, 5), "Score the guess on all the test tries of a part, not on one of them."
`,
wrong:[[['loss += np.mean((D_ts - phi) ** 2)','loss += np.mean((D_tr - phi) ** 2)']],[['phi = adapt(theta, D_tr)','phi = theta[0]']],[['phi = adapt(theta, D_tr)','phi = adapt(theta, D_ts)']],[['loss += np.mean((D_ts - phi) ** 2)','loss = np.mean((D_ts - phi) ** 2)']]],
after:'The learned k is 4: the usual force counts as much as four tries. That fits the numbers in make_part: tries are noisy (6 N) and parts differ less (3 N), and the ideal value is 36/9 = 4. The meta-learned guess beats both extremes. Now make the parts differ a lot (12 instead of 3) and k drops towards 0, because then the usual force says little.'},

memory:{title:'Run a policy that remembers',
task:'`net` is the trained network from the demo. Write `run_task`: one task with 6 tries. Every try, feed the network its last action and reward plus its hidden state, sample a tray, and collect the reward. The hidden state must survive from try to try. The network was trained beforehand, and its weights are stored in lab22.',
hint:['Two things are carried through the loop: the hidden state h and the input x. Both start fresh for a new task and are never reset inside it.','p, h = net.step(x, h) gives the chances and the new hidden state. Sample a = rng.choice(4, p=p). The reward is 1.0 if a == part.','At the end of each try, build the next input: x = lab22.encode(a, r)'],
starter:r`import numpy as np
import lab22

def run_task(net, part, rng, tries=6):
    """The part stays in tray number "part". Return the rewards, one per try."""
    h = np.zeros(net.size)
    x = lab22.first_input()
    rewards = []
    for k in range(tries):
        # TODO: one try. Use the network, sample a tray, get the reward, prepare the next input
        rewards.append(0.0)
    return rewards

rng = np.random.default_rng(0)
net = lab22.Net()
R = np.array([run_task(net, i % 4, rng) for i in range(1200)])
print("share of tries that find the part")
for k, v in enumerate(R.mean(0)):
    print(f"  try {k + 1}: {v:5.0%}  " + "#" * int(40 * v))
print("total reward per task:", R.sum(1).mean().round(2))
print("guessing gets 1.5, the best possible is 4.5")
`,
solution:[['        # TODO: one try. Use the network, sample a tray, get the reward, prepare the next input\n        rewards.append(0.0)',`        p, h = net.step(x, h)
        a = rng.choice(4, p=p)
        r = 1.0 if a == part else 0.0
        rewards.append(r)
        x = lab22.encode(a, r)`]],
check:r`
import numpy as np, lab22
class Spy_:
    size = 20
    def __init__(self): self.log = []
    def step(self, x, h):
        k = len(self.log); self.log.append((np.array(x, float), np.array(h, float))); q = np.zeros(4); q[(2 * k + 1) % 4 if k < 2 else k % 4] = 1; return q, np.full(20, k + 1.0)
s_ = Spy_(); out = [float(v) for v in run_task(s_, 3, np.random.default_rng(1), 6)]
assert len(s_.log) == 6, f"Call net.step once per try. For 6 tries it was called {len(s_.log)} times."
assert all(s_.log[k][1][0] == k for k in range(6)), "The hidden state is lost between tries. Pass the h that the last step returned, and do not reset it inside the task."
want = [0., 1., 0., 1., 0., 0.]; acts = [1, 3, 2, 3, 0, 1]
assert out == want, f"With the part in tray 3 and tries at trays {acts}, the rewards should be {want}. Yours are {out}."
for k in range(1, 6):
    x_, w_ = s_.log[k][0], lab22.encode(acts[k - 1], want[k - 1])
    assert not np.allclose(x_, lab22.first_input()), "The input never changes. After each try, encode the action and the reward for the next step."
    assert np.allclose(x_, w_), "The next input is wrong. It must hold the action AND the reward of the try that just happened."
assert len(run_task(Spy_(), 3, np.random.default_rng(1), 4)) == 4, "Use the argument tries for the number of tries. With tries=4 there must be 4 rewards."
class Mix_(Spy_):
    def step(self, x, h): return np.array([0.6, 0.4, 0.0, 0.0]), h
g_ = np.random.default_rng(3); m_ = np.mean([run_task(Mix_(), 1, g_) for _ in range(150)])
assert m_ > 0.05, "This always takes the most likely tray. Sample from the chances p, as the network did in training."
assert abs(m_ - 0.4) < 0.08, f"A tray with chance 40% should be tried 40% of the time. Yours: {m_:.0%}."
r_ = np.random.default_rng(2); t_ = np.mean([sum(run_task(lab22.Net(), i % 4, r_)) for i in range(600)])
assert t_ > 4.3, f"The total reward should be close to 4.5 per task, yours is {t_:.2f}. Sample the tray with the chances p."
`,
wrong:[[['        p, h = net.step(x, h)','        p, _ = net.step(x, h)']],[['        x = lab22.encode(a, r)','']],[['x = lab22.encode(a, r)','x = lab22.encode(a, 0.0)']],[['rng.choice(4, p=p)','rng.integers(4)']],[['rng.choice(4, p=p)','int(p.argmax())']]],
after:'Read the shares: 25%, 50%, 75%, then almost 100%. The network does not go back to an empty tray, and after three misses it knows where the part must be. No weight changed while it did that. All of the learning about this task happened in the 20 numbers of h.'},

maml:{title:'Write the MAML gradient',
task:'Each task $i$ has a reward $J_i(\\theta)=-\\tfrac12(\\theta-g_i)^\\top H_i(\\theta-g_i)$. Write `maml_gradient`: the gradient with respect to $\\theta$ of the reward <b>after</b> one adaptation step, $\\sum_i J_i(\\theta+\\alpha\\nabla J_i(\\theta))$. Here the second derivative of $J_i$ is simply $-H_i$.',
hint:['Chain rule. The adapted point is after = theta + alpha * grad_J(theta, i). You need the gradient of J at that point, times how that point moves when theta moves.','d(after)/d(theta) = I + alpha * (second derivative of J_i) = I - alpha * H[i].','total += (np.eye(2) - alpha * H[i]) @ grad_J(after, i)'],
starter:r`import numpy as np
import lab

# Three goals on the table. H says how sharply the reward falls off around each.
G = [np.array([1.5, -0.7]), np.array([-1.5, -0.4]), np.array([-0.2, 1.0])]
H = [np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([[0.6, 0.0], [0.0, 1.0]]),
     np.array([[3.0, -1.0], [-1.0, 4.0]])]

def J(theta, i):
    return -0.5 * (theta - G[i]) @ H[i] @ (theta - G[i])

def grad_J(theta, i):
    return -H[i] @ (theta - G[i])

def maml_gradient(theta, alpha):
    """Gradient of sum_i J_i(theta + alpha * grad J_i(theta)) for theta."""
    total = np.zeros(2)
    for i in range(len(G)):
        # TODO: adapt to task i, take the gradient there, and bring it back to theta
        pass
    return total

def pretrain_gradient(theta, alpha):
    return sum(grad_J(theta, i) for i in range(len(G)))

alpha = 0.2
for name, grad in [("pretraining", pretrain_gradient), ("MAML", maml_gradient)]:
    theta = np.zeros(2)
    for _ in range(2000):
        theta = theta + 0.02 * grad(theta, alpha)
    before = np.mean([J(theta, i) for i in range(3)])
    after = [theta + alpha * grad_J(theta, i) for i in range(3)]
    done = np.mean([J(after[i], i) for i in range(3)])
    print(f"{name:12s} theta = {theta.round(2)}")
    print(f"    mean reward before the step {before:.2f}, after it {done:.2f}")
for i in range(3):
    lab.show([G[i] - [.08, 0], G[i] + [.08, 0]], "yellow")
    lab.show([G[i] - [0, .08], G[i] + [0, .08]], "yellow")
    lab.show([theta, after[i]], "red")     # one step per task, from MAML
`,
solution:[['        # TODO: adapt to task i, take the gradient there, and bring it back to theta\n        pass',`        after = theta + alpha * grad_J(theta, i)
        total += (np.eye(2) - alpha * H[i]) @ grad_J(after, i)`]],
check:r`
import numpy as np
g = np.random.default_rng(4); keepG, keepH = list(G), list(H)
def sym_():
    M = g.normal(size=(2, 2)); return M @ M.T + 0.3 * np.eye(2)
G[:] = [g.normal(size=2) for _ in range(4)]; H[:] = [sym_() for _ in range(4)]
try:
    th, al = g.normal(size=2), 0.15
    f = lambda t: sum(J(t + al * grad_J(t, i), i) for i in range(4)); e = 1e-5
    want = np.array([(f(th + e * d) - f(th - e * d)) / (2 * e) for d in np.eye(2)]); got = np.asarray(maml_gradient(th, al), float)
    first = sum(grad_J(th + al * grad_J(th, i), i) for i in range(4)); plain = sum(grad_J(th, i) for i in range(4))
finally:
    G[:], H[:] = keepG, keepH
assert got.shape == (2,), f"Return a vector with 2 numbers. Yours has shape {got.shape}."
assert np.abs(got).max() > 1e-9, "The gradient is all zeros. Fill in the TODO."
assert not np.allclose(got, plain, atol=1e-4), "This is the gradient at theta itself, which is plain pretraining. Take one adaptation step first, then the gradient at the new point."
assert not np.allclose(got, first, atol=1e-4), "Close: one factor (I - alpha H) is missing. Take the gradient at the adapted point AND multiply it by (I - alpha H[i]), because moving theta also moves the point you land on. (Leaving that factor out is called first-order MAML.)"
assert np.allclose(got, want, atol=1e-3), f"This does not match a finite-difference check of the reward after the step: expected {want.round(3)}, got {got.round(3)}. Check the sign of the adaptation step and of alpha * H."
`,
wrong:[[['(np.eye(2) - alpha * H[i]) @ grad_J(after, i)','grad_J(after, i)']],[['(np.eye(2) - alpha * H[i]) @ grad_J(after, i)','grad_J(theta, i)']],[['np.eye(2) - alpha','np.eye(2) + alpha']],[['total += (','total = (']]],
after:'Plain pretraining has the better reward before the step, and MAML has the better one after it. Look at the red lines: MAML starts close to the second goal. That reward is so flat that one gradient step hardly moves you there, so the start has to do the work. The two steep goals can be left to the step. Set alpha to 0.0001 and both methods agree.'},

posterior:{title:'Find the hole by guessing and updating',
task:'A hole is hidden somewhere on the table. `p` is the belief over 800 possible spots `Z`. Write `next_try`: sample one spot from the belief, act as if it were right, read the noisy distance to the hole there, and return the spot and the updated belief.',
hint:['Three steps: sample, read, update. The update is Bayes: new belief = old belief times how likely this reading is if the hole were at each spot.','i = rng.choice(len(Z), p=p) picks a spot. If the hole were at Z[j], the reading would be about the distance from x to Z[j], with noise sigma.','like = np.exp(-(r - np.linalg.norm(Z - x, axis=1))**2 / (2 * sigma**2)), then p = p * like and divide by the sum.'],
starter:r`import numpy as np
import lab
rng = np.random.default_rng(1)
Z = np.array([[x, z] for x in np.linspace(-1.7, 1.7, 40)
              for z in np.linspace(-1.05, 1.05, 20)])

def next_try(p, Z, read, sigma, rng):
    """p: belief over the spots Z (N,2). read(x): noisy distance to the hole.
    Return the spot you tried and the new belief."""
    x = Z[0]
    # TODO: sample a spot from p, read the distance there, update p with Bayes and normalise
    return x, p

def search(hole, sigma, rng, tries=20):
    p, path = np.ones(len(Z)) / len(Z), []
    read = lambda x: np.linalg.norm(x - hole) + sigma * rng.normal()
    while len(path) < tries:
        x, p = next_try(p, Z, read, sigma, rng)
        path.append(x)
        if np.linalg.norm(x - hole) < 0.22: break          # within 4 cm: found
    return np.array(path), p

for sigma in [0.05, 0.1, 0.3, 0.6]:
    holes = rng.uniform([-1.6, -1], [1.6, 1], (150, 2))
    n = [len(search(hole, sigma, rng)[0]) for hole in holes]
    print(f"noise {18.5 * sigma:4.1f} cm: {np.mean(n):4.1f} tries on average")
hole = np.array([1.2, -0.6])
path, p = search(hole, 0.1, rng)
off = 18.5 * np.linalg.norm(path[-1] - hole)
print(f"one search: {len(path)} tries, ended {off:.1f} cm from the hole")
if len(path) > 1: lab.show(path, "red")
lab.show([hole - [.1, 0], hole + [.1, 0]], "yellow")
lab.show([hole - [0, .1], hole + [0, .1]], "yellow")
`,
solution:[['    x = Z[0]\n    # TODO: sample a spot from p, read the distance there, update p with Bayes and normalise\n    return x, p',`    x = Z[rng.choice(len(Z), p=p)]
    r = read(x)
    like = np.exp(-(r - np.linalg.norm(Z - x, axis=1)) ** 2 / (2 * sigma ** 2))
    p = p * like
    return x, p / p.sum()`]],
check:r`
import numpy as np
g = np.random.default_rng(6); Y_ = g.uniform(-1, 1, (30, 2)); q_ = g.random(30); q_ /= q_.sum(); reads = []
def rd_(x): reads.append(np.array(x, float)); return 0.7
x_, new = next_try(q_.copy(), Y_, rd_, 0.4, g); x_ = np.asarray(x_, float); new = np.asarray(new, float)
assert len(reads) == 1, f"Read the sensor once per try. Yours read it {len(reads)} times."
assert np.allclose(reads[0], x_), "Read the distance at the spot you tried, and return that same spot."
assert np.min(np.linalg.norm(Y_ - x_, axis=1)) < 1e-9, "The spot must be one of the rows of Z. The average of the belief is not a sample from it."
like = np.exp(-(0.7 - np.linalg.norm(Y_ - x_, axis=1)) ** 2 / (2 * 0.4 ** 2)); want = q_ * like / (q_ * like).sum()
assert new.shape == (30,) and abs(new.sum() - 1) < 1e-6, f"The belief must be 30 numbers that sum to 1. Yours sum to {new.sum():.3f}."
assert not np.allclose(new, like / like.sum(), atol=1e-6), "The old belief is gone. Multiply it by the likelihood, or every try starts from nothing."
assert np.allclose(new, want, atol=1e-6), "The new belief is not old belief times likelihood. The likelihood is exp(-(r - distance)^2 / (2 sigma^2)), with the distance from the tried spot to each row of Z."
W_ = np.array([[0., 0.], [1., 0.], [0., 1.]]); c_ = np.mean([np.linalg.norm(np.asarray(next_try(np.array([.6, .3, .1]), W_, lambda x: 1., 1., g)[0]) - W_, axis=1) < 1e-9 for _ in range(900)], 0)
assert c_[0] < 0.95, "You always try the most likely spot. Sample from p, so that less likely spots get a chance too."
assert np.abs(c_ - [.6, .3, .1]).max() < 0.07, f"Spots with belief 60%, 30% and 10% should be tried that often. Yours: {c_.round(2)}."
`,
wrong:[[['Z[rng.choice(len(Z), p=p)]','Z[p.argmax()]']],[['    p = p * like\n','    p = like\n']],[['Z[rng.choice(len(Z), p=p)]','p @ Z']],[['Z[rng.choice(len(Z), p=p)]','Z[rng.choice(len(Z))]']]],
after:'With small noise it takes about 3 tries, and with 11 cm of noise about 11. You only wrote sampling and Bayes. There is no exploration bonus and no search plan. The robot explores because the belief is wide, and stops when it is narrow. PEARL does the same with a learned z, a learned policy, and a network in place of your Bayes rule.'},

relabel:{title:'Turn failed runs into training data for other goals',
task:'Write `replay`: go through one run and make one Q-learning row per step. With chance `p`, swap the commanded goal for a tile that the same run reached <b>later</b>. Then work out the reward and the end flag again <b>for the goal you use</b>: reward 1 and done if the next tile is that goal, else 0.',
hint:['For each step t you have states[t], moves[t] and states[t + 1]. First choose the goal, then the reward. The reward depends on the goal.','A later tile: states[rng.integers(t + 1, len(states))]. Any index from t + 1 to the end counts, including the very next one.','done = states[t + 1] == g, reward = 1.0 if done else 0.0, and the row is (states[t], moves[t], states[t + 1], g, reward, done).'],
starter:r`import numpy as np
import lab, lab22

def replay(run, p, rng):
    """run = (states, moves, commanded goal).
    Return a list of rows (s, a, s_next, goal, reward, done)."""
    states, moves, commanded = run
    rows = []
    for t in range(len(moves)):
        # TODO: pick the goal for this row, then its reward and done flag
        rows.append((states[t], moves[t], states[t + 1], commanded, 0.0, False))
    return rows

rng = np.random.default_rng(0)
data = lab22.runs(80, rng)      # 80 random runs, each told to reach some tile
hit = sum(states[-1] == goal for states, _, goal in data)
print(f"{hit} of {len(data)} runs reached the goal they were given")
for p in [0.0, 0.5, 1.0]:
    rows = [row for _ in range(6) for run in data for row in replay(run, p, rng)]
    paid = np.mean([row[4] for row in rows])
    print(f"relabel {p:4.0%}: {paid:5.1%} of rows have a reward, "
          f"Q-learning solves {lab22.learn(rows):4.0%} of all trips")
S, A, goal = max(data, key=lambda run: len(set(run[0])))
lab.show(lab22.table(S), "red"); g = lab22.table([goal])[0]
lab.show([g - [.1, 0], g + [.1, 0]], "yellow")           # the commanded goal
lab.show([g - [0, .1], g + [0, .1]], "yellow")
`,
solution:[['        # TODO: pick the goal for this row, then its reward and done flag\n        rows.append((states[t], moves[t], states[t + 1], commanded, 0.0, False))',`        g = commanded
        if rng.random() < p:
            g = states[rng.integers(t + 1, len(states))]
        done = states[t + 1] == g
        rows.append((states[t], moves[t], states[t + 1], g, float(done), done))`]],
check:r`
import numpy as np
g = np.random.default_rng(8); st = list(range(100, 109)); mv = [0, 1, 2, 3, 0, 1, 2, 3]
a = replay((st, mv, 7), 0.0, g)
assert len(a) == 8, f"One row per move: this run has 8 moves, you returned {len(a)} rows."
assert all(tuple(r_[:3]) == (st[t], mv[t], st[t + 1]) for t, r_ in enumerate(a)), "Each row starts with (state, move, next state) of its step. Do not change those."
assert all(r_[3] == 7 for r_ in a), "With p = 0 every row must keep the commanded goal."
b = replay((st, mv, st[-1]), 0.0, g)
assert b[-1][4] == 1 and b[-1][5] and not any(r_[5] or r_[4] for r_ in b[:-1]), "When the last move reaches the commanded goal, that row must have reward 1 and done = True, and only that row."
many = [(t, r_) for _ in range(400) for t, r_ in enumerate(replay((st, mv, 7), 1.0, g))]
assert all(r_[3] != 7 for _, r_ in many), "With p = 1 every row must get a new goal."
assert all(r_[3] in st[t + 1:] for t, r_ in many), "A new goal must be a tile the run reached AFTER this step. Yours sometimes picks the current or an earlier tile."
assert all(bool(r_[5]) == (r_[2] == r_[3]) and float(r_[4]) == float(r_[2] == r_[3]) for _, r_ in many), "The reward and the done flag must be worked out again for the new goal: 1 and True exactly when the next tile is that goal."
c = [r_[3] - 100 for t, r_ in many if t == 0]
assert len(set(c)) == 8, "Every later tile should be possible as a goal, from the very next one to the last one of the run."
d = np.mean([r_[3] != 7 for _ in range(300) for r_ in replay((st, mv, 7), 0.5, g)])
assert 0.42 < d < 0.58, f"With p = 0.5 about half of the rows should get a new goal. Yours: {d:.0%}."
e = np.mean([len({r_[3] == 7 for r_ in replay((st, mv, 7), 0.5, g)}) == 2 for _ in range(200)])
assert e > 0.9, "Draw the chance p again for every row. Yours decides once for the whole run, so a run gets only new goals or only the old one."
`,
wrong:[[['done = states[t + 1] == g','done = states[t + 1] == commanded']],[['rng.integers(t + 1, len(states))','rng.integers(0, len(states))']],[['        if rng.random() < p:\n    ','        if True:\n    ']],[['rng.integers(t + 1, len(states))','t + 1']],[['    for t in range(len(moves)):\n','    coin = rng.random()\n    for t in range(len(moves)):\n'],['rng.random() < p','coin < p']]],
after:'Only 14 runs reached their goal, so without relabeling almost no row has a reward and Q-learning has nothing to work with. Relabeling makes rewards common, using the same runs. With so few runs, 50% and 100% come out about equal. Change 80 to 300: now 50% wins, about 86% against 68%, because the commanded goals let Q-learning join pieces of different runs. This only works because Q-learning is off-policy: the moves were not chosen for the new goal, and that does not matter to it.'}};
