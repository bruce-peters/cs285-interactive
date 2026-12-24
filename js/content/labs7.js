// Python exercises for Lecture 7. Each has: task, starter, solution, hint, check, wrong answers the check must catch.
const r=String.raw;
export const labs={
vi:{title:'Value iteration on the 16-tile world',task:'The slides use a small grid: 16 states, 4 actions, and a transition tensor of 16 × 16 × 4 numbers. Write `backup`: one round of value iteration. First $Q(s,a)=r(s,a)+\\gamma E[V(s\')]$ for all states and actions at once, then $V(s)=\\max_a Q(s,a)$. Here `P[a, s, s2]` is the chance to land in `s2`, so a row belongs to the state you are in now.',
hint:['The expected next value is a sum over s2. Which axis of P is s2?','For one action it is P[a] @ V, a vector with one number per state. You need that for all 4 actions, as columns of Q.','Q = R + gamma * np.einsum("ast,t->sa", P, V); return Q, Q.max(1)'],
starter:r`import numpy as np
MOVES = [(0, 1), (0, -1), (-1, 0), (1, 0)]; NAMES = np.array(list("><^v")); TRAY, GAP = 3, 6

def world(slip=0.2):
    """P[a, s, s2] and R[s, a] for a 4 x 4 table. Tray pays 1, gap costs 1, both end the run."""
    P, R = np.zeros((4, 16, 16)), np.zeros((16, 4))
    for s in range(16):
        if s in (TRAY, GAP): continue                     # nothing happens after the end: row stays 0
        for a in range(4):
            for b, p in [(a, 1 - slip), ((a + 2) % 4, slip / 2), ((a + 2) % 4 ^ 1, slip / 2)]:   # slips sideways
                z, x = s // 4 + MOVES[b][0], s % 4 + MOVES[b][1]
                s2 = z * 4 + x if 0 <= z < 4 and 0 <= x < 4 else s
                P[a, s, s2] += p; R[s, a] += p * ((s2 == TRAY) - 1.0 * (s2 == GAP))
    return P, R

def backup(V, P, R, gamma):
    """One round of value iteration. Return Q (16, 4) and the new V (16,)."""
    # TODO
    return np.zeros((16, 4)), V.copy()

P, R = world(); V = np.zeros(16)
for k in range(1, 101):
    Q, new = backup(V, P, R, 0.9); change = np.abs(new - V).max(); V = new
    if k in (1, 3, 10): print(f"round {k}: largest change {change:.3f}\n", V.reshape(4, 4).round(2))
print(f"round 100: largest change {change:.6f}")
move = NAMES[Q.argmax(1)]; move[TRAY], move[GAP] = "T", "X"
print("best moves (T tray, X gap):\n" + "\n".join(" ".join(row) for row in move.reshape(4, 4)))
`,
solution:[['    # TODO\n    return np.zeros((16, 4)), V.copy()','    Q = R + gamma * np.einsum("ast,t->sa", P, V)\n    return Q, Q.max(1)']],
wrong:[[['"ast,t->sa"','"ats,t->sa"']],[['Q.max(1)','Q.mean(1)']],[['gamma * np.einsum','np.einsum']]],
check:r`
import numpy as np
g = np.random.default_rng(0); P_ = g.random((4, 16, 16)) ** 6; P_ /= P_.sum(2, keepdims=True); R_, V_ = g.normal(size=(16, 4)), g.normal(size=16)
Q0, V0 = backup(V_.copy(), P_, R_, 0.8); Q0, V0 = np.asarray(Q0), np.asarray(V0)
assert Q0.shape == (16, 4) and V0.shape == (16,), "Return Q with one row per state, then V with one value per state."
ref = np.array([[R_[s, a] + 0.8 * sum(P_[a, s, t] * V_[t] for t in range(16)) for a in range(4)] for s in range(16)])
assert not np.allclose(Q0, np.array([[R_[s, a] + 0.8 * sum(P_[a, t, s] * V_[t] for t in range(16)) for a in range(4)] for s in range(16)])), "The sum runs over the wrong axis. P[a, s, s2]: sum over s2, keep s."
assert np.allclose(Q0, ref), "Q is off. It is the reward plus gamma times the average V of the next state."
assert np.allclose(V0, ref.max(1)), "Q is right, V is not. Value iteration takes the best action in every state."
`,after:'Round 1 only finds the tiles next to the tray. Each round carries value one tile further. Left of the gap and below it, the best move points away from the gap, because a slip could end the run. You never needed a policy: it is the argmax you print at the end.'},

fqi:{title:'Fitted Q-iteration from random data',task:'A gripper slides on a rail from 0 to 1, and the tray at the right end pays 1. You only have recorded steps of random moves. Write `fqi_round`: first the targets $y=r+\\gamma\\max_{a\'}Q(s\',a\')$ with the old weights, then a least squares fit for each action on the steps where that action was taken. `phi(x)` gives the features, and $Q(x,a)=\\phi(x)\\cdot W_a$.',
hint:['Compute y for all steps first, with the old W. Finished steps have no next value. Only then fit.','phi(x2) @ W.T has one row per step and one column per action. Take the max over the columns.','y = r + gamma * (1 - done) * (phi(x2) @ W.T).max(1), then for each b: new[b] = fit(phi(x[a == b]), y[a == b])'],
starter:r`import numpy as np
C = np.linspace(0, 1, 11)                                 # 11 soft bumps along the rail
def phi(x): return np.exp(-((np.asarray(x)[:, None] - C) / 0.08) ** 2 / 2)
def fit(F, y): return np.linalg.solve(F.T @ F + 0.01 * np.eye(F.shape[1]), F.T @ y)     # least squares

def step(x, a, rng):                                      # a = 0 left, 1 right
    x2 = np.clip(x + np.where(a == 1, 0.1, -0.1) + 0.02 * rng.normal(size=len(x)), 0, 1)
    done = x2 > 0.92; return x2, done * 1.0, done * 1.0

def fqi_round(W, x, a, r, x2, done, gamma=0.9):
    """W: (2, 11), one row of weights per action. Return the new W."""
    new = W.copy()
    # TODO: targets with the old W, then one fit per action
    return new

rng = np.random.default_rng(0)
x, a = rng.random(400) * 0.92, rng.integers(2, size=400)  # 400 single steps, all from random moves
x2, r, done = step(x, a, rng)
W = np.zeros((2, 11)); show = np.array([0.05, 0.3, 0.6, 0.85])
for k in range(1, 26):
    W = fqi_round(W, x, a, r, x2, done)
    if k in (1, 3, 8, 25): print(f"round {k:2d}   max Q at x = 0.05, 0.3, 0.6, 0.85:", (phi(show) @ W.T).max(1).round(2))
s, n = np.array([0.05]), 0
while n < 40:
    s, _, end = step(s, (phi(s) @ W.T).argmax(1), rng); n += 1
    if end[0]: break
print(f"from x = 0.05 the learned policy {'reaches the tray in ' + str(n) + ' moves' if n < 40 else 'never gets there'}")
`,
solution:[['    # TODO: targets with the old W, then one fit per action','    y = r + gamma * (1 - done) * (phi(x2) @ W.T).max(1)\n    for b in range(2): new[b] = fit(phi(x[a == b]), y[a == b])']],
wrong:[[[' * (1 - done)','']],[['(phi(x2) @ W.T).max(1)','(phi(x2) @ W.T)[np.arange(len(a)), a]']],[['(phi(x2) @ W.T).max(1)','(phi(x) @ W.T).max(1)']],[['fit(phi(x[a == b]), y[a == b])','fit(phi(x), y)']]],
check:r`
import numpy as np
g = np.random.default_rng(5); x_, a_ = g.random(60), g.integers(2, size=60); n_ = np.clip(x_ + g.normal(size=60) * 0.2, 0, 1); d_ = (g.random(60) < 0.2) * 1.0; r_ = g.normal(size=60); W0 = g.normal(size=(2, 11))
new = np.asarray(fqi_round(W0.copy(), x_, a_, r_, n_, d_, gamma=0.7)); assert new.shape == (2, 11), "Return one row of weights per action."
assert not np.allclose(new, W0), "The weights did not change."
def ref(y): return np.array([fit(phi(x_[a_ == b]), y[a_ == b]) for b in range(2)])
qn = phi(n_) @ W0.T
assert not np.allclose(new, ref(r_ + 0.7 * qn.max(1))), "A step that ended the run has no next value. Use done."
assert not np.allclose(new, ref(r_ + 0.7 * (1 - d_) * qn[np.arange(60), a_])), "Take the best next action, not the action from the recorded step."
assert np.allclose(new, ref(r_ + 0.7 * (1 - d_) * qn.max(1))), "The fit is off. Targets use x2 and the old W, and each action is fitted on its own steps only."
`,after:'The data are single random steps, none of them part of a good run. Value still travels from the tray to the left end, about one step per round, and the learned policy walks straight to the tray. Here the bumps are local and the data cover the rail. Clip 4 shows that this can also go wrong.'},

explore:{title:'Boltzmann exploration and one Q-learning step',task:'Write two functions. `boltzmann(q, T)` returns the chance of each action, proportional to $\\exp(q/T)$. It must also work for large `q` such as 1000. `q_step` changes `Q[s, a]` toward the target $r+\\gamma\\max_{a\'}Q(s\',a\')$ by a step of size `alpha`.',
hint:['exp(1000) is too large for a float. Subtracting the same number from all q does not change the chances.','Subtract the max, divide by T, take exp, divide by the sum. For q_step: no next value if the run ended.','p = np.exp((q - q.max()) / T); return p / p.sum()   and   Q[s, a] += alpha * (r + gamma * (1 - done) * Q[s2].max() - Q[s, a])'],
starter:r`import numpy as np
START, SMALL, BIG = 2, 0, 6        # a rail with 7 places: 0.2 waits 2 moves to the left, 1.0 waits 4 moves to the right

def boltzmann(q, T):
    """Chance of each action, proportional to exp(q / T)."""
    # TODO
    return np.ones(len(q)) / len(q)

def q_step(Q, s, a, r, s2, done, alpha=0.3, gamma=0.95):
    """One online Q-learning update. Change Q in place."""
    # TODO
    pass

def train(T, seed, steps=1500):
    rng = np.random.default_rng(seed); Q = np.zeros((7, 3)); s = START; earned = []
    for k in range(steps):
        a = rng.choice(3, p=boltzmann(Q[s], T))            # 0 left, 1 right, 2 stay
        s2 = s + [-1, 1, 0][a]; r = {SMALL: 0.2, BIG: 1.0}.get(s2, 0.0); done = s2 in (SMALL, BIG)
        q_step(Q, s, a, r, s2, done); s = START if done else s2
        if done: earned.append(r)
    return Q, np.mean(earned[-20:])

for T in [0.01, 0.1, 1.0]:
    out = [train(T, seed) for seed in range(10)]
    print(f"T = {T:<5} learned to go for the big prize: {sum(Q[START].argmax() == 1 for Q, _ in out):2d} of 10     earned per run while exploring: {np.mean([e for _, e in out]):.2f}")
`,
solution:[['    # TODO\n    return np.ones(len(q)) / len(q)','    p = np.exp((q - q.max()) / T)\n    return p / p.sum()'],['    # TODO\n    pass','    Q[s, a] += alpha * (r + gamma * (1 - done) * Q[s2].max() - Q[s, a])']],
wrong:[[['(q - q.max()) / T','q / T']],[['(q - q.max()) / T','(q - q.max()) * T']],[['Q[s2].max()','Q[s].max()']],[[' * (1 - done)','']],[['Q[s2].max()','Q[s2, a]']]],
check:r`
import numpy as np
p = np.asarray(boltzmann(np.array([1.0, 2.0, 4.0]), 2.0)); w = np.exp([0.5, 1.0, 2.0])
assert np.isclose(p.sum(), 1), "The chances must add up to 1."
assert np.allclose(p, w / w.sum()), "The chances should be proportional to exp(q / T). A small T means a sharper choice."
with np.errstate(all="ignore"): p = np.asarray(boltzmann(np.array([0.0, 3000.0, 3001.0]), 1.0))
assert np.all(np.isfinite(p)) and np.isclose(p[2], 0.7311, atol=1e-3), "Large q values break it, because exp overflows. Subtract q.max() first."
g = np.random.default_rng(2); Q0 = g.normal(size=(5, 3)); Q1 = Q0.copy(); q_step(Q1, 1, 0, 0.5, 3, False, alpha=0.2, gamma=0.9)
assert not np.allclose(Q1, Q0), "Q did not change. Update it in place."
assert np.isclose(Q1[1, 0], Q0[1, 0] + 0.2 * (0.5 + 0.9 * Q0[3].max() - Q0[1, 0])), "Q[s, a] should move by alpha * (r + gamma * (best Q value of s2) - Q[s, a])."
Q1[1, 0] = Q0[1, 0]; assert np.allclose(Q1, Q0), "Only Q[s, a] should change."
Q1 = Q0.copy(); q_step(Q1, 1, 0, 0.5, 3, True, alpha=0.2, gamma=0.9); assert np.isclose(Q1[1, 0], Q0[1, 0] + 0.2 * (0.5 - Q0[1, 0])), "When the run ended, the target is just the reward."
`,after:'With T = 0.01 it locks on to the prize it found first, which is often the small one. With T = 1 it learns the right thing but keeps acting almost at random. The right temperature depends on the size of the rewards: if you pay 100 in place of 1, T has to grow by the same factor.'},

theory:{title:'When does backup plus fit blow up?',task:'Write `fitted_backup`: one round of fitted value iteration with a linear model $V=\\Phi w$. Backup first: $y=r+\\gamma P\\,\\Phi w$. Then the fit: the `w` that makes $\\Phi w$ closest to `y`. The rest of the code uses it to test the case from the demo and 1,000 random problems.',
hint:['Two lines: the backup gives one number per state, the fit turns that back into weights.','Phi @ w are the values of all states. P @ (Phi @ w) is the average next value. Row s of P belongs to state s.','y = r + gamma * P @ (Phi @ w); return np.linalg.lstsq(Phi, y, rcond=None)[0]'],
starter:r`import numpy as np
def fitted_backup(w, Phi, P, r, gamma):
    """One round of V <- Pi B V, written for the weights. Phi: (S, d), P: (S, S), r: (S,)."""
    # TODO
    return w

def growth(Phi, P, gamma):
    """The factor by which errors in w grow per round, in the long run (largest |eigenvalue|)."""
    d = Phi.shape[1]; zero = np.zeros(len(P))
    M = np.stack([fitted_backup(e, Phi, P, zero, gamma) for e in np.eye(d)], 1)
    return np.abs(np.linalg.eigvals(M)).max()

Phi = np.array([[1.0], [2.0]]); P = np.array([[0, 1.0], [0, 1.0]]); w = np.array([1.0])
for k in range(1, 41):
    w = fitted_backup(w, Phi, P, np.zeros(2), 0.9)
    if k in (1, 10, 40): print(f"demo case, round {k:2d}: w = {w[0]:.2f}   (right answer: 0)")
g = np.linspace(0.5, 0.99, 50); print("smallest gamma on the grid that blows up:", round(next((x for x in g if growth(Phi, P, x) > 1), np.nan), 2))

rng = np.random.default_rng(0)
def random_problem(d, S=8):                              # each state leads to one other state, features are random
    return rng.normal(size=(S, d)) if d < S else np.eye(S), np.eye(S)[rng.integers(S, size=S)]
for d in [2, 4, 8]:
    bad = np.mean([growth(*random_problem(d), 0.95) > 1 for _ in range(1000)])
    print(f"8 states, {d} features{' (a table)' if d == 8 else ''}: {100 * bad:.1f}% of random problems blow up")
`,
solution:[['    # TODO\n    return w','    y = r + gamma * P @ (Phi @ w)\n    return np.linalg.lstsq(Phi, y, rcond=None)[0]']],
wrong:[[['np.linalg.lstsq(Phi, y, rcond=None)[0]','Phi.T @ y']],[['P @ (Phi @ w)','P.T @ (Phi @ w)']],[['r + gamma','gamma']]],
check:r`
import numpy as np
g_ = np.random.default_rng(1); F_ = g_.normal(size=(6, 2)); P_ = g_.random((6, 6)); P_ /= P_.sum(1, keepdims=True); r_ = g_.normal(size=6); w_ = g_.normal(size=2)
out = np.asarray(fitted_backup(w_.copy(), F_, P_, r_, 0.9)); assert out.shape == (2,), "Return the new weights, one per feature."
y = r_ + 0.9 * P_ @ (F_ @ w_); sol = np.linalg.lstsq(F_, y, rcond=None)[0]
assert not np.allclose(out, F_.T @ y), "Phi.T @ y is not the least squares fit yet. You also have to solve with Phi.T @ Phi, or use lstsq."
assert not np.allclose(out, np.linalg.lstsq(F_, 0.9 * P_ @ (F_ @ w_), rcond=None)[0]), "The reward is missing in the target."
assert np.allclose(out, sol), "The new weights are off. y = r + gamma * P @ (values of all states), then the best fit of Phi w to y."
`,after:'A table never blows up. With fewer features than states, some problems do, although each half of the round is harmless by itself. Notice that no data noise, no exploration and no max is involved. In the demo case the limit is $\\gamma=5/6$.'},

noactor:{title:'Drop the actor',task:'Off-policy actor-critic keeps a table `H` of scores, with $\\pi=\\mathrm{softmax}(H)$. Write `actor_step`: one exact gradient step on $E_{a\\sim\\pi}[Q(s,a)]$ for every state. For a softmax that gradient is $\\pi(a|s)\\,\\big(Q(s,a)-\\sum_{b}\\pi(b|s)Q(s,b)\\big)$. Then write `max_targets`, which needs no actor at all: $y=r+\\gamma\\max_{a\'}Q(s\',a\')$.',
hint:['The bracket is the advantage under the current actor. Compute the average with keepdims so the shapes match.','p = softmax(H); V = (p * Q).sum(1, keepdims=True); the step is lr * p * (Q - V).','H += lr * p * (Q - V)   and   return r + gamma * (1 - done) * Q[s2].max(1)'],
starter:r`import numpy as np
NX, NZ, TRAY, GAMMA = 6, 4, 5, 0.9; S = NX * NZ; START = 18
def softmax(H): e = np.exp(H - H.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def actor_step(H, Q, lr):
    """Exact policy gradient step for every state. Change H in place."""
    # TODO
    pass

def max_targets(Q, r, s2, done, gamma=GAMMA):
    """Targets when the actor is simply the argmax of Q."""
    # TODO
    return r

def policy_targets(Q, pi, r, s2, done): return r + GAMMA * (1 - done) * (pi[s2] * Q[s2]).sum(1)      # Lecture 6

rng = np.random.default_rng(0); s, a = rng.integers(S, size=3000).astype(int), rng.integers(4, size=3000).astype(int)   # a buffer of random steps
x, z = s % NX + np.array([1, -1, 0, 0])[a], s // NX + np.array([0, 0, -1, 1])[a]
s2 = np.where((x >= 0) & (x < NX) & (z >= 0) & (z < NZ), z * NX + x, s); done = (s2 == TRAY) * 1.0; r = done
keep = s != TRAY; s, a, s2, done, r = s[keep], a[keep], s2[keep], done[keep], r[keep]
count = np.maximum(np.bincount(s * 4 + a, minlength=4 * S), 1)
def critic(y): return (np.bincount(s * 4 + a, y, 4 * S) / count).reshape(S, 4)                      # average target per (s, a)

print(f"right answer for the start tile: {GAMMA ** 7:.3f}")
for name, lr in [("actor, small steps", 2.0), ("actor, large steps", 50.0), ("no actor, max", None)]:
    Q, H, line = np.zeros((S, 4)), np.zeros((S, 4)), []
    for k in range(1, 101):
        if lr is None: Q = critic(max_targets(Q, r, s2, done)); v = Q[START].max()
        else: Q = critic(policy_targets(Q, softmax(H), r, s2, done)); actor_step(H, Q, lr); v = (softmax(H)[START] * Q[START]).sum()
        if k in (5, 10, 20, 100): line.append(f"{v:.3f}")
    print(f"{name:20s} value of the start after 5, 10, 20, 100 rounds: {'  '.join(line)}")
`,
solution:[['    # TODO\n    pass','    p = softmax(H)\n    H += lr * p * (Q - (p * Q).sum(1, keepdims=True))'],['    # TODO\n    return r','    return r + gamma * (1 - done) * Q[s2].max(1)']],
wrong:[[['lr * p * (Q','lr * (Q']],[['(p * Q).sum(1, keepdims=True)','Q.mean(1, keepdims=True)']],[[' * (1 - done)','']],[['Q[s2].max(1)','Q[s2].mean(1)']]],
check:r`
import numpy as np
g = np.random.default_rng(3); H0, Q0 = g.normal(size=(5, 4)), g.normal(size=(5, 4)); H1 = H0.copy(); actor_step(H1, Q0, 0.1)
assert not np.allclose(H1, H0), "H did not change. Update it in place."
num = np.zeros((5, 4))
for i in range(5):
    for j in range(4):
        up, dn = H0.copy(), H0.copy(); up[i, j] += 1e-5; dn[i, j] -= 1e-5
        num[i, j] = ((softmax(up) * Q0).sum() - (softmax(dn) * Q0).sum()) / 2e-5
assert np.allclose(H1 - H0, 0.1 * num, atol=1e-6), "The step is not the gradient of the average Q. Check the factor p and the average you subtract: it is weighted by p."
r_, n_, d_ = g.normal(size=3), np.array([1, 4, 2]), np.array([0.0, 1.0, 0.0]); y = np.asarray(max_targets(Q0, r_, n_, d_, gamma=0.8))
assert y.shape == (3,), "Return one target per step."
assert np.isclose(y[1], r_[1]), "The second step ended the run, so its target is just the reward."
assert np.allclose(y, r_ + 0.8 * (1 - d_) * Q0[n_].max(1)), "Take the largest Q value of each next state."
`,after:'The actor climbs toward the argmax of Q, and the critic has to wait for it. With small steps that takes long. With large steps the actor is practically an argmax, and you get the same numbers as without it: the value travels one tile per round. This works because there are 4 actions to compare. For the joint speeds of an arm you cannot try them all, and then an actor is useful again.'}};
