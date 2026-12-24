// Python exercises for Lecture 9.
const r=String.raw;
export const labs={
identity:{title:'The exact sum and the shortcut',task:'Write `two_sums`. Work out what the new policy is worth in each state, measured with the old policy\'s values: $\\bar A(s)=\\sum_a\\pi_{\\theta\'}(a|s)\\,A^{\\pi_\\theta}(s,a)$. Then add it up twice: over the states the <b>new</b> policy visits, and over the states the <b>old</b> one visits.',
hint:['The advantage is Q minus V, both of the old policy. The new policy only decides how to average it over the actions.','gain = np.sum(pi_new * (Q - V[:, None]), axis=1) has one number per state.','return visits(pi_new) @ gain, visits(pi_old) @ gain'],
starter:r`import numpy as np
gamma = 0.9
rng = np.random.default_rng(3)
S, A = 5, 3
P = rng.dirichlet(np.ones(S) * 0.4, size=(S, A))    # P[s, a, s']
R = rng.normal(size=(S, A))                         # R[s, a]
p0 = np.eye(S)[0]                                   # always start in state 0

def evaluate(pi):
    """V (S,) and Q (S, A) of a policy pi (S, A), solved exactly."""
    V = np.linalg.solve(np.eye(S) - gamma * np.einsum('sa,sat->st', pi, P), np.sum(pi * R, axis=1))
    return V, R + gamma * P @ V

def visits(pi):
    """(S,): the sum over t of gamma^t times the chance to be in s at step t."""
    return np.linalg.solve(np.eye(S) - gamma * np.einsum('sa,sat->st', pi, P).T, p0)

def J(pi):
    return p0 @ evaluate(pi)[0]

def two_sums(pi_old, pi_new):
    """Return (exact, shortcut): the same gains, counted with new and with old visits."""
    V, Q = evaluate(pi_old)
    gain = np.zeros(S)          # TODO
    return 0.0, 0.0             # TODO

old = np.full((S, A), 1 / A)
best = np.eye(A)[evaluate(old)[1].argmax(axis=1)]   # greedy: one policy iteration step
print("share of greedy   true change   exact sum   shortcut")
for mix in [0.05, 0.2, 0.5, 1.0]:
    new = (1 - mix) * old + mix * best
    e, s = two_sums(old, new)
    print(f"{mix:15.2f} {J(new) - J(old):13.4f} {e:11.4f} {s:10.4f}")
`,
solution:[['    gain = np.zeros(S)          # TODO','    gain = np.sum(pi_new * (Q - V[:, None]), axis=1)'],['    return 0.0, 0.0             # TODO','    return visits(pi_new) @ gain, visits(pi_old) @ gain']],
wrong:[[['return visits(pi_new) @ gain, visits(pi_old) @ gain','return visits(pi_old) @ gain, visits(pi_new) @ gain']],[['V, Q = evaluate(pi_old)','V, Q = evaluate(pi_new)']],[['np.sum(pi_new * (Q - V[:, None]), axis=1)','np.sum(pi_old * (Q - V[:, None]), axis=1)']]],
check:r`
import numpy as np
r_ = np.random.default_rng(11); a_, b_ = r_.dirichlet(np.ones(A), size=S), r_.dirichlet(np.ones(A), size=S)
out = two_sums(a_, b_); assert len(out) == 2, "Return two numbers: the exact sum and the shortcut."
e_, s_ = map(float, out); true_ = J(b_) - J(a_)
V_, Q_ = evaluate(a_); short_ = visits(a_) @ np.sum(b_ * (Q_ - V_[:, None]), axis=1)
assert abs(e_) + abs(s_) > 1e-9, "Both sums are 0. Average the old advantage Q - V over the new policy's actions."
assert not (abs(e_ - short_) < 1e-9 and abs(s_ - true_) < 1e-9), "The two are swapped. The exact sum counts the states of the new policy."
assert abs(e_ + true_) > 1e-9, "The sign is flipped. The advantage is Q minus V."
assert abs(e_ - visits(b_) @ np.sum(b_ * Q_, axis=1)) > 1e-9, "Subtract V. The advantage says how much better an action is than usual, not how good it is."
assert abs(e_ - true_) < 1e-9, f"The exact sum should equal J(new) - J(old) = {true_:.4f}, yours is {e_:.4f}. Q and V belong to the old policy, the action chances to the new one."
assert abs(s_ - short_) < 1e-9, f"The shortcut uses the same gains with the old policy's visits: {short_:.4f}, yours is {s_:.4f}."
`,after:'The exact sum matches the true change to the last digit, for small and large steps. The shortcut is within 2% for the smallest step. For the full step it promises 8.3 where the truth is 5.1. Only the shortcut can be estimated from the data you already have.'},

drift:{title:'Measure the drift, then the bound',task:'Two policies differ by a total variation of at most $\\varepsilon$ in every state. Write `state_gaps`: push the state chances of both policies forward for $T$ steps, and record the total variation $\\tfrac12\\sum_s|p_{\\theta\'}(s_t)-p_\\theta(s_t)|$ at every step.',
hint:['For one policy, the chance of the next state t is the sum over s and a of p(s) pi(a|s) P(t|s, a).','M = np.einsum("sa,sat->st", pi, P) is the state-to-state matrix of a policy. Then p = p @ M is one step.','Inside the loop: gaps.append(0.5 * np.abs(q - p).sum()); p = p @ M_old; q = q @ M_new'],
starter:r`import numpy as np
S = 12                                   # places in a row, 0 is the wall on the left
def world(back):
    """Action 0 holds the place, action 1 slips right. With chance 'back' you are pulled to place 0."""
    P = np.zeros((S, 2, S))
    for s in range(S):
        for a, to in enumerate([s, min(s + 1, S - 1)]):
            P[s, a, to] += 1 - back
            P[s, a, 0] += back
    return P

def state_gaps(P, p0, pi_old, pi_new, T):
    """Return (T + 1,): total variation between the two state distributions at t = 0..T."""
    p, q = p0.copy(), p0.copy()
    gaps = []
    for t in range(T + 1):
        gaps.append(0.0)        # TODO: the gap now, then one step for p and for q
    return np.array(gaps)

eps, T = 0.05, 20
old = np.tile([1.0, 0.0], (S, 1))        # never slips
new = np.tile([1 - eps, eps], (S, 1))    # slips with chance eps
p0 = np.eye(S)[0]
print("  t   nothing pulls back   pulled back 20%   1-(1-eps)^t   eps*t")
a, b = [state_gaps(world(k), p0, old, new, T) for k in [0.0, 0.2]]
for t in [0, 1, 5, 10, 20]:
    print(f"{t:3d} {a[t]:20.3f} {b[t]:17.3f} {1 - (1 - eps)**t:13.3f} {eps * t:7.2f}")
`,
solution:[['        gaps.append(0.0)        # TODO: the gap now, then one step for p and for q','        gaps.append(0.5 * np.abs(q - p).sum())\n        p = p @ np.einsum("sa,sat->st", pi_old, P)\n        q = q @ np.einsum("sa,sat->st", pi_new, P)']],
wrong:[[['0.5 * np.abs(q - p).sum()','np.abs(q - p).sum()']],[['q = q @ np.einsum(','q = p @ np.einsum(']],[['p = p @ np.einsum("sa,sat->st", pi_old, P)','p = p @ np.einsum("sa,sat->st", pi_new, P)']],[['        gaps.append(0.5 * np.abs(q - p).sum())\n',''],['q = q @ np.einsum("sa,sat->st", pi_new, P)','q = q @ np.einsum("sa,sat->st", pi_new, P)\n        gaps.append(0.5 * np.abs(q - p).sum())']]],
check:r`
import numpy as np
r_ = np.random.default_rng(3); P_ = r_.dirichlet(np.ones(6) * .3, size=(6, 3)); o_ = r_.dirichlet(np.ones(3), size=6); n_ = .8 * o_ + .2 * r_.dirichlet(np.ones(3), size=6); s_ = r_.dirichlet(np.ones(6))
g_ = np.asarray(state_gaps(P_, s_, o_, n_, 7), float); assert g_.shape == (8,), f"Return T + 1 numbers, for t = 0 to T. Yours has shape {g_.shape}."
A_, B_ = np.einsum('sa,sat->st', o_, P_), np.einsum('sa,sat->st', n_, P_); w_ = np.array([.5 * np.abs(s_ @ np.linalg.matrix_power(B_, t) - s_ @ np.linalg.matrix_power(A_, t)).sum() for t in range(8)])
assert g_.max() > 0, "All gaps are 0. The two policies should drift apart. Does q use the new policy?"
assert not np.allclose(g_, 2 * w_), "This is the full sum of absolute differences. Total variation is half of that."
assert abs(g_[0]) < 1e-12, "At t = 0 both start from p0, so the first gap is 0. Record the gap before you take the step."
assert not any(np.allclose(g_[2:], [.5 * np.abs(s_ @ np.linalg.matrix_power(A_, t - k) @ B_ - s_ @ np.linalg.matrix_power(A_, t)).sum() for t in range(2, 8)]) for k in (0, 1)), "Your new policy takes only the last step itself. q must start each step from q, not from p."
p2_, q2_ = np.linalg.matrix_power(A_, 1) @ s_, np.linalg.matrix_power(B_, 1) @ s_; assert not np.isclose(g_[1], .5 * np.abs(q2_ - p2_).sum()), "The matrix is applied from the wrong side. M[s, t] is the chance to go from s to t, so one step is p @ M."
assert np.allclose(g_, w_), "Not the right gaps yet. Add up the absolute differences over all states. Each policy should move its own distribution with its own actions."
`,after:'When nothing pulls you back, the measured gap sits exactly on the bound: that is the worst case. With a pull of 20% it settles near 0.17 and the bound keeps growing. The bound is safe for every task, and so it is loose for most of them.'},

dual:{title:'Dual gradient descent',task:'Write the loop. In each round, take `inner` gradient steps <b>up</b> on $\\mathcal L=\\bar A(\\theta\')-\\lambda\\,(D_{KL}-\\varepsilon)$ with $\\lambda$ fixed. Then update the price: $\\lambda\\leftarrow\\lambda+\\alpha\\,(D_{KL}-\\varepsilon)$, but never below 0.',
hint:['The gradient of L is the gradient of the surrogate minus lam times the gradient of the KL. The eps part has no gradient.','Inner step: x = x + lr * (g_sur(x) - lam * g_kl(x)). After the inner loop, look at kl(x).','lam = max(0.0, lam + alpha * (kl(x) - eps))'],
starter:r`import numpy as np
s = 0.4                                   # width of the policy, theta = where it aims
kl   = lambda x: x @ x / (2 * s**2)       # the old policy aims at 0
g_kl = lambda x: x / s**2

def dual_descent(g_sur, kl, g_kl, eps, x0, lr=0.02, alpha=1.0, inner=10, rounds=200):
    """Return the final x, the final lam, and the KL after every round."""
    x, lam, seen = np.array(x0, float), 0.0, []
    for _ in range(rounds):
        # TODO: inner gradient steps on x, then one update of lam
        seen.append(kl(x))
    return x, lam, np.array(seen)

def hill(top):                            # surrogate = -|x - top|^2 / 2, best at top
    return lambda x: np.asarray(top) - x

for name, top in [("best spot far away", [1.5, -0.8]), ("best spot inside the limit", [0.10, 0.05])]:
    x, lam, seen = dual_descent(hill(top), kl, g_kl, eps=0.1, x0=[0, 0])
    print(f"{name}: x = {np.round(x, 3)}, price = {lam:.3f}")
    print(f"    KL = {kl(x):.3f} (limit 0.1), highest KL on the way = {seen.max():.2f}")
`,
solution:[['        # TODO: inner gradient steps on x, then one update of lam','        for _ in range(inner):\n            x = x + lr * (g_sur(x) - lam * g_kl(x))\n        lam = max(0.0, lam + alpha * (kl(x) - eps))']],
wrong:[[['lam = max(0.0, lam + alpha * (kl(x) - eps))','lam = lam + alpha * (kl(x) - eps)']],[['lam + alpha * (kl(x) - eps)','lam - alpha * (kl(x) - eps)']],[['- lam * g_kl(x)','+ lam * g_kl(x)']],[['        lam = max(0.0,','            lam = max(0.0,']],[['lam + alpha * (kl(x) - eps)','lam + (kl(x) - eps)']]],
check:r`
import numpy as np
k_, gk_ = (lambda x: 2 * x @ x), (lambda x: 4 * x); t_ = np.array([0.9, 1.2, -0.4])
x_, l_, q_ = dual_descent(lambda x: t_ - x, k_, gk_, 0.05, np.zeros(3), rounds=400)
assert not np.abs(x_).sum() < 1e-9, "x never moved. Take gradient steps on it inside each round."
assert np.isfinite(x_).all() and k_(x_) < 1, "The KL runs away. If it is too large, the price must go up, and a price must pull x back."
assert abs(k_(x_) - 0.05) < 1e-3, f"The KL should end at the limit 0.05, yours ends at {k_(x_):.4f}."
assert np.allclose(np.cross(x_, t_), 0, atol=1e-6) and x_ @ t_ > 0, "The direction is off. Climb the surrogate and subtract lam times the gradient of the KL."
r_ = np.linalg.norm(t_) / np.sqrt(.025); assert abs(l_ - (r_ - 1) / 4) < .05, "The final price is not right. Update it once per round, after the inner steps."
X_, L_ = np.zeros(3), 0.0
for _ in range(5):
    for _ in range(4): X_ = X_ + .03 * (t_ - X_ - L_ * gk_(X_))
    L_ = max(0., L_ + 2. * (k_(X_) - .05))
x_, l_, q_ = dual_descent(lambda x: t_ - x, k_, gk_, 0.05, np.zeros(3), lr=0.03, alpha=2.0, inner=4, rounds=5)
assert np.allclose(x_, X_) and abs(l_ - L_) < 1e-9, f"It ends in the right place, but the way there is off. After 5 rounds with lr=0.03, alpha=2 and inner=4 the price should be {L_:.3f}, yours is {l_:.3f}. Use lr, alpha and inner, and change the price once per round, after the inner steps."
x_, l_, q_ = dual_descent(lambda x: 0.1 * t_ - x, k_, gk_, 0.5, np.zeros(3))
assert l_ >= 0 and np.allclose(x_, 0.1 * t_, atol=1e-3), "When the limit is not reached, x should end at the best spot with a price of 0. A negative price pushes x away from the old policy."
`,after:'Far away, the price settles at the value that holds the KL right at the limit, after overshooting it at first. Inside the limit, the price stays 0 and the constraint does nothing. In practice you stop long before it settles, and keep the price for the next policy update.'},

step:{title:'A trust region step without building F',task:'A policy with 3,000 weights would need a Fisher matrix with 9 million entries. Write `fisher_times(Z, v, damp)`, which returns $Fv+\\text{damp}\\cdot v$ using only products with the $N\\times d$ matrix of scores `Z`. Then write `trust_step`: solve $Fx=g$ with `cg` and scale $x$ so that the quadratic KL is $\\varepsilon$.',
hint:['F is Z.T @ Z / N. You may multiply by v first: Z @ v is only N numbers.','fisher_times: Z.T @ (Z @ v) / len(Z) + damp * v. Then x = cg(lambda v: fisher_times(Z, v, damp), g).','return np.sqrt(2 * eps / (g @ x)) * x'],
starter:r`import numpy as np

def cg(times, b, iters=25):
    """Solve M x = b, given only a function that computes M v."""
    x, r, p = np.zeros_like(b), b.copy(), b.copy()
    rr = r @ r
    for _ in range(iters):
        Mp = times(p)
        a = rr / (p @ Mp)
        x, r = x + a * p, r - a * Mp
        rr, old = r @ r, rr
        if rr < 1e-20:
            break
        p = r + rr / old * p
    return x

def fisher_times(Z, v, damp=0.1):
    return v                    # TODO

def trust_step(Z, g, eps, damp=0.1):
    return g                    # TODO

rng = np.random.default_rng(0)
N, d = 200, 3000
units = np.exp(rng.normal(size=d))                  # every weight has its own units
Z = rng.normal(size=(N, d)) * units                 # scores: grad log pi of 200 samples
g = Z.T @ rng.normal(size=N) / N                    # a policy gradient from the same samples
step = trust_step(Z, g, eps=0.01)
print("quadratic KL of the step:", round(float(0.5 * np.mean((Z @ step)**2) + 0.05 * step @ step), 4))
plain = g * np.linalg.norm(step) / np.linalg.norm(g)
print("a plain step of the same length gains", round(float(g @ plain / (g @ step)), 2), "times as much, with a KL of", round(float(0.5 * np.mean((Z @ plain)**2)), 3))
`,
solution:[['    return v                    # TODO','    return Z.T @ (Z @ v) / len(Z) + damp * v'],['    return g                    # TODO','    x = cg(lambda v: fisher_times(Z, v, damp), g)\n    return np.sqrt(2 * eps / (g @ x)) * x']],
wrong:[[['Z.T @ (Z @ v) / len(Z) + damp * v','Z.T @ (Z @ v) + damp * v']],[['np.sqrt(2 * eps / (g @ x)) * x','np.sqrt(2 * eps / (g @ fisher_times(Z, g, damp))) * x']],[['np.sqrt(2 * eps / (g @ x)) * x','2 * eps / (g @ x) * x']],[['fisher_times(Z, v, damp), g)','fisher_times(Z, v), g)']],[['Z.T @ (Z @ v) / len(Z)','(Z.T @ Z / len(Z)) @ v']]],
check:r`
import numpy as np
r_ = np.random.default_rng(5); Z_ = r_.normal(size=(60, 8)) * np.arange(1, 9); g_ = r_.normal(size=8); F_ = Z_.T @ Z_ / 60 + .1 * np.eye(8); v_ = r_.normal(size=8)
a_ = np.asarray(fisher_times(Z_, v_, .1), float); assert a_.shape == (8,), f"fisher_times should return {8} numbers, yours has shape {a_.shape}."
assert not np.allclose(a_, 60 * (F_ @ v_) - 5.9 * v_), "Divide by the number of samples: F is an average."
assert np.allclose(a_, F_ @ v_), "fisher_times should equal (Z.T @ Z / N + damp * I) @ v."
s_ = np.asarray(trust_step(Z_, g_, .02), float); x_ = np.linalg.solve(F_, g_)
c_ = s_ @ x_ / np.linalg.norm(s_) / np.linalg.norm(x_); assert c_ > .9999, "The direction should be the solution x of F x = g."
q_ = .5 * s_ @ F_ @ s_; assert abs(q_ - .02) < 1e-6, f"Half of step' F step should be 0.02, yours is {q_:.5f}. The scale is sqrt(2 eps / (g' x)) with x the solution."
s_ = np.asarray(trust_step(Z_, g_, .02, damp=2.), float); q_ = .5 * s_ @ (F_ + 1.9 * np.eye(8)) @ s_; assert abs(q_ - .02) < 1e-6, "trust_step ignores its damp argument. Pass it on to fisher_times."
import tracemalloc
Z_, g_ = r_.normal(size=(4, 1500)), r_.normal(size=1500); tracemalloc.start(); trust_step(Z_, g_, .02); m_ = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
assert m_ < 8e6, "The numbers are right, but you built the whole matrix F. Multiply by v first: Z @ v has only N numbers."
`,after:'You never stored F. Each product costs about as much as one pass over the batch, and 25 of them are enough here. The plain step of the same length promises more reward, but its KL is far above the limit, so the promise is worth little.'},

gate:{title:'Which samples still push?',task:'PPO uses $\\min\\big(\\rho\\hat A,\\ \\text{clip}(\\rho,1-\\varepsilon,1+\\varepsilon)\\hat A\\big)$. Write `still_pushes`: True for the samples whose term still changes when $\\rho$ changes a little. The loop below then drops all the others from the gradient.',
hint:['Go through the cases. With a positive advantage, the term is flat once the ratio is above 1 + eps. What if it is below 1 - eps?','Positive advantage: pushes if rho < 1 + eps. Negative advantage: pushes if rho > 1 - eps.','return np.where(adv > 0, rho < 1 + eps, rho > 1 - eps)'],
starter:r`import numpy as np

def still_pushes(rho, adv, eps):
    """(N,) True where the clipped term still has a gradient."""
    return np.full(len(rho), True)      # TODO

def softmax(h):
    p = np.exp(h - h.max())
    return p / p.sum()

worth = np.array([1.0, 0.8, 0.0, -0.5])             # true average score of 4 grips
rng = np.random.default_rng(1)

def one_batch(h, K, eps, N=30, lr=1.0):
    """Collect N noisy tries, then take K gradient steps on them."""
    old = softmax(h)
    a = rng.choice(4, size=N, p=old)
    adv = worth[a] + rng.normal(size=N)
    adv = (adv - adv.mean()) / adv.std()
    for _ in range(K):
        pi = softmax(h)
        rho = pi[a] / old[a]
        w = rho * adv * still_pushes(rho, adv, eps)
        h = h + lr * np.array([np.sum(w * ((a == k) - pi[k])) for k in range(4)]) / N
    return h, rho

most, scores = [], []
for _ in range(300):
    h, rho = one_batch(np.zeros(4), K=60, eps=0.2)
    most.append(rho.max()); scores.append(softmax(h).max())
print("after 60 steps on 30 tries:")
print(f"  largest ratio {np.mean(most):.2f}, chance of the favourite grip {np.mean(scores):.2f} (before: 0.25)")
`,
solution:[['    return np.full(len(rho), True)      # TODO','    return np.where(adv > 0, rho < 1 + eps, rho > 1 - eps)']],
wrong:[[['np.where(adv > 0, rho < 1 + eps, rho > 1 - eps)','np.abs(rho - 1) < eps']],[['np.where(adv > 0, rho < 1 + eps, rho > 1 - eps)','rho < 1 + eps']],[['np.where(adv > 0, rho < 1 + eps, rho > 1 - eps)','np.where(adv > 0, rho > 1 - eps, rho < 1 + eps)']]],
check:r`
import numpy as np
rho_ = np.array([1.0, 1.5, 0.5, 1.0, 1.5, 0.5, 1.29, 0.71]); A_ = np.array([2.0, 2.0, 2.0, -1.0, -1.0, -1.0, .5, -.5])
g_ = np.asarray(still_pushes(rho_, A_, .3)); assert g_.shape == (8,), f"Return one True or False per sample. Yours has shape {g_.shape}."
g_ = g_.astype(bool); term_ = lambda r: np.minimum(r * A_, np.clip(r, .7, 1.3) * A_); w_ = np.abs(term_(rho_ + 1e-6) - term_(rho_ - 1e-6)) > 1e-9
assert not g_.all(), "Every sample still pushes. A good action that is already 1.5 times as likely should not."
assert g_[2], "A good action (advantage 2) has become half as likely. That was a mistake of the update, so it must still push back up."
assert g_[4], "A bad action (advantage -1) has become 1.5 times as likely. It must still push back down."
assert (g_ == w_).all(), f"Sample {int(np.argmax(g_ != w_))} is wrong: ratio {rho_[np.argmax(g_ != w_)]}, advantage {A_[np.argmax(g_ != w_)]}, eps 0.3."
`,after:'Without the gate, 60 steps on 30 noisy tries push one grip to a chance of 0.94 on average, whether it is the best one or not. With it, the policy moves a bit and stops. The ratio can still end above 1.2: a sample that stopped pushing can be carried along by others, since they share the same policy.'},

price:{title:'PPO with a KL price',task:'Write three small pieces. `sample_kl`: estimate $D_{KL}(\\pi_\\theta\\|\\pi_{\\theta\'})$ from the actions in the batch, as the average of $\\log\\pi_\\theta-\\log\\pi_{\\theta\'}$. `weights`: the factor in front of $\\nabla\\log\\pi_{\\theta\'}$ for $L=\\rho\\hat A+\\beta\\log\\pi_{\\theta\'}$. `next_beta`: raise the price if the KL is above the limit, lower it if below, never under 0.',
hint:['The actions in the batch come from the old policy, so a plain average over them is an average under the old policy.','The gradient of rho is rho times the gradient of log pi. So the first part gives rho * adv, and the second gives beta.','np.mean(logp_old - logp_new); rho * adv + beta; max(0.0, beta + rate * (kl - limit))'],
starter:r`import numpy as np

def sample_kl(logp_old, logp_new):
    return 0.0                          # TODO

def weights(rho, adv, beta):
    return adv                          # TODO

def next_beta(beta, kl, limit, rate=5.0):
    return beta                         # TODO

def log_softmax(h):
    h = h - h.max(axis=1, keepdims=True)
    return h - np.log(np.exp(h).sum(axis=1, keepdims=True))

rng = np.random.default_rng(2)
S, A = 6, 4                                         # 6 part shapes, 4 grips
worth = rng.normal(size=(S, A))
J = lambda h: np.mean(np.sum(np.exp(log_softmax(h)) * worth, axis=1))
exact = lambda h0, h: np.mean(np.sum(np.exp(log_softmax(h0)) * (log_softmax(h0) - log_softmax(h)), axis=1))

h, beta = np.zeros((S, A)), 0.5
for batch in range(31):
    s = rng.integers(S, size=200)
    a = np.array([rng.choice(A, p=np.exp(log_softmax(h))[k]) for k in s])
    adv = worth[s, a] + 0.5 * rng.normal(size=200)
    adv = (adv - adv.mean()) / adv.std()
    h0, l0 = h.copy(), log_softmax(h)[s, a]
    for _ in range(20):                             # 20 steps on the same batch
        lp = log_softmax(h)
        w = weights(np.exp(lp[s, a] - l0), adv, beta)
        G = np.zeros_like(h)
        np.add.at(G, (s, a), w)
        np.add.at(G, s, -w[:, None] * np.exp(lp[s]))
        h = h + 3.0 * G / 200
    kl = sample_kl(l0, log_softmax(h)[s, a])
    if batch % 5 == 0:
        print(f"batch {batch:2d}: score {J(h):.2f} of {worth.max(axis=1).mean():.2f}   KL sampled {kl:.3f}, exact {exact(h0, h):.3f}   beta {beta:.2f}")
    beta = next_beta(beta, kl, limit=0.02)
`,
solution:[['    return 0.0                          # TODO','    return np.mean(logp_old - logp_new)'],['    return adv                          # TODO','    return rho * adv + beta'],['    return beta                         # TODO','    return max(0.0, beta + rate * (kl - limit))']],
wrong:[[['np.mean(logp_old - logp_new)','np.mean(logp_new - logp_old)']],[['rho * adv + beta','rho * adv - beta']],[['rho * adv + beta','rho * (adv + beta)']],[['beta + rate * (kl - limit)','beta - rate * (kl - limit)']]],
check:r`
import numpy as np
lo_, ln_ = np.log([.5, .2, .4]), np.log([.25, .4, .4]); k_ = float(sample_kl(lo_, ln_)); t_ = float(np.mean(lo_ - ln_)); 
q_ = np.array([.7, .3]); m_ = np.array([.5, .5]); a_ = np.repeat([0, 1], [70, 30]); k2_ = float(sample_kl(np.log(q_)[a_], np.log(m_)[a_]))
assert abs(k2_) > 1e-9, "sample_kl returns 0 for two different policies."
assert k2_ > 0, "The sign is flipped. The old policy made the actions, so its log-probability comes first."
assert abs(k2_ - np.sum(q_ * np.log(q_ / m_))) < 1e-9 and abs(k_ - t_) < 1e-9, "sample_kl should be the plain average of log pi_old - log pi_new."
r_, A_ = np.array([1., 2., .5]), np.array([1., -1., 2.]); w_ = np.asarray(weights(r_, A_, .3), float)
assert not np.allclose(w_, r_ * A_ - .3), "The sign of beta is flipped. The KL term should pull the policy toward the actions it used to take, which means a positive weight."
assert np.allclose(w_, r_ * A_ + .3), "The weight should be rho * adv + beta. The beta part has no ratio in it."
assert next_beta(1., .05, .02) > 1 and next_beta(1., .001, .02) < 1, "Raise beta when the KL is above the limit, lower it when it is below."
assert abs(next_beta(1., .05, .02, rate=2.) - 1.06) < 1e-9 and next_beta(.01, 0., .02) == 0, "next_beta should be beta + rate * (kl - limit), but never below 0."
`,after:'The first batch goes far over the limit, because the price starts too low. Then the price rises and the KL drops below the limit while the score keeps climbing. At the end there is little left to gain, so the price falls to 0. Beta changes only once per batch, so it always reacts a bit late.'}
};
