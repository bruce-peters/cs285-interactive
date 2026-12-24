// Python exercises for Lecture 17.
const r=String.raw;
export const labs={
lemma:{title:'Check the simulation lemma',task:'Learn a model by counting, then write the right-hand side of the simulation lemma, $\\gamma\\,(I-\\gamma\\hat P^\\pi)^{-1}(P-\\hat P)\\,V^\\pi$. It must equal $Q^\\pi-\\hat Q^\\pi$ in every state and action, whatever the model looks like.',
hint:['Work with vectors that have one entry per pair (s, a). There are S times A of them.','state_action(Phat, pi) is the matrix with a hat. (P - Phat) @ V has shape (S, A). Flatten it with .ravel().','e = ((P - Phat) @ V).ravel(); return gamma * np.linalg.solve(np.eye(e.size) - gamma * state_action(Phat, pi), e).reshape(P.shape[:2])'],
starter:r`import numpy as np
gamma = 0.9
rng = np.random.default_rng(0)
S, A = 8, 3
P = rng.dirichlet(np.ones(S) * 0.3, size=(S, A))   # P[s, a, s'], the real robot
R = rng.random((S, A))                             # known rewards, between 0 and 1
pi = rng.dirichlet(np.ones(A), size=S)             # the policy we judge

def state_action(P, pi):
    """(S*A, S*A): the chance to go from pair (s, a) to pair (s', a') when pi picks a'."""
    return np.einsum('sat,tb->satb', P, pi).reshape(P.shape[0] * P.shape[1], -1)

def q_values(P, pi):
    """Q of pi (S, A), solved exactly for the world P."""
    M = state_action(P, pi)
    return np.linalg.solve(np.eye(len(M)) - gamma * M, R.ravel()).reshape(R.shape)

def learn_model(N, rng):
    """Try every (s, a) N times and count where you land."""
    return np.array([[rng.multinomial(N, P[s, a]) / N for a in range(A)] for s in range(S)])

def lemma(P, Phat, pi):
    """(S, A): the right-hand side of the simulation lemma."""
    V = np.sum(pi * q_values(P, pi), axis=1)       # V of pi in the real world
    return np.zeros(P.shape[:2])                   # TODO

print("    N   |Q - Qhat|   lemma off by   one-step bound   |P - Phat|_1 bound")
for N in [10, 100, 1000, 10000]:
    Phat = learn_model(N, rng)
    diff = q_values(P, pi) - q_values(Phat, pi)
    V = np.sum(pi * q_values(P, pi), axis=1)
    step = np.abs((P - Phat) @ V).max()
    l1 = np.abs(P - Phat).sum(axis=2).max()
    print(f"{N:5d} {np.abs(diff).max():12.3f} {np.abs(diff - lemma(P, Phat, pi)).max():14.1e} {gamma / (1 - gamma) * step:16.2f} {gamma / (1 - gamma)**2 * l1:20.1f}")
`,
solution:[['    return np.zeros(P.shape[:2])                   # TODO','    e = ((P - Phat) @ V).ravel()\n    return gamma * np.linalg.solve(np.eye(e.size) - gamma * state_action(Phat, pi), e).reshape(P.shape[:2])']],
wrong:[[['gamma * state_action(Phat, pi)','gamma * state_action(P, pi)']],[['((P - Phat) @ V)','((Phat - P) @ V)']],[['    return gamma * np.linalg.solve','    return np.linalg.solve']],[['return gamma * np.linalg.solve(np.eye(e.size) - gamma * state_action(Phat, pi), e).reshape(P.shape[:2])','return q_values(P, pi) - q_values(Phat, pi)']]],
check:r`
import numpy as np
r_ = np.random.default_rng(21); a_, b_ = r_.dirichlet(np.ones(S) * .4, size=(S, A)), r_.dirichlet(np.ones(S) * .4, size=(S, A)); p_ = r_.dirichlet(np.ones(A), size=S)
_q, seen_ = q_values, []
def q_values(P, pi):
    seen_.append(P is b_); return _q(P, pi)
g_ = np.asarray(lemma(a_, b_, p_), float); q_values = _q
assert not any(seen_), "Do not use the Q-values of the learned model here. V is the real one, and Phat only appears in P - Phat and inside the inverse."
assert g_.shape == (S, A), f"Return one number per state and action, shape {(S, A)}. Yours is {g_.shape}."
w_ = q_values(a_, p_) - q_values(b_, p_)
assert np.abs(g_).max() > 0, "Still all zeros."
assert not np.allclose(g_, -w_), "The sign is flipped: P minus Phat, in that order."
assert not np.allclose(g_ * gamma, w_), "The gamma in front is missing."
assert np.allclose(g_, w_), "It does not equal Q - Qhat. The inverse uses the learned model, and V comes from the real one."
`,after:'The two sides agree to about 15 digits. That is what an identity looks like. The bounds are different: both hold, but the first is a few times above the real error, and the second several hundred times. With 100 times more data, everything falls by roughly a factor of 10.'},

rounds:{title:'Follow the error through the rounds',task:'Complete `track`. In each round, compute $\\hat Q_{k+1}=\\text{fit}(\\hat{\\mathcal T}\\hat Q_k)$, its new error $\\varepsilon_k=\\|\\hat Q_{k+1}-\\mathcal T\\hat Q_k\\|_\\infty$ against the <b>true</b> backup, and the bound from the recursion: new bound $=\\varepsilon_k+\\gamma\\,\\cdot$ old bound.',
hint:['The new error compares what you got with what a perfect round would have given you from the same Q.','Q_new = fit(backup(Phat, Q)); eps = np.abs(Q_new - backup(P, Q)).max()','bound = eps + gamma * bound; then Q = Q_new'],
starter:r`import numpy as np
gamma = 0.9
rng = np.random.default_rng(1)
S, A = 12, 2                                    # 12 cells in a row, move left or right
P = np.zeros((S, A, S))
for s in range(S):
    for a, d in enumerate([-1, 1]):
        P[s, a, np.clip(s + d, 0, S - 1)] += 0.8
        P[s, a, np.clip(s - d, 0, S - 1)] += 0.2
R = np.zeros((S, A)); R[S - 1] = 1.0            # the last cell pays 1

def backup(P, Q):
    return R + gamma * P @ Q.max(axis=1)

def fit_blocks(size):
    """Best fit in the max norm with one number per block of cells: halfway between min and max."""
    def fit(Y):
        B = Y.reshape(S // size, size, A)
        return np.repeat((B.min(axis=1) + B.max(axis=1)) / 2, size, axis=0)
    return fit

def track(P, Phat, fit, Q_star, K):
    """Return errors, new, bounds. errors and bounds have K + 1 entries, new has K."""
    Q = np.zeros_like(Q_star)
    bound = np.abs(Q - Q_star).max()
    errors, new, bounds = [bound], [], [bound]
    for k in range(K):
        eps = 0.0                               # TODO: one round, its new error, the new bound
        errors.append(np.abs(Q - Q_star).max()); new.append(eps); bounds.append(bound)
    return np.array(errors), np.array(new), np.array(bounds)

Q_star = np.zeros((S, A))
for _ in range(500):
    Q_star = backup(P, Q_star)
def counts(N):
    return np.array([[rng.multinomial(N, P[s, a]) / N for a in range(A)] for s in range(S)])

print("after 60 rounds            error   largest eps   bound   largest eps / (1 - gamma)")
for name, Phat, size in [("table, exact", P, 1), ("table, 20 samples", counts(20), 1), ("blocks of 3, exact", P, 3), ("blocks of 3, 20 samples", counts(20), 3)]:
    e, n, b = track(P, Phat, fit_blocks(size), Q_star, 60)
    print(f"{name:24s} {e[-1]:7.3f} {n.max():13.3f} {b[-1]:7.3f} {n.max() / (1 - gamma):27.3f}")
`,
solution:[['        eps = 0.0                               # TODO: one round, its new error, the new bound','        Q_new = fit(backup(Phat, Q))\n        eps = np.abs(Q_new - backup(P, Q)).max()\n        bound = eps + gamma * bound\n        Q = Q_new']],
wrong:[[['np.abs(Q_new - backup(P, Q)).max()','np.abs(Q_new - backup(Phat, Q)).max()']],[['bound = eps + gamma * bound','bound = gamma * (eps + bound)']],[['        Q_new = fit(backup(Phat, Q))','        Q_new = fit(backup(P, Q))']],[['bound = eps + gamma * bound','bound = eps + bound']]],
check:r`
import numpy as np
r_ = np.random.default_rng(6); h_ = np.array([[r_.multinomial(7, P[s, a]) / 7 for a in range(A)] for s in range(S)]); 
for f_ in (fit_blocks(2), fit_blocks(1)):
    e_, n_, b_ = map(np.asarray, track(P, h_, f_, Q_star, 9)); assert e_.shape == (10,) and n_.shape == (9,) and b_.shape == (10,), "errors and bounds need K + 1 numbers, new needs K."
    q_ = np.zeros((S, A)); w_ = [np.abs(q_ - Q_star).max()]; E_, N_, B_ = list(w_), [], list(w_)
    for _ in range(9):
        z_ = f_(R + gamma * h_ @ q_.max(axis=1)); N_.append(np.abs(z_ - (R + gamma * P @ q_.max(axis=1))).max()); B_.append(N_[-1] + gamma * B_[-1]); q_ = z_; E_.append(np.abs(q_ - Q_star).max())
    assert np.allclose(e_, E_), "The errors of Q are not right. Each round should back up with the learned model Phat, fit, and then replace Q."
    assert n_.max() > 0, "The new errors are all 0. Compare Q_new with the backup that uses the real P."
    assert np.allclose(n_, N_), "The new error is not right. Compare with the backup that uses the real P, from the same old Q."
    assert not np.allclose(b_[1:], np.array(N_) + gamma * np.array(E_[:-1])), "You multiply the measured error by gamma. The bound may only use the old bound, since you cannot measure the error without knowing Q_star."
    assert np.allclose(b_, B_), "The bound is not right. Only the old bound is multiplied by gamma, not the new error."
`,after:'With an exact table, the error goes to 0. Samples and blocks each add a new error in every round, and then the error settles at a level above 0. The bound always holds. With samples or blocks it is 2 to 7 times too high here, because the bound assumes that the worst errors of all rounds pile up in the same place.'},

shrink:{title:'Measure the shrinking',task:'Write `backup`, one round of value iteration: $(\\mathcal TV)(s)=\\max_a\\big[r(s,a)+\\gamma\\sum_{s\'}P(s\'|s,a)V(s\')\\big]$. Then write `ratio`: the size of $\\mathcal TV-\\mathcal TU$ divided by the size of $V-U$, for any way `size` of measuring a vector.',
hint:['P @ V gives a number for each state and action. Add the reward, then take the best action.','backup: (R + gamma * P @ V).max(axis=1)','ratio: size(backup(P, R, V) - backup(P, R, U)) / size(V - U)'],
starter:r`import numpy as np
gamma = 0.9
largest = lambda x: np.abs(x).max()
root_of_squares = lambda x: np.sqrt(np.sum(x**2))

def backup(P, R, V):
    """V has shape (S,), P (S, A, S), R (S, A). Return the new values, shape (S,)."""
    return V                    # TODO

def ratio(size, P, R, V, U):
    return 1.0                  # TODO

rng = np.random.default_rng(0)
S, A = 10, 3
print("worst ratio over 3001 pairs of guesses")
worlds = {"random moves": rng.dirichlet(np.ones(S), size=(S, A))}
hub = np.zeros((S, A, S)); hub[:, 0, 0] = 1; hub[np.arange(S), 1, np.arange(S)] = 1; hub[np.arange(S), 2, np.roll(np.arange(S), 1)] = 1
worlds["every cell can jump to cell 0"] = hub
for name, P in worlds.items():
    R = rng.random((S, A))
    pairs = [(10 * rng.random(S), 10 * rng.random(S)) for _ in range(3000)]
    spike = 10 * rng.random(S); up = spike.copy(); spike[0] = 20; up[0] = 30
    pairs.append((up, spike))
    print(f"{name:30s} largest gap {max(ratio(largest, P, R, V, U) for V, U in pairs):.3f}, root of squares {max(ratio(root_of_squares, P, R, V, U) for V, U in pairs):.3f}")
`,
solution:[['    return V                    # TODO','    return (R + gamma * P @ V).max(axis=1)'],['    return 1.0                  # TODO','    return size(backup(P, R, V) - backup(P, R, U)) / size(V - U)']],
wrong:[[['(R + gamma * P @ V).max(axis=1)','(R + gamma * P @ V).mean(axis=1)']],[['(R + gamma * P @ V).max(axis=1)','R.max(axis=1) + gamma * (P @ V).max(axis=1)']],[['size(backup(P, R, V) - backup(P, R, U)) / size(V - U)','size(backup(P, R, V) - backup(P, R, U))']]],
check:r`
import numpy as np
r_ = np.random.default_rng(12); P_ = r_.dirichlet(np.ones(7) * .5, size=(7, 4)); R_ = 3 * r_.random((7, 4)); a_, b_ = 5 * r_.random(7), 5 * r_.random(7)
t_ = lambda V: np.max(R_ + gamma * np.einsum('sat,t->sa', P_, V), axis=1); g_ = np.asarray(backup(P_, R_, a_), float)
assert g_.shape == (7,), f"backup should return one value per state. Yours has shape {g_.shape}."
assert not np.allclose(g_, a_), "backup still returns V itself."
assert np.allclose(g_, t_(a_)), "backup should add reward and next value for each action first, and then take the best action."
for z_ in (largest, root_of_squares):
    assert abs(ratio(z_, P_, R_, a_, b_) - z_(t_(a_) - t_(b_)) / z_(a_ - b_)) < 1e-9, "ratio should be the size of the gap after the backup divided by the size of the gap before it."
`,after:'The largest gap never shrinks by less than a factor of 0.9, in any world. The root of squares can grow: in the second world, one wrong cell makes ten cells wrong. That is why the proof uses the largest gap, and why fits that minimize squares (Lecture 7) lose the guarantee.'}
};
