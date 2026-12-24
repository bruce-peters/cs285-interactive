// Python exercise for guest talk 6.
const r=String.raw;
export const labs={
halves:{title:'Divide and conquer on two logged paths',task:r`~V[s, g]~ is $\gamma^{\text{steps from s to g}}$, or 0 if no way is known yet. The TD round is given: take one logged step, then use ~V~. Write ~divide_round~: for every pair, try every place $w$ as a halfway point, and keep the best $V(s,w)\cdot V(w,g)$.`.replaceAll('~','`'),
hint:['Compare with td_round. It multiplies "one logged step" with V. You need V with V.','You want a table with three indices: V[s, w] * V[w, g]. Build it with V[:, :, None] * V[None, :, :], and look which index is w.','return np.maximum(V, (V[:, :, None] * V[None, :, :]).max(axis=1))'],
starter:r`import numpy as np

gamma, n = 0.98, 80
log_1 = list(range(0, 50))  # the first logged path visits places 0 to 49
# the second one crosses it at place 30
log_2 = list(range(50, 60)) + [30] + list(range(60, 80))
E = np.zeros((n, n))  # E[s, s2] = gamma if a log goes from s to s2 in one step
for path in (log_1, log_2):
    for a, b in zip(path[:-1], path[1:]):
        E[a, b] = gamma

def td_round(V):
    """Best over all logged steps s -> s2 of gamma * V[s2, g]."""
    return np.maximum(V, (E[:, :, None] * V[None, :, :]).max(axis=1))

def divide_round(V):
    """Best over all halfway points w of V[s, w] * V[w, g].
    Returns the new (n, n) table."""
    # TODO
    return V

def rounds_until_known(update, start, goal):
    V = np.maximum(np.eye(n), E)  # known: you are there, or it is one logged step
    for k in range(1, 101):
        V = update(V)
        if V[start, goal] > 0:
            return f"known after {k:2d} rounds: {np.log(V[start, goal]) / np.log(gamma):.0f} steps"
    return "still unknown after 100 rounds"

print("from place 0 to place 79. No single log goes all the way.")
print("one step at a time: ", rounds_until_known(td_round, 0, 79))
print("divide and conquer: ", rounds_until_known(divide_round, 0, 79))
`,
solution:[['    # TODO\n    return V','    products = V[:, :, None] * V[None, :, :]\n    return np.maximum(V, products.max(axis=1))']],
check:r`
import numpy as np
_r = np.random.default_rng(8)
for _ in range(3):
    V_ = _r.random((6, 6)) * (_r.random((6, 6)) < 0.6)
    np.fill_diagonal(V_, 1.0)
    P_ = np.array([[[V_[s, w] * V_[w, g] for w in range(6)] for g in range(6)] for s in range(6)])
    want = P_.max(2)
    try:
        got = np.asarray(divide_round(V_.copy()), float)
    except ValueError:
        raise AssertionError("The shapes do not fit for a table of another size. Use only V in divide_round, not the logged steps E or the number n.")
    assert got.shape == (6, 6), "Return a table with one value for every pair (s, g). One index must disappear when you take the max."
    assert not np.allclose(got, V_), "The result is the same table as before. Combine V[s, w] with V[w, g], and take the max over w, which is axis 1."
    assert not np.allclose(got, np.maximum(V_, V_ @ V_)) and not np.allclose(got, V_ @ V_), "V @ V adds up all halfway points. Take the best one, so use max in place of the sum."
    assert not np.allclose(got, np.maximum(V_, P_.mean(2))), "Take the best halfway point, not the average over all of them."
    assert not np.allclose(got, np.maximum(V_, np.array([[max(V_[s, w] + V_[w, g] for w in range(6)) for g in range(6)] for s in range(6)]))), "Steps add up, so values multiply: gamma^a * gamma^b = gamma^(a + b)."
    assert np.allclose(got, want), "Some pairs are wrong. The halfway point w is the SECOND index of the first V and the FIRST index of the second one. Take the max over that index."
`,
wrong:[[['products.max(axis=1)','products.mean(axis=1)']],[['V[:, :, None] * V[None, :, :]','V[:, :, None] + V[None, :, :]']],[['products.max(axis=1)','products.max(axis=2)']]],
after:'50 steps, 49 rounds one step at a time, and 6 rounds by halves. Both also found a way that no single log contains, by changing from one log to the other at place 30. With a table and no errors, the best halfway point is safe. With a network it picks lucky errors, and that is the problem the demo shows.'}};
