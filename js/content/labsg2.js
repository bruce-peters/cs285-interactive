// Python exercise for guest talk 2.
const r=String.raw;
export const labs={
probe:{title:'Look first, then push',task:r`A drawer opens only if you push in a hidden direction $w$ (length 1, no negative parts). After a push $a$ the run goes on with chance $a^\top w/\gamma$. You may push with length at most 1. Write ~next_push~: use the first $d$ pushes to read off $w$, then push along your estimate.`.replaceAll('~','`'),
hint:['A push along one axis only feels one number of w. So d pushes along the d axes tell you everything.','Push i should be gamma times the i-th unit vector. Then the chance to go on is gamma * w[i] / gamma, which is w[i].','If len(seen) < d: return gamma * np.eye(d)[len(seen)]. Otherwise: return np.array(seen).'],
starter:r`import numpy as np

gamma = 0.95

# chance that the run goes on after push a
def go_on(a, w):    return min(a @ w / gamma, 1.0)
# pays only inside a small cap around w
def reward(a, w):   return max(a @ w - gamma, 0.0)

def next_push(seen, d):
    """seen: list of the chances to go on, one for every push so far. d: number of dimensions.
    Returns the next push, a vector with d numbers and length at most 1."""
    # TODO: the first d pushes go along the axes, the last one uses what you saw
    return np.ones(d) / np.sqrt(d)

def random_direction(rng, d):
    w = np.abs(rng.normal(size=d))
    return w / np.linalg.norm(w)

rng = np.random.default_rng(0)
for d in [3, 5, 10, 20]:
    found_online = found_log = 0
    for trial in range(200):
        w = random_direction(rng, d)
        # a fixed log with just as many pushes
        log = [random_direction(rng, d) for _ in range(d + 1)]
        found_log += max(reward(a, w) for a in log) > 0
        seen = []
        for t in range(d + 1):
            a = next_push(list(seen), d)
            seen.append(go_on(a, w))
        found_online += reward(a, w) > 0
    print(f"d = {d:2d}, {d + 1:2d} pushes:  fixed log finds the reward {found_log / 2:3.0f}%,  looking first {found_online / 2:3.0f}%")
`,
solution:[['    # TODO: the first d pushes go along the axes, the last one uses what you saw\n    return np.ones(d) / np.sqrt(d)','    if len(seen) < d:\n        return gamma * np.eye(d)[len(seen)]\n    return np.array(seen)']],
check:r`
import numpy as np
_r = np.random.default_rng(5)
for d_ in (2, 4, 9):
    w_ = random_direction(_r, d_); seen_ = []; pushes_ = []
    for t_ in range(d_ + 1):
        a_ = np.asarray(next_push(list(seen_), d_), float)
        assert a_.shape == (d_,), f"Return a vector with {d_} numbers for d = {d_}."
        assert np.linalg.norm(a_) <= 1 + 1e-6, "A push may have length 1 at most." + ("" if t_ < d_ else " The chance you saw is a @ w / gamma. After pushes of length gamma along the axes, the chances ARE the numbers of w.")
        if t_ < d_:
            assert np.count_nonzero(np.abs(a_) > 1e-9) == 1, "Each of the first d pushes should go along one axis only, so that it tells you one number of w."
        pushes_.append(a_); seen_.append(go_on(a_, w_))
    axes_ = {int(np.argmax(np.abs(p))) for p in pushes_[:-1]}
    assert len(axes_) == d_, "Use every axis once. The number of pushes so far, len(seen), tells you which one is next."
    assert np.allclose(pushes_[-1] / np.linalg.norm(pushes_[-1]), w_), "The last push should point along w. Build it from the chances you saw."
    assert reward(pushes_[-1], w_) > 0.049, "The direction is right, but the push is too short to pay. After pushes of length gamma, the chances you saw ARE the numbers of w."
`,
wrong:[[['np.eye(d)[len(seen)]','np.eye(d)[0]']],[['return np.array(seen)','return gamma * np.array(seen)']],[['return np.array(seen)','return np.ones(d) / np.sqrt(d)']]],
after:'With 20 dimensions, 21 fixed pushes practically never find the reward. 21 pushes that build on each other always do. Nothing about the drawer changed. The only difference is that each push may depend on what came before.'}};
