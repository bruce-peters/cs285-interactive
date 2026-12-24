// Python exercise for guest talk 5.
const r=String.raw;
export const labs={
shortcut:{title:'Teach a policy to take big steps',task:r`Write ~target~. It returns what the network should output for one step of length $2d$: the average of two steps of length $d$, taken one after the other. ~s(x, t, d)~ is the current network. It returns a velocity.`.replaceAll('~','`'),
hint:['Take the first small step with the network. You land at a new place, at a later time. Then ask the network again, from there.','first = s(x, t, d). After it you are at x + d * first, and the time is t + d.','second = s(x + d * first, t + d, d); return (first + second) / 2'],
starter:r`import numpy as np

MUG = 0.32  # an action closer to 0 than this hits the mug

def flow(x, t):
    """Exact flow matching velocity for demos that pass a mug at -0.75 or +0.75."""
    weight = velocity = 0
    for m in (-0.75, 0.75):
        var = t * t * 0.13 ** 2 + (1 - t) ** 2
        w = np.exp(-(x - t * m) ** 2 / (2 * var)) + 1e-300
        weight += w
        velocity += w * (m + (t * 0.13 ** 2 - (1 - t)) * (x - t * m) / var)
    return velocity / weight

def target(s, x, t, d):
    """s(x, t, d): velocity for a step of length d from place x (an array) at time t.
    Returns the velocity for ONE step of length 2 * d.
    It ends where two small steps end."""
    # TODO: first small step, second small step from where you landed, then the average
    return np.zeros_like(x)

grid = np.linspace(-3, 3, 241)
# the smallest steps come from flow matching
s, d = (lambda x, t, d: flow(x, t)), 1 / 64
while d < 1:  # 1/64 teaches 1/32, that teaches 1/16, ... up to 1
    table = {t: target(s, grid, t, d) for t in np.arange(0, 1, 2 * d)}
    s = lambda x, t, d, table=table: np.interp(x, grid, table.get(t, 0 * grid))  # 0 at times it never learned
    d *= 2

noise = np.random.default_rng(0).normal(size=5000)
crash = lambda x: f"{np.mean(np.abs(x) < MUG):.1%} of the actions hit the mug"
print("plain flow, 1 call:    ", crash(noise + flow(noise, 0.0)))
print("shortcut,   1 call:    ", crash(noise + s(noise, 0.0, 1.0)))
x = noise.copy()
for k in range(64):
    x += flow(x, k / 64) / 64
print("plain flow, 64 calls:  ", crash(x))
`,
solution:[['    # TODO: first small step, second small step from where you landed, then the average\n    return np.zeros_like(x)','    first = s(x, t, d)\n    second = s(x + d * first, t + d, d)\n    return (first + second) / 2']],
check:r`
import numpy as np
_s = lambda x, t, d: np.sin(3 * x) + 2 * t * t - x * d
_x = np.random.default_rng(4).normal(size=9)
for _t, _d in ((0.25, 0.125), (0.0, 0.5), (0.5, 0.25)):
    a_ = _s(_x, _t, _d); b_ = _s(_x + _d * a_, _t + _d, _d); want = (a_ + b_) / 2
    got = np.asarray(target(_s, _x.copy(), _t, _d), float)
    assert got.shape == _x.shape, "Return one velocity for every entry of x."
    assert not np.allclose(got, a_), "This is only the first small step. Take a second one from where it landed."
    assert not np.allclose(got, _s(_x, _t, 2 * _d)), "The network has not learned steps of length 2 * d yet. That is what you are teaching it. Ask it twice, with length d."
    assert not np.allclose(got, (a_ + _s(_x + _d * a_, _t + 2 * _d, _d)) / 2), "The second step starts when the first one ends. Its time is t + d, not t + 2 * d."
    assert not np.allclose(got, a_ + b_), "You added the two velocities. The big step is twice as long, so its velocity is the AVERAGE."
    assert not np.allclose(got, (a_ + _s(_x, _t + _d, _d)) / 2), "The second step must start where the first one landed: x + d * first."
    assert not np.allclose(got, (a_ + _s(_x + _d * a_, _t, _d)) / 2), "The second step happens later. Its time is t + d."
    assert not np.allclose(got, (a_ + _s(_x + a_, _t + _d, _d)) / 2), "A velocity is not a distance. The first step moves x by d * first."
    assert np.allclose(got, want), f"For a made-up network the first target should be {want[0]:.3f}, yours is {got[0]:.3f}."
`,
wrong:[[['/ 2','']],[['s(x + d * first, t + d, d)','s(x, t + d, d)']],[['t + d, d)\n','t, d)\n']],[['x + d * first','x + first']]],
after:'One call now does the work of 64. In the real method there is one network for all step lengths, and all of them train at the same time. Here each level is a table, so you can watch how 1/64 teaches 1/32, and so on up to 1.'}};
