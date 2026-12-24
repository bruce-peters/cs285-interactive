"""Helpers for the Lecture 11 exercises. Import with: import lab11

A table with a running belt that drags the block, a block that slides toward an edge, small learned
models, and 8x8 camera pictures. Positions on the table use scene units (1 = 18.5 cm).
"""
import numpy as np

CM = 18.5
START, GOAL, T, MAX = np.array([-1.55, 0.35]), np.array([1.5, 0.1]), 14, 0.3
DRAG, SEEN = 0.12, 0.004


# ---- the table with a belt: s = [x, z], a = commanded move ----
def belt(x):
    """How strongly the belt drags at x: 1 in the middle of the belt (x = 0.4), 0 far away from it."""
    return 1 / (1 + ((np.asarray(x) - 0.4) / 0.5) ** 8)


def real(s, a):
    """The real world: the block moves by a, and the belt drags it toward the front."""
    s, a = np.asarray(s, float), np.asarray(a, float)
    out = s + a
    out[..., 1] += DRAG * belt(s[..., 0] + a[..., 0] / 2)
    return out


_C = np.array([[x, z] for x in np.linspace(-1.9, 1.9, 12) for z in np.linspace(-1.2, 1.2, 5)])


def features(s, a):
    """63 numbers that describe a state and an action: 1, the action, and 60 smooth bumps over the table."""
    s, a = np.atleast_2d(s), np.atleast_2d(a)
    m = s + a / 2
    b = np.exp(-((m[:, None] - _C[None]) ** 2).sum(2) / (2 * 0.42 ** 2))
    return np.hstack([np.ones((len(s), 1)), 5 * a, b])


REG = np.diag([1e-4] * 3 + [0.02] * 60)


def random_moves(n=80, seed=0):
    """n random moves on the left side of the table. Returns S, A, S2."""
    g, S, A, S2, s = np.random.default_rng(seed), [], [], [], np.array([-1.5, 0.2])
    for i in range(n):
        while True:
            h, r = 2 * np.pi * g.uniform(), 0.08 + 0.2 * g.uniform()
            a = r * np.array([np.cos(h), np.sin(h)])
            q = real(s, a)
            if -1.85 < q[0] < -0.45 and abs(q[1]) < 1.1:
                break
            if g.uniform() < 0.1:
                s = np.array([-1.2, 0.0])
        q = q + SEEN * g.normal(size=2)
        S.append(s), A.append(a), S2.append(q)
        s = q
    return np.array(S), np.array(A), np.array(S2)


def plan(f, s, n, goal=GOAL):
    """n equal moves that bring the block to the goal according to the model f. Returns shape (n, 2)."""
    c = goal - s
    for _ in range(25):
        a = c / n
        a = a * min(1, MAX / max(1e-9, np.linalg.norm(a)))
        x = np.array(s, float)
        for _ in range(n):
            x = np.asarray(f(x, a)).reshape(2)
        c = c + 0.8 * (goal - x)
        if np.linalg.norm(goal - x) < 1e-4:
            break
    a = c / n
    a = a * min(1, MAX / max(1e-9, np.linalg.norm(a)))
    return np.tile(a, (n, 1))


# ---- planning past two mugs with a drag that is unknown on part of the table ----
MUGS, HIT = np.array([[0.8, -0.4], [0.8, 0.4]]), 0.3
GO, END, STEPS = np.array([-1.55, 0.1]), np.array([1.55, 0.0]), 12


def true_drag(x):
    """The real sideways drag at x. The models have to learn it."""
    return 0.04 / (1 + ((np.asarray(x) + 0.3) / 0.45) ** 8)


_K, _X = np.linspace(-1.8, 1.8, 16), np.linspace(-1.9, 1.9, 121)
_bump = lambda x: np.exp(-((np.asarray(x)[..., None] - _K) ** 2) / (2 * 0.24 ** 2))


def drag_models(n, seed, x=None, y=None):
    """n models of the sideways drag. Each starts from its own random guess and is fitted to the data (x, y)."""
    g = np.random.default_rng(seed)
    if x is None:
        x = -1.8 + 0.95 * g.uniform(size=20)
        y = true_drag(x) + SEEN * g.normal(size=20)
    out = []
    for _ in range(n):
        w0, i = 0.028 * g.normal(size=16), g.integers(len(x), size=len(x))
        P = _bump(x[i])
        w = w0 + np.linalg.solve(P.T @ P + 0.01 * np.eye(16), P.T @ (y[i] - P @ w0))
        out.append(lambda q, v=_bump(_X) @ w: float(np.interp(q, _X, v)))
    return out


def reward(P):
    """Reward of one path (13, 2): end near the goal, short path, 8 points off for touching a mug or leaving the table."""
    P = np.asarray(P, float)
    d = np.diff(P, axis=0)
    hit = False
    for m in MUGS:
        u = np.clip(((m - P[:-1]) * d).sum(1) / ((d ** 2).sum(1) + 1e-9), 0, 1)
        hit |= bool((np.linalg.norm(P[:-1] + u[:, None] * d - m, axis=1) < HIT).any())
    off = bool((abs(P[:, 1]) > 1.25).any())
    return -(2 * np.linalg.norm(P[-1] - END) + 0.5 * np.linalg.norm(d, axis=1).sum() + 8 * (hit or off))


def candidates():
    """102 sequences of 12 moves: a bow of many sizes, to the back or to the front, with several end corrections."""
    t = np.arange(STEPS + 1) / STEPS
    out = []
    for bow in np.linspace(-1.12, 1.12, 17):
        for fix in np.linspace(-0.5, 0.25, 6):
            z = 0.1 - 0.1 * t + bow * np.sin(np.pi * t) ** 0.35 + fix * t
            out.append(np.diff(np.stack([-1.55 + 3.1 * t, z], 1), axis=0))
    return np.array(out)


# ---- pictures of a block, 8 x 8 pixels, seen from above ----
_G = np.linspace(-1.15, 1.15, 8)


def picture(p):
    """Pictures (N, 64) of a block at the positions p (N, 2), each between -0.9 and 0.9."""
    p = np.atleast_2d(p)
    gx, gz = np.meshgrid(_G, _G)
    return np.exp(-((p[:, :1] - gx.ravel()) ** 2 + (p[:, 1:] - gz.ravel()) ** 2) / (2 * 0.24 ** 2 * 1.6))


def where(o):
    """Position of the block in pictures (N, 64): the brightness-weighted center of the bright pixels."""
    w = np.maximum(0, np.atleast_2d(o) - 0.3)
    gx, gz = np.meshgrid(_G, _G)
    n = w.sum(1, keepdims=True) + 1e-9
    return np.hstack([w @ gx.reshape(-1, 1), w @ gz.reshape(-1, 1)]) / n


class Net:
    """Two layers with tanh between them. forward, backward and Adam, all with numpy."""

    def __init__(self, i, h, o, g, gain=1.0):
        self.w = [gain * g.normal(size=(i, h)) / i ** 0.5, gain * g.uniform(-1, 1, h), g.normal(size=(h, o)) / h ** 0.5, np.zeros(o)]
        self.m, self.v, self.g, self.t = [0 * p for p in self.w], [0 * p for p in self.w], [0 * p for p in self.w], 0

    def __call__(self, x):
        return np.tanh(np.atleast_2d(x) @ self.w[0] + self.w[1]) @ self.w[2] + self.w[3]

    def forward(self, x):
        """Output of the network, and the tape that backward needs."""
        h = np.tanh(x @ self.w[0] + self.w[1])
        return h @ self.w[2] + self.w[3], (x, h)

    def backward(self, tape, d):
        """Adds up gradients. d is the slope of the loss at the output. Returns the slope at the input."""
        x, h = tape
        e = (d @ self.w[2].T) * (1 - h ** 2)
        for q, n in zip(self.g, [x.T @ e, e.sum(0), h.T @ d, d.sum(0)]):
            q += n
        return e @ self.w[0].T

    def adam(self, lr):
        """One Adam step with the gradients so far, then sets them to 0."""
        self.t += 1
        for w, g, m, v in zip(self.w, self.g, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            w -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
            g[...] = 0


def train(steps=1500, W=20.0, seed=0, batch=24):
    """Trains encoder, decoder and transition together on random moves. Returns g(o), h(s), f(s, a)."""
    r = np.random.default_rng(seed)
    enc, dec = Net(64, 32, 2, r), Net(2, 32, 64, r, 1.5)
    A = np.hstack([np.eye(2), 0.3 * r.normal(size=(2, 2)), np.zeros((2, 1))])
    m, v = 0 * A, 0 * A
    for t in range(1, steps + 1):
        p, a = r.uniform(-0.9, 0.9, (batch, 2)), r.uniform(-0.3, 0.3, (batch, 2))
        q = np.clip(p + a, -0.9, 0.9)
        a = q - p
        o, o2 = picture(p), picture(q)
        s, e1 = enc.forward(o)
        s2, e2 = enc.forward(o2)
        y, d1 = dec.forward(s)
        y2, d2 = dec.forward(s2)
        z = np.hstack([s, a, np.ones((batch, 1))])
        e = 2 * W / batch * (z @ A.T - s2)
        enc.backward(e1, dec.backward(d1, 2 / batch * (y - o)) + e @ A[:, :2])
        enc.backward(e2, dec.backward(d2, 2 / batch * (y2 - o2)) - e)
        lr = 0.006 if t < 0.7 * steps else 0.002
        enc.adam(lr), dec.adam(lr)
        g = e.T @ z
        m += 0.1 * (g - m)
        v += 0.001 * (g * g - v)
        A -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return enc, dec, lambda s, a: np.hstack([np.atleast_2d(s), np.atleast_2d(a), np.ones((len(np.atleast_2d(s)), 1))]) @ A.T


# ---- sliding a part: faster is better until it tips over ----
SPEEDS = np.linspace(-1, 1, 101)


def score(x):
    """Real score of a slide at speed x. It rises until x = 0.55, then the part tips over."""
    x = np.asarray(x, float)
    up = 0.2 + 0.6 * (x + 1) / 1.55
    return np.where(x < 0.55, up, np.maximum(0.02, up - 6 * (x - 0.55)))


def _phi(x):
    x = np.asarray(x, float)[:, None]
    return np.hstack([np.ones_like(x), x, np.exp(-((x - (-1.08 + 0.18 * np.arange(13))) ** 2) / (2 * 0.17 ** 2))])


def speed_model(x, y):
    """Bayesian regression. Returns the predicted score and its spread for every entry of SPEEDS."""
    P, F = _phi(x), _phi(SPEEDS)
    S = np.linalg.inv(P.T @ P / 0.04 ** 2 + np.diag([1.0] * 2 + [1 / 0.15 ** 2] * 13))
    return F @ S @ (P.T @ np.asarray(y)) / 0.04 ** 2, np.sqrt(np.einsum("ij,jk,ik->i", F, S, F))
