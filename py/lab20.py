"""Helper for the Lecture 20 exercises: carrying a cup across a table with a laptop on it. NumPy only."""
import numpy as np


def _lse(v, axis):
    m = v.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(v - m).sum(axis=axis, keepdims=True))).squeeze(axis)


# ---- a grid of 11 by 7 cells. One run is a list of T cells, moves are one cell or stay ----
NX, NZ, T = 11, 7, 18
N = NX * NZ
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)]


def cell(x, z):
    """The number of the cell in column x and row z."""
    return z * NX + x


START, GOAL = cell(0, 3), cell(10, 3)
NEXT = np.array([[cell(min(NX - 1, max(0, x + dx)), min(NZ - 1, max(0, z + dz))) for dx, dz in MOVES]
                 for z in range(NZ) for x in range(NX)])


def _walk(*corners):
    P = [cell(*corners[0])]
    for x, z in corners[1:]:
        while P[-1] % NX != x:
            P.append(P[-1] + (1 if x > P[-1] % NX else -1))
        while P[-1] // NX != z:
            P.append(P[-1] + (NX if z > P[-1] // NX else -NX))
    return P + [P[-1]] * (T - len(P))


# three demonstrations: behind the laptop, which stands on columns 4 to 6, rows 3 and 4
DEMOS = [_walk((0, 3), (0, 1), (9, 1), (9, 3), (10, 3)), _walk((0, 3), (0, 1), (10, 1), (10, 3)),
         _walk((0, 3), (0, 1), (2, 1), (2, 0), (9, 0), (9, 1), (10, 1), (10, 3))]


def soft_policy(r):
    """Backward pass for a reward per cell. Returns pi[t, s, a] for t = 0 .. T-2, and log Z."""
    V, pi = np.array(r, float), []
    for _ in range(T - 1):
        Q = V[NEXT]
        L = _lse(Q, 1)
        pi.append(np.exp(Q - L[:, None]))
        V = r + L
    return np.array(pi[::-1]), V[START]


def show(v, fmt="{:5.1f}"):
    """Print one number per cell, back row first."""
    for row in np.reshape(v, (NZ, NX)):
        print(" ".join(fmt.format(x) for x in row))


# ---- lanes: one column per move, the cup keeps its row or changes it by one ----
class Lanes:
    """A table where the cup moves one column per step and keeps its row or changes it by one."""
    def __init__(self, nx, nz, laptop, start):
        x0, x1, z0, z1 = laptop
        X, Z = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
        d2 = np.maximum(0, np.maximum(x0 - X, X - x1)) ** 2 + np.maximum(0, np.maximum(z0 - Z, Z - z1)) ** 2
        self.nx, self.nz, self.start = nx, nz, start
        self.close = np.exp(-d2 / (4 if nx > 12 else 1.5))        # closeness to the laptop, 1 on top of it
        self.end = np.zeros((nx, nz))
        self.end[-1] = -1.5 * np.abs(np.arange(nz) - start)       # cost of missing the goal
        self.side = np.array([-1.0, 0.0, -1.0]) if nx > 12 else np.zeros(3)

    def plan(self, r):
        """Policy P[x, z, a] whose paths have chance proportional to exp(reward)."""
        V, P = r[-1].copy(), np.zeros((self.nx - 1, self.nz, 3))
        for x in range(self.nx - 2, -1, -1):
            W = np.concatenate([[-np.inf], V, [-np.inf]])
            Q = np.stack([W[:-2], W[1:-1], W[2:]], axis=1) + self.side
            L = _lse(Q, 1)
            P[x] = np.exp(Q - L[:, None])
            V = r[x] + L
        return P

    def reward(self, psi):
        """Reward per cell [x, z]: minus psi times the closeness to the laptop, and the cost of missing the goal."""
        return -psi * self.close + self.end

    def mix(self, A, B, c):
        """Move policy A a share c of the way to policy B."""
        with np.errstate(divide="ignore", invalid="ignore"):
            q = (1 - c) * np.log(A) + c * np.log(B)
        q[~np.isfinite(q)] = -np.inf
        return np.exp(q - _lse(q, 2)[:, :, None])

    def draw(self, P, M, rng):
        """M paths. Returns rows[M, nx] and the log chance that P gives to each path."""
        z, lp = np.full(M, self.start), np.zeros(M)
        out = [z]
        for x in range(self.nx - 1):
            a = np.minimum(2, (rng.random((M, 1)) > P[x, z].cumsum(axis=1)).sum(axis=1))
            lp = lp + np.log(P[x, z, a])
            z = z + a - 1
            out.append(z)
        return np.stack(out, axis=1), lp

    def total(self, rows, f):
        """Sum of a table f[x, z] along each path."""
        return f[np.arange(self.nx), rows].sum(axis=1)

    def path_reward(self, rows, psi):
        """Total reward of each path, with the cost of sideways moves."""
        return self.total(rows, self.reward(psi)) + self.side[np.diff(rows, axis=1) + 1].sum(axis=1)

    def time_in(self, P):
        """Share of time in each cell [x, z]."""
        m = np.zeros((self.nx, self.nz))
        m[0, self.start] = 1
        for x in range(self.nx - 1):
            f = m[x][:, None] * P[x]
            m[x + 1] = np.r_[f[1:, 0], 0] + f[:, 1] + np.r_[0, f[:-1, 2]]
        return m / self.nx

    def improve(self, P, r, step=0.5):
        """One small step of the policy towards more reward r[x, z]."""
        V, O = r[-1].copy(), np.zeros(P.shape)
        for x in range(self.nx - 2, -1, -1):
            W = np.concatenate([[0], V, [0]])
            Q = np.stack([W[:-2], W[1:-1], W[2:]], axis=1)
            O[x] = P[x] * np.exp(step * (Q - Q.max(axis=1, keepdims=True)))
            O[x] /= O[x].sum(axis=1, keepdims=True)
            V = r[x] + (P[x] * Q).sum(axis=1)
        return O


TABLE = Lanes(21, 13, (7, 13, 5.5, 8.5), 6)    # for guided cost learning
SMALL = Lanes(11, 7, (4, 6, 3, 4), 3)          # for the discriminator
