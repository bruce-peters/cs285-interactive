"""Helpers for the Lecture 12 exercises. Import with: import lab12

A ball on a ridge or in a groove with known derivatives, a learned model of a carrying task, a small
grid world with a wall, a tray task with a spill, and a block that slides through a tunnel.
"""
import numpy as np


# ---- clip 1: a ball on a bent track. s = [position, speed], a = push ----
def ball(shape):
    """Returns f, its two derivatives, the reward and its two derivatives. shape 1.5 is a ridge, -1.5 a groove."""
    f = lambda s, a: np.array([s[0] + 0.2 * s[1], 0.8 * s[1] + 0.2 * (shape * np.sin(s[0]) + a)])
    fs = lambda s, a: np.array([[1.0, 0.2], [0.2 * shape * np.cos(s[0]), 0.8]])   # row = part of s', column = part of s
    fa = lambda s, a: np.array([0.0, 0.2])
    rew = lambda s, a: -(s[0] ** 2 + 0.1 * s[1] ** 2) - 0.02 * a ** 2
    rs = lambda s, a: np.array([-2 * s[0], -0.2 * s[1]])
    ra = lambda s, a: -0.04 * a
    return f, fs, fa, rew, rs, ra


# ---- clip 2: a part is carried from left to right. s = [x, z] ----
CM, T = 18.5, 40


def route(x, who):
    """The line z that the "old" or the "new" policy tries to follow at x."""
    return (0.85 if who == "old" else -0.1) * np.sin(np.pi * (x + 1.65) / 3.3)


def policy(S, who="new"):
    """The move that a policy makes in each row of S."""
    S = np.atleast_2d(S)
    return np.stack([np.full(len(S), 0.0825), np.clip(0.22 * (route(S[:, 0], who) - S[:, 1]), -0.07, 0.07)], 1)


def real(S, A):
    """The real world: the move plus a drift that depends on the place."""
    S = np.atleast_2d(S)
    x, z = S[:, 0], S[:, 1]
    return S + A + np.stack([0.03 * np.sin(2.1 * x + 1.3 * z), 0.034 * np.cos(2.6 * x - 1.1 * z)], 1)


def real_runs(n, rng):
    """n runs of the old policy. Returns an array (n, T + 1, 2) of states."""
    S = [np.tile([-1.65, 0.0], (n, 1))]
    for _ in range(T):
        A = policy(S[-1], "old") + 0.05 * rng.normal(size=(n, 2))
        S.append(real(S[-1], A) + 0.012 * rng.normal(size=(n, 2)))
    return np.stack(S, 1)


def play(step, S, k):
    """k moves of the new policy from every row of S. step is a learned model f or the function real. Returns shape (k + 1, n, 2)."""
    P = [np.atleast_2d(S)]
    for _ in range(k):
        P.append(step(P[-1], policy(P[-1])))
    return np.array(P)


_G = np.array([[x, z] for x in np.linspace(-1.8, 1.8, 7) for z in np.linspace(-0.9, 0.9, 4)])


def _phi(S):
    return np.hstack([np.ones((len(S), 1)), S, np.exp(-((S[:, None] - _G[None]) ** 2).sum(2) / 0.32)])


def learn_model(n, rng):
    """Fits a model to n fresh runs. Returns f(S, A) for whole batches, and the states of the runs."""
    S, X, Y = np.tile([-1.65, 0.0], (n, 1)), [], []
    runs = [S]
    for _ in range(T):
        A = policy(S, "old") + 0.05 * rng.normal(size=(n, 2))
        N = real(S, A) + 0.012 * rng.normal(size=(n, 2))
        X.append(_phi(S)); Y.append(N - S - A); runs.append(N); S = N
    X, Y = np.vstack(X), np.vstack(Y)
    W = np.linalg.solve(X.T @ X + 5e-4 * len(X) * np.eye(X.shape[1]), X.T @ Y)
    return (lambda S, A: np.atleast_2d(S) + A + _phi(np.atleast_2d(S)) @ W), np.stack(runs, 1)


# ---- clip 3: a grid with a wall. The gap is at the right end ----
NX, NZ, START, GOAL = 8, 5, 32, 7
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0)]


def grid_step(s, a):
    """One real step. Every step costs 1. Returns next tile, reward, done."""
    i, j = s % NX + MOVES[a][0], s // NX + MOVES[a][1]
    n = s if not (0 <= i < NX and 0 <= j < NZ) or (j == 2 and i < NX - 1) else j * NX + i
    return n, -1.0, n == GOAL


# ---- clip 4: two trays and a spill on the same grid, no wall ----
TRAY_A, TRAY_B, SPILL = 0, 7, {3, 4, 11, 12, 19, 20}


def tray_step(s, a):
    """Returns next tile, features (reached A, reached B, stepped on the spill), done."""
    i, j = s % NX + MOVES[a][0], s // NX + MOVES[a][1]
    n = j * NX + i if 0 <= i < NX and 0 <= j < NZ else s
    return n, np.array([n == TRAY_A, n == TRAY_B, n in SPILL], float), n in (TRAY_A, TRAY_B)


def best_policy(w, gamma=0.9):
    """The best move on every tile for the reward phi . w, by value iteration."""
    V, Q = np.zeros(NX * NZ), np.zeros((NX * NZ, 4))
    for _ in range(60):
        for s in range(NX * NZ):
            for a in range(4):
                n, phi, done = tray_step(s, a)
                Q[s, a] = phi @ w + (0 if done else gamma * V[n])
        V = Q.max(1)
        V[[TRAY_A, TRAY_B]] = 0
    return Q.round(9).argmax(1)


def run_value(pi, w, gamma=0.9):
    """Average return over all start tiles when the moves pi are used."""
    total = 0.0
    for s0 in range(NX * NZ):
        if s0 in (TRAY_A, TRAY_B):
            continue
        s, g = s0, 1.0
        for _ in range(60):
            s, phi, done = tray_step(s, pi[s])
            total += g * (phi @ w)
            g *= gamma
            if done:
                break
    return total / (NX * NZ - 2)


# ---- 2026: a block slides through a tunnel. 30 places, two speeds, 60 hidden states ----
PLACES, HIDE = 30, range(12, 20)


def tunnel():
    """P[z, z2] = chance that hidden state z is followed by z2. z = 2 * place + speed, speed 0 is slow and 1 is fast."""
    P = np.zeros((2 * PLACES, 2 * PLACES))
    for x in range(PLACES):
        for v in (0, 1):
            for d, p in (((0, 0.45), (1, 0.55)), ((1, 0.55), (2, 0.45)))[v]:
                P[2 * x + v, 2 * min(PLACES - 1, x + d) + v] += p
    return P


def tunnel_run(rng, steps=22):
    """Returns true places, true speeds, and the readings. A reading is a place, or None inside the tunnel."""
    P, z, Z, O = tunnel(), 2 * rng.integers(0, 3) + rng.integers(0, 2), [], []
    for _ in range(steps):
        Z.append(z)
        x = z // 2
        O.append(None if x in HIDE else int(np.clip(x + rng.integers(-2, 3), 0, PLACES - 1)))
        z = rng.choice(2 * PLACES, p=P[z])
    return np.array(Z) // 2, np.array(Z) % 2, O


def likelihood(o):
    """For every hidden state: the chance of the reading o."""
    x = np.arange(2 * PLACES) // 2
    inside = np.isin(x, list(HIDE))
    return inside.astype(float) if o is None else np.where(inside, 0.0, (np.abs(x - o) <= 2) / 5.0)
