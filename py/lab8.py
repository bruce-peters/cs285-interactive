"""Small worlds for the Lecture 8 exercises. Import it with: import lab8

Rail: a gripper at position s in [-1, 1]. Action 0 moves 0.1 left, action 1 moves 0.1 right.
      Two bins pay a reward. Q(s, a) = W[a] @ feats(s), a small linear network.
Shelf: a 7 x 4 grid with one bin, for counting robot steps.
"""
import numpy as np

GAMMA = 0.8


def feats(s):
    """Seven smooth features of the position. Every one is active almost everywhere, as in a neural network."""
    s = np.asarray(s, float)
    k = np.arange(7)
    return np.cos(k * np.pi * (s[..., None] + 1) / 2)


def reward(s):
    """Reward at position s: 1 at the right bin (0.6) and 0.7 at the left bin (-0.6), falling off smoothly."""
    return np.exp(-((s - 0.6) / 0.25) ** 2) + 0.7 * np.exp(-((s + 0.6) / 0.25) ** 2)


def move(s, a):
    """The position after action a. The rail ends at -1 and 1."""
    return np.clip(s + np.where(a == 1, 0.1, -0.1), -1, 1)


def true_values(gamma=GAMMA):
    """Value iteration on 41 positions. Returns the positions and the best Q for both actions, shape (41, 2)."""
    S = np.linspace(-1, 1, 41)
    nxt = np.stack([np.clip(np.arange(41) - 2, 0, 40), np.clip(np.arange(41) + 2, 0, 40)], 1)
    Q = np.zeros((41, 2))
    for _ in range(400):
        Q = reward(S[nxt]) + gamma * Q.max(1)[nxt]
    return S, Q


def error(W, side="all"):
    """Average distance between the learned Q and the true Q, everywhere or only on the "left" part of the rail."""
    S, Q = _TRUE
    part = slice(0, 19) if side == "left" else slice(None)
    return float(np.abs(feats(S) @ W.T - Q)[part].mean())


_TRUE = true_values()


def stream(T=4000, seed=0):
    """An arm that works around the left bin for the first half, then around the right bin. Yields (s, a, r, s2, done)."""
    rng = np.random.default_rng(seed)
    s = -0.5
    for t in range(T):
        center = -0.55 if t < T // 2 else 0.55
        a = int(rng.random() < np.clip(0.5 + 1.2 * (center - s), 0.05, 0.95))
        s2 = float(move(s, a))
        yield s, a, float(reward(s2)), s2, False
        s = s2


class Shelf:
    """A robot and a Q-table on a 7 x 4 grid. It writes C, G or T in .log for collect, gradient step and target copy."""

    def __init__(self, seed=0, capacity=1000):
        self.rng = np.random.default_rng(seed)
        self.q, self.q_target = np.zeros((28, 4)), np.zeros((28, 4))
        self.buffer, self.capacity, self.s, self.log, self.solved = [], capacity, 14, "", None

    def _next(self, s, a):
        x, z = s % 7 + (1, -1, 0, 0)[a], s // 7 + (0, 0, 1, -1)[a]
        return s if x < 0 or x > 6 or z < 0 or z > 3 or (x == 3 and z in (1, 2)) else z * 7 + x

    def collect(self):
        """One robot step with 30% random moves, stored in the buffer."""
        s, best = self.s, np.flatnonzero(self.q[self.s] >= self.q[self.s].max() - 1e-9)
        a = int(self.rng.integers(4)) if self.rng.random() < 0.3 else int(self.rng.choice(best))
        s2 = self._next(s, a)
        self.buffer = (self.buffer + [(s, a, float(s2 == 13), s2)])[-self.capacity:]
        self.s = s2 if s2 != 13 else int(self.rng.choice([0, 7, 14, 21]))
        self.log += "C"

    def gradient_step(self):
        """One update on 16 random steps from the buffer, with targets from the saved copy."""
        for i in self.rng.integers(len(self.buffer), size=16):
            s, a, r, s2 = self.buffer[i]
            y = r + (0 if s2 == 13 else 0.9 * self.q_target[s2].max())
            self.q[s, a] += 0.2 * (y - self.q[s, a])
        self.log += "G"
        if self.solved is None and self.success() == 1:
            self.solved = self.log.count("C")

    def copy_target(self):
        """Copy the Q-table into the target table."""
        self.q_target = self.q.copy()
        self.log += "T"

    def success(self):
        """Share of the four left-hand starts from which the greedy policy reaches the bin."""
        wins = 0
        for s in (0, 7, 14, 21):
            for _ in range(20):
                if s == 13 or self.q[s].max() <= 1e-9:
                    break
                s = self._next(s, int(self.q[s].argmax()))
            wins += s == 13
        return wins / 4
