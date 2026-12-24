"""Helper for the Lecture 14 exercises: small tables seen from above, with exact planning. NumPy only."""
import numpy as np

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)]  # right, left, front, back, stay


class Table:
    """rows: a list of strings. '#' is a wall, 'S' the start, anything else is free."""

    def __init__(self, rows):
        self.rows = rows
        self.cells = [(x, z) for z, r in enumerate(rows) for x, c in enumerate(r) if c != "#"]
        self.index = {c: i for i, c in enumerate(self.cells)}
        self.n = len(self.cells)
        self.start = next(i for i, (x, z) in enumerate(self.cells) if rows[z][x] == "S")
        self.next = np.array([[self.index.get((x + dx, z + dz), i) for dx, dz in MOVES]
                              for i, (x, z) in enumerate(self.cells)])

    def draw(self, f):
        """Text picture. f(i) gives up to three characters for free cell i."""
        for z, r in enumerate(self.rows):
            print(" ".join(f"{f(self.index[x, z]) if c != '#' else '#':>3}" for x, c in enumerate(r)))


# ---- three rooms, used for state marginal matching ----
ROOMS = Table(["...#...#...", "...#...#...", "...#...#...", ".....S.....", "...#...#...", "...#...#...", "...#...#..."])
T = 20  # moves per run


def best(reward, rng):
    """Best plan of T moves for a reward per cell (ties at random). Returns the share of time in each cell."""
    V, plan = np.zeros(ROOMS.n), []
    for _ in range(T):
        Q = (reward + V)[ROOMS.next]
        plan.append(np.argmax(Q + 1e-9 * rng.random(Q.shape), axis=1))
        V = Q.max(axis=1)
    d, s = np.zeros(ROOMS.n), ROOMS.start
    for a in reversed(plan):
        s = ROOMS.next[s, a[s]]
        d[s] += 1 / T
    return d


def kl(p, q):
    """KL divergence in bits."""
    m = p > 0
    return float(np.sum(p[m] * np.log2(p[m] / q[m])))


# ---- an open table, used for skills ----
OPEN = Table(["........."] * 3 + ["....S...."] + ["........."] * 3)
RUN = 7  # moves per run


def skills(reward, rng, runs=24, temp=0.2):
    """Train one noisy policy per row of reward[z, s], do some runs with it, return visit counts [z, s]."""
    reward = np.asarray(reward, float)
    out = np.zeros(reward.shape)
    for z, r in enumerate(reward):
        V, pis = np.zeros(OPEN.n), []
        for _ in range(RUN):
            Q = (r + V)[OPEN.next] / temp
            m = Q.max(axis=1, keepdims=True)
            p = np.exp(Q - m)
            V = temp * (m[:, 0] + np.log(p.sum(axis=1)))
            pis.append(p / p.sum(axis=1, keepdims=True))
        s = np.full(runs, OPEN.start)
        for p in reversed(pis):
            a = (rng.random((runs, 1)) > p[s].cumsum(axis=1)[:, :4]).sum(axis=1)
            s = OPEN.next[s, a]
            np.add.at(out[z], s, 1)
    return out


# ---- a maze, used for Go-Explore ----
MAZE = Table(["............S", ".###########.", ".#.........#.", ".#.#######.#.", ".#.#.....#.#.",
              ".#.#.###.#.#.", ".#.#...#.#.#.", ".#.#####.#.#.", ".........#..."])


def step(cell, move):
    """One move (0 to 3) in the maze. Bumping into a wall means staying."""
    return int(MAZE.next[cell, move])
