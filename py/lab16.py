"""Small worlds for the Lecture 16 exercises. Import it with: import lab16

Table: 23 x 15 cells. Logged runs go around the middle, where a box stands that no log mentions.
Tool:  where to grip a long tool. The handle is best. Past its end there is nothing to hold.
"""
import heapq
import numpy as np

# ---- table ----
NX, NZ, START, TRAY = 23, 15, (1, 7), (21, 7)
CELLS = np.array([(i, j) for j in range(NZ) for i in range(NX)])


def table_logs(seed=0):
    """Cells (N, 2) that six logged runs went through, and the measured cost of each step."""
    rng = np.random.default_rng(seed)
    X = []
    for k in range(6):
        z = [12.0, 2.0][k % 2] + rng.normal() * 0.6
        t = np.linspace(0, 1, 60)
        x = 1 + 20 * t
        X.append(np.column_stack([x, 7 + (z - 7) * np.sin(np.pi * t) ** 0.6]).round())
    X = np.concatenate(X)
    return X, 1 + 0.1 * rng.normal(size=len(X))


def features(X, seed):
    """40 random smooth features. Another seed gives another small model."""
    rng = np.random.default_rng(1000 + seed)
    W, b = 0.6 * rng.normal(size=(2, 40)), 2 * np.pi * rng.random(40)
    return np.cos(np.asarray(X, float) @ W + b)


def shortest(cost):
    """Cheapest path from START to TRAY, for one cost per cell. Returns a list of cells."""
    c = np.maximum(0.05, np.asarray(cost, float)).reshape(NZ, NX)
    best, prev, heap = {START: 0.0}, {}, [(0.0, START)]
    while heap:
        d, s = heapq.heappop(heap)
        if s == TRAY:
            break
        if d > best[s]:
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                n = (s[0] + di, s[1] + dj)
                if n == s or not (0 <= n[0] < NX and 0 <= n[1] < NZ):
                    continue
                v = d + c[n[1], n[0]] * np.hypot(di, dj)
                if v < best.get(n, 1e9):
                    best[n], prev[n] = v, s
                    heapq.heappush(heap, (v, n))
    path = [TRAY]
    while path[-1] != START:
        path.append(prev[path[-1]])
    return path[::-1]


def hits_box(path):
    """True if a path goes through the box in the middle of the table."""
    return any(9 <= i <= 13 and 5 <= j <= 9 for i, j in path)


def length(path):
    """Length of a path in cm. One cell is 3 cm."""
    return 3 * np.hypot(*np.diff(np.array(path, float), axis=0).T).sum()


def on_table(cells):
    """Cell numbers to positions for lab.show."""
    return (np.asarray(cells, float) - [(NX - 1) / 2, (NZ - 1) / 2]) * 0.165


# ---- tool ----
_x = np.linspace(-4, 4, 4001)
_F = np.cumsum(np.exp(-_x ** 2 / 2))
_F /= _F[-1]


def cloned(s, w):
    """The cloned policy: tool position s and noise w (standard normal) in, grip position out."""
    s, w = np.broadcast_arrays(np.asarray(s, float), np.asarray(w, float))
    u = np.interp(w, _x, _F)
    left = u < 0.65
    v = np.where(left, u / 0.65, (u - 0.65) / 0.35)
    return s + np.where(left, -0.9, 0.7) + 0.15 * np.interp(v, _F, _x)


def real(s, a):
    """True average reward of a grip."""
    d = np.asarray(a) - np.asarray(s)
    good = 0.35 * np.exp(-((d + 0.9) / 0.3) ** 2) + (0.6 + 0.4 * (d - 0.7)) * np.exp(-((d - 0.75) / 0.4) ** 4)
    return np.where(d > 1.1, -1.0, good)


def critic(s, a):
    """A learned Q. It is right where the logs are, and too high past the end of the tool."""
    d = np.asarray(a) - np.asarray(s)
    good = 0.35 * np.exp(-((d + 0.9) / 0.3) ** 2) + (0.6 + 0.4 * (d - 0.7)) * np.exp(-((np.minimum(d, 0.75) - 0.75) / 0.4) ** 4)
    return good
