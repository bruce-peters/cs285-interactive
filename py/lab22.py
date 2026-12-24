"""Helpers for the Lecture 22 exercises. Import with: import lab22

A small table map with a clamp (reward correction), a trained recurrent network that searches four trays,
and runs with commanded goals (relabeling). Tiles are numbered row by row.
"""
import numpy as np

# ---- a 9 x 5 table map. The real cell has a clamp that the simulator does not know about. ----
NX, NZ, SIZE = 9, 5, 0.42
START, GOAL = 27, 35                 # row 4, first and last column
CLAMP = [13, 22, 31]                 # column 5, rows 2 to 4
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def _go(s, a, blocked=()):
    i, j = s % NX + MOVES[a][0], s // NX + MOVES[a][1]
    n = j * NX + i
    return n if 0 <= i < NX and 0 <= j < NZ and n not in blocked else s


def _world(name):
    """Chance of every next tile: 90% the move you asked for, the rest is shared by all moves and staying put."""
    b = CLAMP if name == "real" else ()
    P = np.zeros((NX * NZ, 4, NX * NZ))
    for s in range(NX * NZ):
        for a in range(4):
            P[s, a, _go(s, a, b)] += 0.9
            P[s, a, s] += 0.02
            for c in range(4):
                P[s, a, _go(s, c, b)] += 0.02
    return P


_SIM, _REAL = _world("simulator"), _world("real")


def tries(world, n, rng):
    """Try every move n times from every tile. Returns counts with shape (tile, move, next tile)."""
    P = _REAL if world == "real" else _SIM
    C = np.array([[rng.multinomial(n, p / p.sum()) for p in row] for row in P], float)
    if world == "real":
        C[CLAMP] = 0                 # the real arm can never stand inside the clamp
    return C


def plan(delta_r):
    """Best policy in the SIMULATOR when every move costs 1 and also pays delta_r. Returns one move per tile."""
    V = np.zeros(NX * NZ)
    for _ in range(200):
        Q = (_SIM * (delta_r - 1 + V)).sum(2)
        V = np.maximum(Q.max(1), -200)
        V[GOAL] = 0
    return (Q + 1e-6 * np.array([4, 1, 3, 2])).argmax(1)


def walk(policy, world):
    """Follow a policy without slips. Returns the tiles visited. Stops when it is stuck or at the goal."""
    b, path = CLAMP if world == "real" else (), [START]
    while path[-1] != GOAL and len(path) < 40:
        n = _go(path[-1], policy[path[-1]], b)
        if n == path[-1]:
            break
        path.append(n)
    return path


def table(path):
    """Tile numbers to positions on the table, for lab.show."""
    return np.array([[(s % NX - 4) * SIZE, (s // NX - 2) * SIZE] for s in path])


# ---- the network from the clip 3 demo: 4 trays, 20 hidden numbers, trained with 400 updates ----
_w = np.array("""
-.79 .65 -.65 .11 -.63 -1.28 .67 .22 -1.14 .53 -2.26 .72 -.48 -.71 .27 -1.74 1.38 -1.36 -.99 -.25 .04 .04 2.50 -.00 -1.43 -.31 2.14 .49 -.81 -.22
-1.00 -.48 -.62 -.69 2.12 -.95 -1.73 -.33 .30 .01 .29 1.14 -2.98 .39 -.31 .76 1.25 -.82 .12 -.53 -.03 .56 -1.09 -.43 .99 .30 .66 1.23 -1.80 -1.20 -.24
1.11 -.85 -.08 -.06 2.29 .20 2.01 -.95 -.33 .89 .87 .57 -.82 -.84 -.87 -1.96 -.64 .62 2.20 -.27 -.52 -.26 .22 -.39 -.16 -.83 1.92 -.21 -.77 -.93 .59
-.63 -.19 1.81 .89 .56 1.64 1.61 1.18 .33 1.41 1.66 .46 1.04 -.44 -.55 .78 -.22 -.32 .25 -.87 -.17 -.32 1.35 -.57 .52 1.12 -.49 -.57 -.46 -.02 -.44
.72 -1.39 1.89 .61 1.22 -.07 .10 -1.09 .64 1.44 1.33 -1.23 -1.86 -.97 .38 -1.07 .30 1.66 -2.49 -.03 .45 -.43 .58 -.08 -.94 .93 1.01 -2.75 -1.00 -1.73
.35 -1.07 .37 -.55 2.61 -.18 -1.10 2.25 .98 .86 -.25 -.83 -.26 .86 1.02 .65 -1.09 .45 -.56 .06 .29 -.08 .66 -1.19 .85 1.84 1.12 .10 -.19 -.16 .15 -.14
.71 .14 -.22 .11 .55 -.05 -.40 -.36 -.47 .15 -.01 .01 -.26 -.18 -.04 .10 .13 -.06 .39 .30 -.02 .44 -.16 -.05 -.01 -.58 .21 -.53 -.04 .11 .05 .49 .06
.20 .08 .04 .25 .09 -.04 .41 -.17 -.03 .32 -.25 -.03 -.06 -.03 .11 -.16 -.02 -.01 .52 -.04 -.05 .10 -.03 .49 .06 .26 .22 -.09 .25 -.06 .24 -.07 -.21
.10 -.69 .04 .17 .16 .55 -.18 .12 -.05 -.14 .47 .10 -.04 .13 -.05 .60 -.06 -.39 -.39 .18 .46 -.42 .09 .20 .30 .33 .05 .22 .21 .33 .05 -.22 -.18 .45
.34 .28 -.16 -.02 .19 -.81 -.07 .18 -.50 .44 -.22 -.00 -.16 -.04 -.34 -.11 -.20 -.32 -.23 -.18 -.05 .26 .14 -.13 .18 -.00 .07 -.07 -.11 .29 -.38 .17
.19 .19 .36 .01 -.27 -.19 .02 -.45 .16 -.33 .19 .08 .42 -.20 -.32 .17 -.09 -.01 -.32 .25 -.01 -.43 .20 -.04 -.31 -.46 .03 -.61 .12 .05 -.40 .31 -.32
.09 .28 .07 -.04 .08 -.15 -.51 .06 .07 .01 .24 -.16 -.24 -.04 -.18 .48 -.07 -.19 -.06 .55 .34 -.17 .33 -.49 -.03 -.21 -.25 -.49 .05 -.21 .15 -.04 .25
.21 -.18 -.50 .08 -.04 .28 .04 -.12 -.11 -.74 .38 .04 .08 -.01 .05 .08 .06 -.09 -.13 .21 .11 -.13 -.15 -.10 .20 -.27 -.21 .15 .28 .27 .43 .00 .11 .03
-.04 .50 .07 -.07 .12 -.89 -.06 -.22 -.39 .43 .19 .42 -.04 -.55 .29 .17 -.14 .28 -.14 -.42 -.91 .30 -.14 -.06 .09 .13 -.04 -.22 -.24 -.50 .33 -.27
-.05 .17 -.08 -.32 .12 -.39 .07 .13 .12 -.04 -.07 -.17 -.26 -.32 -.17 -.37 -.05 .24 -.05 .72 -.07 -.15 .24 .68 -.12 .15 .26 -.39 -.18 .15 .09 -.23 .49
-.12 .24 .31 -.40 .39 .08 -.01 -.33 -.44 .48 -.18 -.01 .17 .71 .42 .20 .33 .07 .01 .10 .11 .19 .37 .06 .22 .15 -.64 -.37 -.06 -.22 -.57 -.20 .21 -.24
.39 .08 -.01 .07 .24 .18 -.01 .36 .28 -.14 -.02 -.10 .01 -.07 -.13 .13 -.41 .35 .25 -.03 .50 -.17 -.06 -.19 -.41 .16 .03 -.22 .25 -.45 -.18 .39 -.10
-.35 .04 -.17 .09 -.08 -.13 -.13 .15 -.34 .28 -.21 .18 -.83 .37 -.48 -.67 .07 .34 .16 .24 .10 .20 -.13 .48 .13 -.43 -.43 -.06 .25 .11 .43 -.20 -.10
-.02 -.18 -.02 -.14 .09 -.04 -.27 -.37 -.02 .38 .15 -.09 .00 .03 -.06 .19 .27 .12 -.27 -.20 .99 -.18 .05 -.43 -.67 .69 -1.12 -.31 .74 .10 -.31 .79
-1.01 .19 .43 .89 .38 .35 -.01 -.02 -.02 -.46 .74 .91 -.23 -.90 -.26 -.26 -.87 .00 .21 -.59 .37 .73 .27 -.79 .32 -1.10 .16 -.57 -.94 -.28 -1.13 -.03
.43 -.24 .77 .77 -.26 .08 .09 .31 .34 -1.02 -.56 -.80 .12 .30 .15 1.09 -.42 1.06 .91 -.26 .43 .34 .96 -.45 .17 -.15 -.00 -.91 .51 .66 .02 .59 -.90 .26
.08 -.06 .06 -.02 -.56 -.30 .20 -.54 -.15 -.34 .08 .20 .01 -.56 .37 .42 .32 .12 .45 .03 -.45 .17 .50 .46 .42
""".split(), float)
_W, _U, _b = _w[:180].reshape(20, 9), _w[180:580].reshape(20, 20), _w[580:600]
_P, _c = _w[600:680].reshape(4, 20), _w[680:684]


class Net:
    """step(x, h) returns the chance of picking each tray and the new hidden state."""
    size = 20

    def step(self, x, h):
        """Input x and hidden state h in. Chance of each tray and the new hidden state out."""
        h = np.tanh(_W @ x + _U @ h + _b)
        z = _P @ h + _c
        p = np.exp(z - z.max())
        return p / p.sum(), h


def first_input():
    """The network input for the first try of a task: nothing has happened yet."""
    x = np.zeros(9)
    x[8] = 1
    return x


def encode(a, r):
    """The network input after trying tray a and getting reward r."""
    x = np.zeros(9)
    x[a] = 1
    x[4 + a] = r
    return x


# ---- runs with a commanded goal, and tabular Q-learning over (tile, move, goal) ----
def runs(n, rng, length=20):
    """n runs of random moves. Each has: states (one more than moves), moves, and the goal it was told to reach."""
    out = []
    for _ in range(n):
        s, goal = rng.integers(NX * NZ, size=2)
        S, A = [int(s)], []
        for _ in range(length):
            if S[-1] == goal:
                break
            a = int(rng.integers(4))
            A.append(a)
            S.append(_go(S[-1], a))
        if A:
            out.append((S, A, int(goal)))
    return out


def learn(steps, gamma=0.9):
    """Q-learning on rows (s, a, s_next, goal, reward, done). Returns the share of start and goal pairs it solves."""
    n = NX * NZ
    Q = np.zeros((n, n, 4))
    for _ in range(6):
        for s, a, s2, g, r, done in reversed(steps):
            Q[g, s, a] = max(Q[g, s, a], r + (0 if done else gamma * Q[g, s2].max()))
    to = np.array([[_go(s, a) for a in range(4)] for s in range(n)])
    best, known, good = Q.argmax(2), Q.max(2) > 0, 0
    for g in range(n):
        at = np.arange(n)
        for _ in range(30):
            at = np.where((at == g) | ~known[g, at], at, to[at, best[g, at]])
        good += (at == g).sum() - 1
    return good / (n * (n - 1))
