"""The small grid of Lecture 4, clips 3 to 5. Import it with: from lab4 import grid, show, START

24 cells (6 wide, 4 deep), numbered from the back left. 4 moves: back, right, front, left.
Every move costs 0.04. The goal pays +1 and a pit pays -1, and both end the run.
"""
import numpy as np

MAP = ".....G..#..P....P......."
START, GOAL, NEW_GOAL = 18, 5, 23
NAMES = ["back", "right", "front", "left"]
_D = [(0, -1), (1, 0), (0, 1), (-1, 0)]


def _go(s, a):
    i, j = s % 6 + _D[a][0], s // 6 + _D[a][1]
    return s if not (0 <= i < 6 and 0 <= j < 4) or MAP[j * 6 + i] == "#" else j * 6 + i


def pay(goal=GOAL):
    """Reward for arriving in each cell, shape (24,). Without the step cost."""
    r = np.zeros(24)
    for s, c in enumerate(MAP):
        r[s] = -1.0 if c == "P" else 0.0
    r[goal] = 1.0
    return r


def grid(slip=0.1, goal=GOAL):
    """P[s, a, s2] = chance to go from s to s2 with move a.  R[s, a] = average reward of that move."""
    P, r = np.zeros((24, 4, 24)), pay(goal)
    R = np.zeros((24, 4))
    for s in range(24):
        for a in range(4):
            if r[s] or MAP[s] == "#":
                P[s, a, s] = 1.0
                continue
            P[s, a, _go(s, a)] += 1 - slip
            P[s, a, _go(s, (a + 1) % 4)] += slip / 2
            P[s, a, _go(s, (a + 3) % 4)] += slip / 2
            R[s, a] = P[s, a] @ r - 0.04
    return P, R


def show(pi, goal=GOAL):
    """Print the most likely move in every cell. pi has shape (24, 4)."""
    r = pay(goal)
    for j in range(4):
        print("   ", " ".join("G" if r[s] > 0 else "x" if r[s] < 0 else "#" if MAP[s] == "#" else "^>v<"[int(np.argmax(pi[s]))] for s in range(6 * j, 6 * j + 6)))


def reach(P, pi, goal=GOAL, T=30):
    """Chance to be on the goal within T steps. pi has shape (24, 4)."""
    p = np.zeros(24)
    p[START] = 1.0
    M = np.einsum("sa,sab->sb", pi, P)
    for _ in range(T):
        p = p @ M
    return p[goal]
