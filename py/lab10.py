"""Helpers for the Lecture 10 exercises. Import with: import lab10

The parts game from the tree search demo, the pole on the gripper from the iLQR demo,
and a table with mugs for the MPC exercise. Positions on the table use scene units (1 = 18.5 cm).
"""
import numpy as np

# ---- parts game: 8 picks from two feeders. F = fingers, S = suction cup. A tool change costs 3 points. ----
DEPTH = 8
LEFT = "6S 4F 3F 4S 2S 8F 6S 8F".split()
RIGHT = "3F 9F 2S 3S 7F 8F 9F 5S".split()


def points(picks):
    """Total points of a list of picks. 0 = next part from the left feeder, 1 = from the right one."""
    used, tool, total = [0, 0], "F", 0
    for a in picks:
        part = (LEFT, RIGHT)[a][used[a]]
        used[a] += 1
        total += int(part[0]) - (3 if part[1] != tool else 0)
        tool = part[1]
    return total


# ---- pole on the gripper: x = [position, speed, angle from upright, turning speed], u = [gripper acceleration] ----
DT, LENGTH, G, T, R = 0.02, 0.18, 9.81, 100, 0.02
START = np.array([0.0, 0.0, np.pi, 0.0])
_W, _END = np.array([2.0, 0, 0, 0]), np.array([300.0, 20, 300, 12])


def step(x, u):
    """The real dynamics f(x, u)."""
    p, v, th, w = x
    a = float(np.asarray(u).reshape(-1)[0])
    w = w + DT * (G * np.sin(th) - a * np.cos(th)) / LENGTH
    v = v + DT * a
    return np.array([p + DT * v, v, th + DT * w, w])


def cost(X, U):
    """Total cost of a trajectory. X is (T, 4), U is (T, 1)."""
    X, U = np.asarray(X, float), np.asarray(U, float)
    with np.errstate(over="ignore", invalid="ignore"):
        J = 0.5 * R * (U ** 2).sum() + 0.5 * (X[:-1] ** 2 @ _W).sum() + 0.5 * X[-1] ** 2 @ _END
    return float(J) if np.isfinite(J) else float("inf")


def rollout(U, x1=START):
    """States you get by playing the actions U from x1."""
    X = [np.array(x1, float)]
    for u in U[:-1]:
        X.append(step(X[-1], u))
    return np.array(X)


def backward(X, U):
    """LQR backward pass on the linear-quadratic model around the trajectory. Returns K (T,1,4) and k (T,1)."""
    n, K, k = len(X), np.zeros((len(X), 1, 4)), np.zeros((len(X), 1))
    V, v = np.zeros((4, 4)), np.zeros(4)
    for t in reversed(range(n)):
        th, a = X[t][2], U[t][0]
        A, B = DT * (G * np.cos(th) + a * np.sin(th)) / LENGTH, -DT * np.cos(th) / LENGTH
        F = np.array([[1, DT, 0, 0, DT * DT], [0, 1, 0, 0, DT], [0, 0, 1 + DT * A, DT, DT * B], [0, 0, A, 1, B]])
        w = _END if t == n - 1 else _W
        Q = np.diag(np.append(w, R)) + F.T @ V @ F
        q = np.append(w * X[t], R * a) + F.T @ v
        K[t], k[t] = -Q[4:, :4] / Q[4, 4], -q[4:] / Q[4, 4]
        V = Q[:4, :4] + Q[:4, 4:] @ K[t]
        v = q[:4] + Q[:4, 4:] @ k[t]
    return K, k


# ---- table with mugs: x = [px, pz, vx, vz], u = [ax, az], 10 steps per second ----
MUGS = np.array([[-0.55, 0.1], [0.55, -0.2]])
HIT, H = 0.32, 0.1


def move(x, u):
    """One step of the arm over the table. Works on one state (4,) or many (N, 4)."""
    x, u = np.asarray(x, float), np.clip(u, -6, 6)
    p, v = x[..., :2], x[..., 2:]
    return np.concatenate([p + H * v + 0.5 * H * H * u, v + H * u], -1)


def gap(p):
    """Distance from the hand to the nearest mug. Below 0 means it touches."""
    return np.linalg.norm(np.asarray(p)[..., None, :] - MUGS, axis=-1).min(-1) - HIT


def score(x, plans, goal):
    """J(A) for many plans at once: plans is (N, T, 2). Higher is better. The goal is near and no mug is touched."""
    plans = np.asarray(plans, float)
    s, J = np.broadcast_to(x, (len(plans), 4)), np.zeros(len(plans))
    for t in range(plans.shape[1]):
        s = move(s, plans[:, t])
        J -= np.linalg.norm(s[:, :2] - goal, axis=1) + 0.05 * (s[:, 2:] ** 2).sum(1) + 0.002 * (plans[:, t] ** 2).sum(1)
        J -= 20 * np.maximum(0, 0.08 - gap(s[:, :2]))
    return J
