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
_F = np.block([[np.eye(2), H * np.eye(2), H * H / 2 * np.eye(2)], [np.zeros((2, 2)), np.eye(2), H * np.eye(2)]])


def move(x, u, strength=1.0):
    """One step of the real arm. The planner's model is strength = 1."""
    return _F @ np.concatenate([x, strength * np.asarray(u, float)])


def gap(p):
    """Distance from the hand to the nearest mug. Below 0 means it touches."""
    return np.linalg.norm(np.asarray(p)[..., None, :] - MUGS, axis=-1).min(-1) - HIT


def _table(x, u, goal, slopes=False):
    """Cost of one step: distance to the goal, speed, effort, and being closer than 2.5 cm to a mug."""
    d = x[:2] - goal
    q = np.sqrt(d @ d + 0.09)
    away = x[:2] - MUGS
    r = np.linalg.norm(away, axis=1) + 1e-9
    deep = np.maximum(0, HIT + 0.13 - r)
    if not slopes:
        return q + 0.05 * x[2:] @ x[2:] + 0.01 * u @ u + 300 * deep @ deep
    n = away / r[:, None] * (deep > 0)[:, None]
    c, C = np.concatenate([d / q - 600 * deep @ n, 0.1 * x[2:], 0.02 * u]), np.diag([0, 0, 0.1, 0.1, 0.02, 0.02])
    C[:2, :2] = np.eye(2) / q - np.outer(d, d) / q ** 3 + 600 * n.T @ n
    return c, C


def _play(x, U, goal, change=None):
    """Run the model. change(t, x) may correct each action. Returns states, actions and total cost."""
    X, V, J = [], [], 0.0
    for t in range(len(U)):
        u = U[t] if change is None else U[t] + change(t, x)
        X.append(x)
        V.append(u)
        J += _table(x, u, goal)
        x = move(x, u)
    return np.array(X), np.array(V), J


def replan(x, plan, goal):
    """One iLQR iteration from state x, starting from `plan` (T, 2). Returns a better plan of the same length."""
    X, U, J = _play(np.asarray(x, float), np.array(plan, float), goal)
    V, v, gains = np.zeros((4, 4)), np.zeros(4), []
    for t in reversed(range(len(U))):
        c, C = _table(X[t], U[t], goal, slopes=True)
        Q, q = C + _F.T @ V @ _F, c + _F.T @ v
        K, k = -np.linalg.solve(Q[4:, 4:], Q[4:, :4]), -np.linalg.solve(Q[4:, 4:], q[4:])
        V, v = Q[:4, :4] + Q[:4, 4:] @ K, q[:4] + Q[:4, 4:] @ k
        gains.insert(0, (K, k))
    for a in 0.5 ** np.arange(14):
        _, new, cost = _play(x, U, goal, lambda t, z: a * gains[t][1] + gains[t][0] @ (z - X[t]))
        if cost < J:
            return new
    return U
