"""Small worlds for the Lecture 15 exercises. Import it with: import lab15

Bin:  a picker with two states, 0 = tidy bin, 1 = jammed bin. Actions: 0 = slow, 1 = fast.
      Slow earns 0.5 and fast earns 1 when the bin is tidy. A jammed bin earns 0. Fast jams it more often.
Rail: 20 stops. Action 0 moves left, action 1 moves right, one move in ten fails.
      Every move costs 1 until the gripper is in the tray, at the last stop.
"""
import numpy as np

PAY = np.array([[0.5, 1.0], [0.0, 0.0]])       # PAY[s, a]
JAM = np.array([[0.03, 0.06], [0.4, 0.7]])     # JAM[s, a]: chance that the bin is jammed next


def bin_runs(N, T, p_fast, seed=0):
    """N runs of a policy that goes fast with chance p_fast. Returns S, A, R, each (N, T)."""
    rng = np.random.default_rng(seed)
    S, A = np.zeros((N, T), int), (rng.random((N, T)) < p_fast).astype(int)
    U = rng.random((N, T))
    for t in range(T - 1):
        S[:, t + 1] = U[:, t] < JAM[S[:, t], A[:, t]]
    return S, A, PAY[S, A]


def bin_values(p_fast, T):
    """Exact Q[t, s, a] and V[t, s] of a policy that goes fast with chance p_fast."""
    V, Q = np.zeros((T + 1, 2)), np.zeros((T, 2, 2))
    for t in range(T - 1, -1, -1):
        Q[t] = PAY + (1 - JAM) * V[t + 1, 0] + JAM * V[t + 1, 1]
        V[t] = (1 - p_fast) * Q[t, :, 0] + p_fast * Q[t, :, 1]
    return Q, V


STOPS, TRAY = 20, 19


def rail_log(N, p_left, seed=0):
    """N single moves from random stops. Returns S, A, R, S2."""
    rng = np.random.default_rng(seed)
    S = rng.integers(0, TRAY, N)
    A = (rng.random(N) >= p_left).astype(int)
    S2 = np.where(rng.random(N) < 0.1, S, np.clip(S + 2 * A - 1, 0, TRAY))
    return S, A, -np.ones(N), S2


def rail_cost(policy, gamma=0.97):
    """True average cost of a policy (one action per stop), over all starting stops."""
    V = np.zeros(STOPS)
    nxt = np.clip(np.arange(STOPS) + 2 * np.asarray(policy) - 1, 0, TRAY)
    for _ in range(900):
        V = -1 + gamma * (0.1 * V + 0.9 * V[nxt])
        V[TRAY] = 0
    return -V[:TRAY].mean()
