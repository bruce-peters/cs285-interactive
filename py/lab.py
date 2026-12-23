"""Small robot-arm world used by the workbook exercises. Import it with: import lab

State  s = [x, z]   gripper position over the table
Action a = [dx, dz] how far to move this step
The task is to follow a curved glue path from left to right.
"""
import numpy as np

X0, X1, SPEED = -1.8, 1.8, 0.055
_px = X0 + 0.01 * np.arange(361)
_path = np.stack([_px, 0.5 * np.sin(1.8 * _px)], 1)
_draws = []


def _near(S):
    S = np.atleast_2d(np.asarray(S, float))
    d = np.linalg.norm(S[:, None] - _path[None], axis=2)
    return d.argmin(1), d.min(1)


def expert(S):
    """The human expert. Give it states (N,2), get the right actions (N,2)."""
    S = np.asarray(S, float)
    k, _ = _near(S)
    i = np.minimum(k, 353)
    t = _path[i + 7] - _path[i]
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = t + 3 * (_path[k] - np.atleast_2d(S))
    a *= SPEED / np.linalg.norm(a, axis=1, keepdims=True)
    return a[0] if S.ndim == 1 else a


def distance(S):
    """How far each state is from the glue path."""
    return _near(S)[1]


def rollout(policy, nudge=0.03, seed=0, T=110):
    """Run a policy on the robot. Returns the visited states (N,2)."""
    rng = np.random.default_rng(seed)
    s, out = _path[0].copy(), []
    for _ in range(T):
        out.append(s.copy())
        if s[0] > X1 - 0.05:
            break
        s = s + np.asarray(policy(s)).reshape(2) + nudge * rng.normal(size=2)
        s = np.clip(s, [-2.2, -1.45], [2.2, 1.45])
    return np.array(out)


def demos():
    """Clean expert demonstrations: states and actions."""
    S = rollout(expert, nudge=0.0)
    return S, expert(S)


def fit(S, A, k=3):
    """Train a policy on (states, actions): average action of the k nearest examples."""
    S, A = np.array(S, float), np.array(A, float)
    assert S.shape == A.shape and S.ndim == 2 and S.shape[1] == 2, f"states {S.shape} and actions {A.shape} must both be (N, 2)"
    def policy(s):
        d = ((S - s) ** 2).sum(1)
        return A[np.argsort(d)[:k]].mean(0)
    return policy


def score(policy, n=8):
    """Average distance from the path over n test runs. Lower is better."""
    return float(np.mean([distance(rollout(policy, seed=1000 + i)).mean() for i in range(n)]))


def show(S, color="red"):
    """Draw a path (N,2) in the 3D view. Colors: red, black, yellow, grey."""
    S = np.asarray(S, float)
    assert S.ndim == 2 and S.shape[1] == 2, f"show() needs an (N, 2) array, got {S.shape}"
    _draws.append({"p": np.round(S, 4).tolist(), "c": color})
