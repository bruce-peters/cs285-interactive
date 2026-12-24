// Python exercise for guest talk 3.
const r=String.raw;
export const labs={
calql:{title:'One line that calibrates CQL',task:r`Write ~penalty~, the term that Cal-QL adds to the Bellman error: $\mathbb E_{a\sim\pi}[\max(Q(s,a),V^\mu(s))]-\mathbb E_{a\sim\mathcal D}[Q(s,a)]$. Here $V^\mu$ is the average return of the log in that state.`.replaceAll('~','`'),
hint:['It is the CQL penalty with one change. Values that are already below the floor V should not be pushed down any further.','The gradient goes through max(Q, V) only where Q is larger than V. That is the whole trick. np.maximum compares a table with a column if you give the column the shape (n, 1).','floor = np.maximum(q_pi, v_mu[:, None]); return floor.mean() - q_data.mean().'],
starter:r`import numpy as np

# 1 state, 12 grips. The log holds grips 4 to 7 only. The policy also tries the ones next to them.
truth = np.array([.1, .1, .3, .6, .7, .8, .7, .6, .3, .1, .1, .1])
in_log = np.array([4, 5, 6, 7])
policy_tries = np.array([2, 3, 4, 5, 6, 7, 8, 9])
v_mu = truth[in_log].mean()  # how well the log did on average: 0.7

def penalty(q_pi, q_data, v_mu):
    """q_pi: (n states, m actions of the policy). q_data: (n,) values of the logged actions. v_mu: (n,).
    Returns one number."""
    # TODO: plain CQL is below. Add the floor v_mu.
    return q_pi.mean() - q_data.mean()

def loss(q, alpha=0.5):
    fit = 0.5 * np.mean((q[in_log] - truth[in_log]) ** 2)
    return alpha * np.mean(penalty(q[policy_tries][None, :], q[in_log], np.array([v_mu]))) + fit

q = np.full(12, 0.75)                                     # learn offline
for step in range(2000):
    slope = np.array([(loss(q + e) - loss(q - e)) / 2e-5 for e in 1e-5 * np.eye(12)])
    q -= 0.1 * slope
print("grip   ", " ".join(f"{i:6d}" for i in range(12)))
print("true   ", " ".join(f"{v:6.2f}" for v in truth))
print("learned", " ".join(f"{v:6.2f}" for v in q))
print(f"what Q says about the policy: {q[policy_tries].mean():.2f}, and the log did {v_mu:.2f}")
`,
solution:[['    # TODO: plain CQL is below. Add the floor v_mu.\n    return q_pi.mean() - q_data.mean()','    floor = np.maximum(q_pi, v_mu[:, None])\n    return floor.mean() - q_data.mean()']],
check:r`
import numpy as np
_r = np.random.default_rng(2)
for _ in range(4):
    qp = _r.normal(size=(6, 5)); qd = _r.normal(size=6); v = _r.normal(size=6)
    want = np.mean([max(qp[i, j], v[i]) for i in range(6) for j in range(5)]) - qd.mean()
    try:
        got = np.asarray(penalty(qp, qd, v), float)
    except ValueError:
        raise AssertionError("The shapes do not fit. v_mu has one number per state: use v_mu[:, None] so that it lines up with the rows of q_pi.")
    assert got.shape == (), "Return one number."
    assert not np.isclose(got, qp.mean() - qd.mean()), "This is still plain CQL. Where Q is below v_mu, use v_mu instead."
    assert not np.isclose(got, np.where(qp > v[:, None], qp, 0).mean() - qd.mean()), "Where Q is below the floor, the floor itself goes into the average, not 0."
    assert not np.isclose(got, -want), "The two terms are the wrong way round. The policy's actions are pressed down, so they come first with a plus."
    assert not np.isclose(got, np.maximum(qp.mean(1), v).mean() - qd.mean()), "Compare every single action with the floor, and take the average after that."
    assert not np.isclose(got, np.minimum(qp, v[:, None]).mean() - qd.mean()), "You took the smaller of the two. The floor needs the larger one, or low values are still pushed down."
    assert not np.isclose(got, np.maximum(qp, v[:, None]).mean() - np.maximum(qd, v).mean()), "Only the policy term gets the floor. The logged actions keep their plain Q."
    assert np.isclose(got, want), f"For a small random table the penalty should be {want:.3f}, yours is {float(got):.3f}."
`,
wrong:[[['np.maximum(q_pi','np.minimum(q_pi']],[['np.maximum(q_pi, v_mu[:, None])','np.maximum(q_pi.mean(1), v_mu)']],[['- q_data.mean()\n\ndef loss','- np.maximum(q_data, v_mu).mean()\n\ndef loss']]],
after:'Run the starter version once more and compare. Plain CQL drives the grips that the policy tries outside the log far below zero, and it would keep going. With the floor they stop at 0.7, which is what the log achieved. If a bad new grip then really earns 0.1, it cannot look like an improvement.'}};
