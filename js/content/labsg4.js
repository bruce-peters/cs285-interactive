// Python exercise for guest talk 4.
const r=String.raw;
export const labs={
gain:{title:'Pick the best question',task:r`The robot has 300 guesses about what you want, each with a weight (the belief). ~p_a[m, k]~ is the chance that a person with guess $m$ answers "A" to question $k$. Write ~info_gain~: how unsure the robot is about each answer, minus how unsure the person would be.`.replaceAll('~','`'),
hint:['Both parts are entropies. For the first one, mix the chances of all guesses and then take the entropy. For the second one, take the entropy for each guess and then mix.','belief @ p_a gives the chance of "A" for every question, averaged over the guesses. entropy() works on whole arrays.','return entropy(belief @ p_a) - belief @ entropy(p_a)'],
starter:r`import numpy as np

def entropy(p):
    """How unsure you are about a yes/no answer that is yes with chance p.
    In bits. Works on arrays."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

def info_gain(belief, p_a):
    """belief: (M,) weights that add up to 1. p_a: (M guesses, K questions). Returns (K,), in bits."""
    # TODO: robot unsure (first mix, then entropy) minus person unsure (first entropy, then mix)
    return np.zeros(p_a.shape[1])

def interview(rng, how, n_questions=8):
    guesses = rng.normal(size=(300, 3)); guesses /= np.linalg.norm(guesses, axis=1, keepdims=True)
    # what the person really wants
    wish = rng.normal(size=3); wish /= np.linalg.norm(wish)
    belief = np.full(300, 1 / 300)
    for _ in range(n_questions):
        # 200 possible questions: features of path A minus path B
        diff = rng.uniform(-1, 1, (200, 3)) - rng.uniform(-1, 1, (200, 3))
        p_a = 1 / (1 + np.exp(-4 * guesses @ diff.T))
        k = info_gain(belief, p_a).argmax() if how == "best question" else 0
        says_a = rng.random() < 1 / (1 + np.exp(-4 * wish @ diff[k]))
        belief = belief * (p_a[:, k] if says_a else 1 - p_a[:, k]); belief /= belief.sum()
    mean = belief @ guesses
    return np.degrees(np.arccos(np.clip(mean @ wish / np.linalg.norm(mean), -1, 1)))

for how in ["random question", "best question"]:
    err = [interview(np.random.default_rng(s), how) for s in range(50)]
    print(f"{how}: after 8 answers the robot is {np.mean(err):.0f} degrees off, on average")
`,
solution:[['    # TODO: robot unsure (first mix, then entropy) minus person unsure (first entropy, then mix)\n    return np.zeros(p_a.shape[1])','    robot = entropy(belief @ p_a)\n    person = belief @ entropy(p_a)\n    return robot - person']],
check:r`
import numpy as np
_r = np.random.default_rng(1)
for _ in range(4):
    b_ = _r.dirichlet(np.ones(7)); p_ = _r.random((7, 5)); H = entropy
    robot_ = np.array([H(sum(b_[m] * p_[m, k] for m in range(7))) for k in range(5)]); person_ = np.array([sum(b_[m] * H(p_[m, k]) for m in range(7)) for k in range(5)])
    got = np.asarray(info_gain(b_, p_), float)
    assert got.shape == (5,), "Return one number per question."
    assert not np.allclose(got, robot_), "This only asks if the robot is unsure. Subtract how unsure the person would be."
    assert not np.allclose(got, person_ - robot_), "The two parts are the wrong way round. Information gain is never negative."
    assert not np.allclose(got, H(p_.mean(0)) - H(p_).mean(0)), "The belief is not used. Likely guesses must count more: use belief @ ... in place of the plain mean."
    assert not np.allclose(got, (robot_ - person_) * np.log(2)), "This is right, but not in bits. Use entropy(), which takes the logarithm to base 2."
    assert np.allclose(got, robot_ - person_), f"For a small random belief the gains should be {np.round(robot_ - person_, 3)}, yours are {np.round(got, 3)}."
_same = info_gain(np.array([0.5, 0.5]), np.array([[0.5], [0.5]]))
assert abs(float(_same[0])) < 1e-9, "Two identical paths must give 0 bits."
`,
wrong:[[['return robot - person','return robot']],[['return robot - person','return person - robot']],[['belief @ p_a)','p_a.mean(0))'],['belief @ entropy(p_a)','entropy(p_a).mean(0)']]],
after:'Same person, same number of answers, and the guess is far closer. The robot only changed what it asked. A question is good when the robot cannot predict the answer but the person can give it easily.'}};
